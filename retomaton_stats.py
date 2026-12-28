from collections import defaultdict
import os

import logging
import pickle
import time
import numpy as np
import torch
from transformers.generation import utils
from torch import nn
from enum import Enum, auto
from pathlib import Path
import glob
from itertools import zip_longest

from tqdm import tqdm

from knnlm import KNNWrapper, get_dstore_path

import faiss
import faiss.contrib.torch_utils
from faiss import IndexFlatL2
import scipy.sparse as sp


from transformers import AutoTokenizer

logger = logging.getLogger(__name__)
logger.setLevel(20)

class _ArraysFile:
    """A dict from pop_knn_stats, read like an open .npz file."""
    def __init__(self, arrays):
        self._a = arrays
        self.files = list(arrays)
    def __getitem__(self, k):
        return self._a[k]
    def __enter__(self):
        return self
    def __exit__(self, *exc):
        return False


class RetomatonWrapper(KNNWrapper):
    def __init__(self, no_pointer=False, min_knns=1, max_knns=1024, members=None, dedup_candidates=True,
                 track_knn_stats=True, track_top_k=128, capture_winners=True,
                 track_token_candidates=32, track_neighbours=True, keep_all_beams=False, **kwargs):
        super().__init__(**kwargs)
        # Per-step neighbour statistics during generation (see plot_knn_stats).
        # track_top_k: how many of the nearest candidates to average the distance over
        # (None = self.k). Beams with fewer candidates average over the ones they have.
        self.track_knn_stats = track_knn_stats
        self.track_top_k = track_top_k
        # Wrap model.generate (in break_into) to grab the returned sequences, so the
        # winning beam is known without any extra call (works with pipelines too).
        self.capture_winners = capture_winners
        # Per step and beam, the top-N tokens of the final distribution with their kNN and
        # LM log-probs: enough to look up the winning token afterwards (kNN share plot)
        # without storing whole vocab distributions.
        self.track_token_candidates = track_token_candidates
        # Per step and beam, the top-k (track_top_k) neighbours: datastore index, distance,
        # the token they predict (vals) and where they came from (search/pointer/cluster).
        # Map them to training datapoints afterwards with set_datapoint_index().
        self.track_neighbours = track_neighbours
        self._dp_last = None
        # After every generate() call the stats leave the GPU: only the winning beam is
        # kept (on the CPU) unless keep_all_beams=True (all beams, on the CPU).
        self.keep_all_beams = keep_all_beams
        self.reset_knn_stats()
        self.no_pointer = no_pointer
        self.min_knns = min_knns
        self.max_knns = max_knns
        # True: each datastore entry is a candidate at most once per beam (first copy kept:
        # pointers before cluster members, search results before pointers).
        # False: the original behaviour, where an entry can appear (and count) several times.
        self.dedup_candidates = dedup_candidates
        self.use_cluster_extension = False   # set by load_retomaton
        self._reset_batched_state()
        # self.load_retomaton(members)
        # self.tokenizer = AutoTokenizer.from_pretrained('meta-llama/Llama-3.2-1B')

    def load_retomaton(self, members=None):
        if members is None:
            available_member_files = glob.glob(f'{self.dstore_dir}/members_*_{self.dstore_size}_{self.dimension}*')
            if len(available_member_files) == 0:
                logger.info(f'No member files found in {self.dstore_dir}, not using clustering')
            else:
                members = available_member_files[0]
                logger.info(f'Found the following cluster members files: {available_member_files}')
                logger.info(f'Using members file {members}')
        
        self.use_cluster_extension = members is not None
        boundaries_path = get_boundaries_path(self.dstore_dir, self.model.config.model_type, self.dstore_size, self.dimension)
        with open(boundaries_path, 'rb') as f:
            self.boundaries = pickle.load(f)
        if members is None:
            self.extend_pointers_using_clusters = lambda pointers: pointers
        else:
            with open(members, 'rb') as file:
                self.members = pickle.load(file)
            members_for_indices = np.nonzero(self.members[np.arange(self.members.shape[0])])
            self.cluster = torch.zeros((self.dstore_size, ), dtype=torch.int32).to(self.device)
            self.cluster[members_for_indices[1]] = torch.from_numpy(members_for_indices[0]).to(self.device)
        self.generate_cur_knns = None
        self.no_lookup_counter = 0
        self.no_lookup_counter_history = []
        self._reset_batched_state()

    def pre_forward_hook(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        if labels is None: # generation
            self.labels = input_ids.to(self.device)
        else:
            self.labels = labels.to(self.device)       
        return self.original_forward_func(input_ids=input_ids, labels=labels, attention_mask=attention_mask, **kwargs)

    def post_forward_hook(self, module, input, output): # this function works for generation
        # The batched path needs the datastore keys as a tensor (keys_gpu, or keys to copy
        # once). Without keys, the original per-beam loop (faiss reconstruct) is used.
        if getattr(self, "keys_gpu", None) is not None or self.keys is not None:
            return self.post_forward_hook_batched(module, input, output)
        return self.post_forward_hook_loop(module, input, output)

    # ==================================================================
    # Batched GPU path: all beams in one step, fixed-size tensors padded
    # with -1. The only GPU -> CPU sync per step is the faiss search.
    # ==================================================================

    def _reset_batched_state(self):
        self._batched_knns = None          # (beams, k + max_knns) neighbours, nearest first, -1 = empty
        self._pending_search_masks = []    # per step: which beams needed a search (for lookup stats)
        self._device_cache_key = None

    def _prepare_device_tensors(self):
        """Copy keys, vals and the cluster CSR to the device once."""
        dev = torch.device(self.device)
        keys = getattr(self, "keys_gpu", None)
        if keys is None:
            keys = self.keys if isinstance(self.keys, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(self.keys))
        if keys.device != dev:
            keys = keys.to(dev)
        self.keys_gpu = keys
        if not isinstance(self.vals, torch.Tensor):
            self.vals = torch.from_numpy(np.asarray(self.vals)).long()
        if self.vals.device != dev:
            self.vals = self.vals.to(dev)

        members = getattr(self, "members", None) if self.use_cluster_extension else None
        cache_key = (dev, id(members))
        if self._device_cache_key == cache_key:
            return
        if members is not None:
            m = members.tocsr().copy()
            m.eliminate_zeros()          # np.nonzero() skips explicit zeros too
            self._mem_indptr = torch.as_tensor(m.indptr.astype(np.int64), device=dev)
            self._mem_indices = torch.as_tensor(m.indices.astype(np.int64), device=dev)
            self._cluster_l = self.cluster.to(dev).long()
        self._device_cache_key = cache_key

    @staticmethod
    def _first_occurrence(x):
        """Per row: True at the first copy of each id >= 0, False at later copies and at -1."""
        big = torch.iinfo(torch.long).max
        key = torch.where(x >= 0, x, torch.full_like(x, big))
        s, order = torch.sort(key, dim=1, stable=True)        # stable: the earliest copy comes first
        first = torch.ones_like(s, dtype=torch.bool)
        first[:, 1:] = s[:, 1:] != s[:, :-1]
        first &= s != big
        return torch.zeros_like(first).scatter(1, order, first)

    @staticmethod
    def dedup_keep_first(ids, *aligned):
        """1-D version for the loop path: drop repeated ids, keeping the first copy (order kept).
        Tensors in `aligned` (e.g. distances) are filtered the same way."""
        if ids.numel() == 0:
            return (ids, *aligned)
        uniq, inverse = torch.unique(ids, return_inverse=True)
        pos = torch.arange(ids.numel(), device=ids.device)
        first = torch.full((uniq.numel(),), ids.numel(), dtype=torch.long, device=ids.device)
        first = first.scatter_reduce(0, inverse, pos, reduce="amin", include_self=True).sort().values
        return (ids[first], *(t[first] for t in aligned))

    @staticmethod
    def _pack_rows(x, keep):
        """Per row, move the kept entries to the front (order preserved), -1 elsewhere."""
        order = torch.sort((~keep).to(torch.int8), dim=1, stable=True).indices
        packed = torch.where(keep.gather(1, order), x.gather(1, order), torch.full_like(x, -1))
        return packed, keep.sum(dim=1)

    @staticmethod
    def _fit_width(x, width):
        if x.shape[1] >= width:
            return x[:, :width]
        return torch.nn.functional.pad(x, (0, width - x.shape[1]), value=-1)

    def _cluster_members_batched(self, pointers, ptr_ok, n_out):
        """Batched extend_pointers_using_clusters, members part only: (B, n_out), -1 padded.

        Per row: the clusters of the pointers, most pointers first (ties: lower cluster
        id first), then each cluster's members in stored order, concatenated.
        """
        B, P = pointers.shape
        dev = pointers.device
        big = torch.iinfo(torch.long).max
        cl = torch.where(ptr_ok, self._cluster_l[pointers.clamp(min=0)], torch.full_like(pointers, big))
        s = torch.sort(cl, dim=1).values                          # torch.unique sorts ascending
        real = s != big
        new = torch.ones_like(real)
        new[:, 1:] = s[:, 1:] != s[:, :-1]
        new &= real
        gid = (torch.cumsum(new.long(), dim=1) - 1).clamp(min=0)  # group index of each sorted slot
        counts = torch.zeros(B, P, dtype=torch.long, device=dev).scatter_add(1, gid, real.long())
        cid = torch.full((B, P), -1, dtype=torch.long, device=dev).scatter_reduce(
            1, gid, torch.where(real, s, torch.full_like(s, -1)), reduce="amax", include_self=True)
        g_ok = torch.arange(P, device=dev)[None, :] < new.sum(dim=1, keepdim=True)

        # argsort(-counts): clusters with more pointers first, stable on ascending id
        key = torch.where(g_ok, -counts, torch.full_like(counts, big))
        order = torch.sort(key, dim=1, stable=True).indices
        c = cid.gather(1, order).clamp(min=0)
        c_ok = g_ok.gather(1, order)
        starts = self._mem_indptr[c]
        lens = torch.where(c_ok, self._mem_indptr[c + 1] - starts, torch.zeros_like(starts))
        cum = torch.cumsum(lens, dim=1)

        j = torch.arange(n_out, device=dev).expand(B, -1).contiguous()
        owner = torch.searchsorted(cum, j, right=True)            # which cluster fills slot j
        ok = owner < P
        owner = owner.clamp(max=P - 1)
        within = j - (cum - lens).gather(1, owner)
        idx = (starts.gather(1, owner) + within).clamp(0, max(self._mem_indices.numel() - 1, 0))
        return torch.where(ok, self._mem_indices[idx], torch.full_like(idx, -1))

    def post_forward_hook_batched(self, module, input, output):
        batch, time_dim, vocab_size = output.shape
        self._prepare_device_tensors()
        dev = torch.device(self.device)
        N, M = self.dstore_size, self.max_knns
        vals = self.vals.view(-1)
        minus1 = lambda *shape: torch.full(shape, -1, dtype=torch.long, device=dev)

        lm_log_probs = torch.nn.functional.log_softmax(output[:, -1], dim=-1)     # (B, vocab)
        # [:, -1] is a strided view when time > 1; faiss needs contiguous float32
        queries = self.activation_capturer.captured[:, -1].to(dev).float().contiguous()  # (B, dim)

        # 1. Pointers: last step's neighbours whose token matches the generated one, + 1
        state = self._batched_knns
        beam_order = None
        if self.no_pointer or self.labels.shape[1] > 1 or state is None or state.shape[0] != batch:
            pointers, n_ptr = minus1(batch, M), torch.zeros(batch, dtype=torch.long, device=dev)
        else:
            order = utils.get_retoMaton_beam_idx()
            beam_order = order
            if order is not None:
                state = state.index_select(0, order.to(dev, dtype=torch.long))
            lab = self.labels[:, -1].to(dev)
            keep = (state >= 0) & (state < N - 1) & (vals[state.clamp(min=0)] == lab[:, None])
            packed, n_ptr = self._pack_rows(state, keep)          # nearest first, as before
            packed = self._fit_width(packed, M)                   # pointers[:max_knns]
            pointers = torch.where(packed >= 0, (packed + 1).clamp(max=N - 1), packed)

        # 2. Which beams need a search (same rule as perform_search)
        need_search = (n_ptr < self.min_knns) if not self.no_pointer \
            else torch.ones(batch, dtype=torch.bool, device=dev)

        # 3. Pointers capped at max_knns, extended with cluster members if there are fewer
        if self.no_pointer:
            ext = minus1(batch, M)
        else:
            j = torch.arange(M, device=dev)[None, :]
            ptr_ok = j < n_ptr[:, None]
            if self.use_cluster_extension and self.dedup_candidates:
                # Every pointer is also listed among its cluster's members, so up to M copies
                # get dropped: take 2M members so the M slots still fill with distinct entries.
                members = self._cluster_members_batched(pointers, ptr_ok, 2 * M)
                ptrs = torch.where(ptr_ok, pointers, torch.full_like(pointers, -1))
                both = torch.cat([ptrs, members], dim=1)
                ext, _ = self._pack_rows(both, self._first_occurrence(both))
                ext = ext[:, :M]
            elif self.use_cluster_extension:
                members = self._cluster_members_batched(pointers, ptr_ok, M)
                ext = torch.where(ptr_ok, pointers, members.gather(1, (j - n_ptr[:, None]).clamp(min=0)))
            else:
                ext = torch.where(ptr_ok, pointers, torch.full_like(pointers, -1))
        ext_ok = ext >= 0

        # 4. One search for all beams; results kept only where a search was needed
        s_dists, s_knns = self.get_knns(queries)
        s_knns = s_knns.to(dev).long()
        s_dists = s_dists.to(dev).float()
        s_ok = need_search[:, None] & (s_knns >= 0)               # -1 = faiss found nothing

        # 5. Candidates = [search results, pointers], scored like get_knn_log_prob
        ext_dists = self.dist_func(queries, self.keys_gpu[ext.clamp(min=0)].float())  # (B, M)
        cand = torch.cat([torch.where(s_ok, s_knns, torch.full_like(s_knns, -1)),
                          torch.where(ext_ok, ext, torch.full_like(ext, -1))], dim=1)
        cand_ok = torch.cat([s_ok, ext_ok], dim=1)
        if self.dedup_candidates:      # an entry found by the search and by a pointer: keep the search copy
            cand_ok = self._first_occurrence(cand)
            cand = torch.where(cand_ok, cand, torch.full_like(cand, -1))
        dists = torch.cat([s_dists, ext_dists], dim=1)
        if self.recompute_dists:
            dists = self.dist_func(queries, self.keys_gpu[cand.clamp(min=0)].float())
        neg_dists = torch.where(cand_ok, -dists, torch.full_like(dists, float("-inf")))

        # where each candidate came from: 0 = faiss search, 1 = pointer, 2 = cluster member
        # (pointers fill the first n_ptr slots of ext; the rest are cluster members)
        j_ext = torch.arange(ext.shape[1], device=dev)[None, :]
        ext_src = torch.where(j_ext < n_ptr[:, None], 1, 2).expand_as(ext)
        cand_src = torch.cat([torch.zeros_like(s_knns), ext_src], dim=1)
        self._record_knn_stats(dists, cand_ok, searched=need_search, n_pointers=ext_ok.sum(dim=1),
                               new_generation=self.labels.shape[1] > 1, parent=beam_order,
                               cand_ids=cand, cand_src=cand_src, cand_vals=vals[cand.clamp(min=0)])

        probs = torch.softmax(neg_dists / self.knn_temperature, dim=-1)
        probs = torch.where(cand_ok, probs, torch.zeros_like(probs))   # also rows with no candidates
        vals_at_knns = vals[cand.clamp(min=0)]
        knn_log_probs = torch.zeros(batch, self.vocab_size, device=dev) \
            .scatter_add(1, vals_at_knns, probs).log()
        knn_log_probs = torch.nan_to_num(knn_log_probs, nan=None, neginf=-10000.0)

        # 6. Keep all candidates, nearest first, for the next step
        if self.no_pointer:
            self._batched_knns = None
            self.all_vals_at_knns = torch.where(cand_ok, vals_at_knns, torch.full_like(vals_at_knns, -1))
        else:
            sort_order = torch.sort(neg_dists, dim=1, descending=True, stable=True).indices
            cur_ok = cand_ok.gather(1, sort_order)
            cur = torch.where(cur_ok, cand.gather(1, sort_order), torch.full_like(cand, -1))
            self._batched_knns = cur
            self.all_vals_at_knns = torch.where(cur_ok, vals[cur.clamp(min=0)], torch.full_like(cur, -1))

        # 7. Lookup stats: store the mask now, replay the counter logic when stats are read
        self._pending_search_masks.append(need_search)
        if len(self._pending_search_masks) >= 256:
            self._pending_search_masks = [torch.cat(self._pending_search_masks)]

        knn_bf = knn_log_probs.bfloat16()
        interpolated = KNNWrapper.interpolate(knn_bf, lm_log_probs, self.lmbda)
        self._record_token_probs(knn_bf, lm_log_probs, interpolated)
        output[:, -1] = interpolated
        return output

    # ==================================================================
    # Per-step neighbour statistics, plotted after generation
    #
    # During generation every beam is recorded (the winner is only known at the end).
    # After generate(), add_winner_tokens() gives the returned sequences; the winning
    # hypothesis is then followed back through the beam-search reorders.
    # ==================================================================

    _STAT_COLUMNS = ("gen", "step", "beam", "n_candidates", "n_top", "mean_top_dist",
                     "nearest_dist", "searched", "n_pointers", "parent", "token",
                     "cand_tok", "cand_knn_lp", "cand_lm_lp",
                     "nn_ids", "nn_dists", "nn_src", "nn_vals")
    # 2-D columns (one row of N values per beam-step): fill value and dtype
    _MATRIX_SPEC = {"cand_tok": (-1, np.int64), "cand_knn_lp": (np.nan, np.float32),
                    "cand_lm_lp": (np.nan, np.float32), "nn_ids": (-1, np.int64),
                    "nn_dists": (np.nan, np.float32), "nn_src": (-1, np.int8),
                    "nn_vals": (-1, np.int64), "nn_datapoint": (-1, np.int64),
                    "nn_pos": (-1, np.int64)}
    _CAND_COLUMNS = ("cand_tok", "cand_knn_lp", "cand_lm_lp", "nn_ids", "nn_dists", "nn_src", "nn_vals")
    _NN_COLUMNS = ("nn_ids", "nn_dists", "nn_src", "nn_vals")
    SOURCE_NAMES = np.array(["search", "pointer", "cluster"])
    _WINNER_COLUMNS = ("prompt", "step", "row", "token", "mean_top_dist", "nearest_dist",
                       "n_candidates", "searched", "n_pointers",
                       "knn_logprob", "lm_logprob", "final_prob", "knn_share")

    def reset_knn_stats(self):
        """Clear everything recorded, added or loaded (call before a new set of prompts)."""
        self._knn_stats = []           # live: one entry per generation step, all beams
        self._knn_gen_id = -1          # +1 at every new generate() call (the prompt step)
        self._knn_step = 0             # step index inside the current generate() call
        self._winner_tokens = []       # generated token ids of the winner, one per prompt
        self._loaded_rows = None       # per-beam rows read from files (beams="all" files)
        self._loaded_winner = None     # winner tables read from files
        self._flushed_rows = []        # CPU: all-beam rows of finished generate() calls
        self._flushed_winner = []      # CPU: winner tables of finished generate() calls
        self._n_flushed_prompts = 0    # prompts (of _winner_tokens) already moved to the CPU
        self._prompt_base = 0          # prompts loaded from files (live prompts come after)
        self._num_beams = getattr(self, "_num_beams", None)

    def _record_knn_stats(self, dists, cand_ok, searched, n_pointers, new_generation, parent=None,
                          cand_ids=None, cand_src=None, cand_vals=None):
        """dists, cand_ok: (B, C) distances and validity of the candidates of each beam.
        Stores per beam: number of candidates, mean distance of the top-k nearest ones,
        nearest distance, whether a faiss search was done, number of pointer candidates,
        the beam-search reorder (row r continues row parent[r] of the previous step) and
        the token this row's hypothesis ended with (the last generated token, -1 at the
        prompt step). With cand_ids (B, C) (and cand_src, cand_vals aligned with it), also
        the top-k neighbours themselves, nearest first. Stays on the device until read
        (no extra GPU sync)."""
        if not self.track_knn_stats:
            return
        if new_generation or self._knn_gen_id < 0:
            self._knn_gen_id += 1
            self._knn_step = 0
            lab = getattr(self, "labels", None)
            self._last_prompt_len = lab.shape[1] if lab is not None and lab.dim() == 2 else None
        B, dev = dists.shape[0], dists.device
        d = dists.float().masked_fill(~cand_ok, float("inf"))
        if d.shape[1] == 0:
            d = torch.full((B, 1), float("inf"), device=dev)
        k = min(self.track_top_k or self.k, d.shape[1])
        top, top_i = torch.topk(d, k, dim=1, largest=False)      # nearest first
        ok = torch.isfinite(top)
        n_top = ok.sum(dim=1)
        nan = float("nan")
        mean_top = (top.masked_fill(~ok, 0).sum(dim=1) / n_top.clamp(min=1)).masked_fill(n_top == 0, nan)
        nearest = top[:, 0].masked_fill(~ok[:, 0], nan)
        labels = getattr(self, "labels", None)
        if new_generation or labels is None or labels.shape[0] != B:
            token = torch.full((B,), -1, dtype=torch.long, device=dev)
        else:
            token = labels[:, -1].to(dev).long()
        # print(f"distances: {nearest.detach()}")
        # print(f"searches: {torch.as_tensor(searched, device=dev).reshape(B).detach()}")
        self._knn_stats.append(dict(
            gen=self._knn_gen_id, step=self._knn_step,
            n_candidates=cand_ok.sum(dim=1).detach(),
            n_top=n_top.detach(),
            mean_top_dist=mean_top.detach(),
            nearest_dist=nearest.detach(),
            searched=torch.as_tensor(searched, device=dev).reshape(B).detach(),
            n_pointers=torch.as_tensor(n_pointers, device=dev).reshape(B).detach(),
            parent=(torch.arange(B, device=dev) if parent is None or new_generation
                    else torch.as_tensor(parent, device=dev).reshape(-1)[:B].long().detach()),
            token=token.detach(),
        ))
        if getattr(self, "track_neighbours", False) and cand_ids is not None and cand_ids.shape[1] > 0:
            e = self._knn_stats[-1]
            gather = lambda x: x.to(dev).long().gather(1, top_i)
            ids = torch.where(ok, gather(cand_ids), torch.full_like(top_i, -1))
            small = torch.int32 if getattr(self, "dstore_size", 0) < 2 ** 31 else torch.long
            e["nn_ids"] = ids.to(small).detach()
            e["nn_dists"] = top.masked_fill(~ok, nan).detach()
            if cand_src is not None:
                e["nn_src"] = torch.where(ok, gather(cand_src), torch.full_like(top_i, -1)).to(torch.int8).detach()
            if cand_vals is not None:
                e["nn_vals"] = torch.where(ok, gather(cand_vals), torch.full_like(top_i, -1)).to(torch.int32).detach()
        self._knn_step += 1

    def _record_token_probs(self, knn_lp, lm_lp, interpolated):
        """Adds to the current step: each beam's top-N tokens of the final distribution
        with their kNN and LM log-probs (all (B, N), kept on the device)."""
        if not self.track_knn_stats or not self._knn_stats:
            return
        e = self._knn_stats[-1]
        if e["n_candidates"].numel() != interpolated.shape[0] or "cand_tok" in e:
            return
        n = min(int(getattr(self, "track_token_candidates", 32) or 0), interpolated.shape[-1])
        if n <= 0:
            return
        _, tok = torch.topk(interpolated.float(), n, dim=-1)
        e["cand_tok"] = tok.detach()
        e["cand_knn_lp"] = knn_lp.float().gather(1, tok.to(knn_lp.device)).detach()
        e["cand_lm_lp"] = lm_lp.float().gather(1, tok.to(lm_lp.device)).detach()

    def _get_lmbda(self):
        return getattr(self, "lmbda", None)

    @staticmethod
    def _knn_share(knn_lp, lm_lp, lmbda):
        """Retomaton's share of the final probability of a token:
        lmbda*p_knn / (lmbda*p_knn + (1-lmbda)*p_lm), as in KNNWrapper.interpolate."""
        if lmbda is None:
            return np.full(np.shape(knn_lp), np.nan), np.full(np.shape(knn_lp), np.nan)
        a = np.log(lmbda) + knn_lp
        b = np.log1p(-lmbda) + lm_lp
        final_lp = np.logaddexp(a, b)
        with np.errstate(over="ignore", invalid="ignore"):
            share = 1.0 / (1.0 + np.exp(b - a))
        return share, np.exp(final_lp)

    # ---------- winning beam ----------

    def _wrap_generate(self, model):
        """Replace model.generate (on this model object only) with a version that also
        hands the returned sequences to add_winner_tokens. A pipeline calls
        pipe.model.generate, so it goes through this too."""
        if getattr(self, "_generate_owner", None) is not None:
            return
        original = model.generate
        wrapper = self

        def generate(*args, **kwargs):
            out = original(*args, **kwargs)
            try:
                if wrapper.track_knn_stats and wrapper.capture_winners:
                    ids = kwargs.get("input_ids", args[0] if args and isinstance(args[0], torch.Tensor) else None)
                    nrs = kwargs.get("num_return_sequences")
                    if nrs is None:
                        cfg = kwargs.get("generation_config") or getattr(model, "generation_config", None)
                        nrs = getattr(cfg, "num_return_sequences", None)
                    wrapper._capture_generate_output(out, ids, int(nrs or 1))
            except Exception as e:                 # never break generation for the stats
                logger.warning(f"Could not record the winning beam of this generate() call: {e}")
            try:
                if wrapper.track_knn_stats:
                    wrapper.flush_knn_stats()      # free the GPU before the next call
            except Exception as e:
                logger.warning(f"Could not move this generate() call's kNN stats off the GPU: {e}")
            return out

        self._generate_owner, self._original_generate = model, original
        model.generate = generate

    def _unwrap_generate(self):
        owner = getattr(self, "_generate_owner", None)
        if owner is not None:
            try:
                del owner.generate                 # back to the class method
            except AttributeError:
                owner.generate = self._original_generate
            self._generate_owner = self._original_generate = None

    def _capture_generate_output(self, out, input_ids, num_return_sequences=1):
        seqs = getattr(out, "sequences", out)
        if not isinstance(seqs, torch.Tensor) or seqs.dim() != 2:
            return
        if num_return_sequences > 1:               # keep the best sequence of each prompt
            seqs = seqs[::num_return_sequences]
        if input_ids is not None:
            input_len = input_ids.shape[1]
        else:                                      # prompt length seen at the prompt step
            input_len = getattr(self, "_last_prompt_len", None)
        if getattr(self, "is_encoder_decoder", False):
            input_len = None                       # decoder output holds no prompt
        self.add_winner_tokens(seqs, input_length=input_len)

    def add_winner_tokens(self, sequences, input_length=None):
        """Not needed when capture_winners=True (the default): generate() calls, including
        those made by a pipeline, are captured automatically. For manual use, call after
        each generate() with what it returned (num_return_sequences=1).
        sequences: the output of generate() (tensor, or an object with .sequences), or a
        list of 1-D token-id sequences, one per prompt, in prompt order.
        input_length: length of the padded prompt (inputs["input_ids"].shape[1]) when
        `sequences` still contains the prompt; leave None if it holds only new tokens.
            out = model.generate(**inputs, num_beams=5)
            wrapper.add_winner_tokens(out, input_length=inputs["input_ids"].shape[1])"""
        seqs = getattr(sequences, "sequences", sequences)
        rows = [seqs[i] for i in range(len(seqs))]
        # beams per prompt = rows per step / sequences returned (no need to pass num_beams)
        if self._knn_stats and rows:
            n_rows = self._knn_stats[-1]["n_candidates"].numel()
            if n_rows % len(rows) == 0:
                nb = n_rows // len(rows)
                if self._num_beams not in (None, nb):
                    logger.warning(f"num_beams changed from {self._num_beams} to {nb}")
                self._num_beams = nb
        for r in rows:
            r = r.detach().cpu().numpy() if isinstance(r, torch.Tensor) else np.asarray(r)
            r = r.reshape(-1).astype(np.int64)
            self._winner_tokens.append(r[input_length:] if input_length else r)

    def _rows_to_winner(self, s, num_beams, winner_tokens, prompt_offset=0):
        """Follow each prompt's winning sequence through the per-beam rows `s`.
        At step t the winner is the row whose hypothesis is winner[:t]; its distance is
        the one used to predict winner[t]. Returns the winner table (dict of arrays)."""
        prompt_of_row = self._prompt_ids(s, num_beams, use_stored=False) + prompt_offset
        cols = defaultdict(list)
        short, n_missing = [], [0]
        for g in np.unique(s["gen"]):
            m = s["gen"] == g
            steps, rows = s["step"][m].astype(np.int64), s["beam"][m].astype(np.int64)
            T, B = int(steps.max()) + 1, int(rows.max()) + 1
            grid = {}
            for c, fill, dt in (("mean_top_dist", np.nan, float), ("nearest_dist", np.nan, float),
                                ("n_candidates", np.nan, float), ("searched", np.nan, float),
                                ("n_pointers", np.nan, float), ("token", -1, np.int64),
                                ("parent", -1, np.int64)):
                a = np.full((T, B), fill, dtype=dt)
                a[steps, rows] = s[c][m]
                grid[c] = a
            at = np.full((T, B), -1, dtype=np.int64)       # (step, row) -> position in s
            at[steps, rows] = np.flatnonzero(m)
            PR = np.zeros(B, dtype=np.int64)
            PR[rows] = prompt_of_row[m]
            for q in np.unique(PR):
                if q - prompt_offset >= len(winner_tokens) or winner_tokens[q - prompt_offset] is None:
                    continue
                win = winner_tokens[q - prompt_offset]
                rq = np.flatnonzero(PR == q)
                cand = rq                       # rows holding winner[:t] at step t
                last_t = 0
                for t in range(1, T):
                    if t - 1 >= len(win):
                        break
                    ok = np.isin(grid["parent"][t, rq], cand) & (grid["token"][t, rq] == win[t - 1])
                    if not ok.any():
                        break
                    cand, last_t = rq[ok], t
                # one consistent lineage: from the last step back through the parents
                r, path = cand[0], []
                for t in range(last_t, -1, -1):
                    path.append((t, r))
                    if t > 0:
                        r = grid["parent"][t, r]
                path.reverse()
                # the walk stops where the winner left the beam (EOS) or at the last step;
                # anything after that must be padding (a constant run), else it's a mismatch
                tail = win[len(path):]
                if len(path) < T and tail.size > 1 and not np.all(tail[1:] == tail[1]):
                    short.append((int(q), len(path), len(win)))
                for t, r in path:
                    tok = win[t] if t < len(win) else -1
                    cols["prompt"].append(q)
                    cols["step"].append(t)
                    cols["row"].append(r)
                    cols["token"].append(tok)
                    for c in ("mean_top_dist", "nearest_dist", "n_candidates", "searched", "n_pointers"):
                        cols[c].append(grid[c][t, r])
                    i = at[t, r]
                    ctok = s["cand_tok"][i] if s.get("cand_tok") is not None and s["cand_tok"].ndim == 2 \
                        else np.full(1, -1)
                    hit = np.flatnonzero(ctok == tok) if tok >= 0 else []
                    if len(hit):
                        cols["knn_logprob"].append(s["cand_knn_lp"][i, hit[0]])
                        cols["lm_logprob"].append(s["cand_lm_lp"][i, hit[0]])
                    else:
                        if tok >= 0 and (ctok >= 0).any():
                            n_missing[0] += 1
                        cols["knn_logprob"].append(np.nan)
                        cols["lm_logprob"].append(np.nan)
                    cols["_pos"].append(i)
        if short:
            logger.warning("Winner not followed to the end for (prompt, steps found, winner length): "
                           f"{short[:10]}{' ...' if len(short) > 10 else ''}. Check that the "
                           "sequences are in prompt order and input_length is right.")
        if n_missing[0]:
            logger.warning(f"The winning token was not among the top {self.track_token_candidates} "
                           f"tokens of its beam at {n_missing[0]} steps (logits processors such as "
                           "repetition_penalty can do that); kNN share is NaN there. Raise "
                           "track_token_candidates to cover them.")
        out = {c: np.asarray(cols[c], dtype=(np.int64 if c in ("prompt", "step", "row", "token")
                                            else np.float64))
               for c in self._WINNER_COLUMNS if c not in ("final_prob", "knn_share")}
        out["knn_share"], out["final_prob"] = self._knn_share(out["knn_logprob"], out["lm_logprob"],
                                                              self._get_lmbda())
        # the winner's neighbours (2-D: one row of top-k per step)
        pos = np.asarray(cols["_pos"], dtype=np.int64)
        for c in self._NN_COLUMNS:
            v = s.get(c)
            if v is not None and v.ndim == 2 and (v.shape[1] > 1 or (v != self._MATRIX_SPEC[c][0]).any()):
                out[c] = v[pos]
        return out

    def get_winner_knn_stats(self, num_beams=None, tokenizer=None):
        """The winning beam of every prompt, one row per step: prompt, step, token (the
        token generated at that step), mean_top_dist, nearest_dist, searched (0/1),
        knn_share, ... (1-D columns only, so pandas.DataFrame(...) works; the neighbours
        themselves are in get_winner_neighbours). With a tokenizer, adds token_text.
        Returns None if no winner is available."""
        w = self._winner_full(num_beams, tokenizer=tokenizer)
        if w is None:
            return None
        return {c: v for c, v in w.items() if np.ndim(v) == 1}

    def _winner_full(self, num_beams=None, tokenizer=None):
        """Winner table including the 2-D neighbour columns (nn_*), one row per step."""
        num_beams = num_beams or self._num_beams
        parts = []
        if self._loaded_winner is not None:
            parts.append(self._loaded_winner)
        parts += self._flushed_winner
        pending = self._winner_tokens[self._n_flushed_prompts:]
        if self._knn_stats and pending:            # current call, not flushed yet
            if num_beams is None:
                raise ValueError("num_beams is needed to find the winning beam")
            parts.append(self._rows_to_winner(self._gpu_rows(), num_beams, pending,
                                              prompt_offset=self._prompt_base + self._n_flushed_prompts))
        parts = [p for p in parts if p["step"].size]
        if not parts:
            return None
        common = [c for c in self._WINNER_COLUMNS if all(c in p for p in parts)]
        w = {c: np.concatenate([p[c] for p in parts]) for c in common}
        for c in self._NN_COLUMNS:
            if all(c in p for p in parts):
                w[c] = self._stack_cand([p[c] for p in parts], [len(p["step"]) for p in parts], c)
        if "nn_ids" in w:
            if self._dp_last is not None:          # map with the index set on this wrapper
                w["nn_datapoint"], w["nn_pos"] = self._map_datapoints(w["nn_ids"])
            elif all("nn_datapoint" in p for p in parts):   # mapping saved in the file
                for c in ("nn_datapoint", "nn_pos"):
                    w[c] = self._stack_cand([p[c] for p in parts], [len(p["step"]) for p in parts], c)
        if "token_text" in parts[0] and all("token_text" in p for p in parts):
            w["token_text"] = np.concatenate([p["token_text"] for p in parts])
        if tokenizer is not None:
            w["token_text"] = np.array([tokenizer.decode([int(t)]) if t >= 0 else "" for t in w["token"]])
        return w

    # ---------- training datapoints of the neighbours ----------

    def set_datapoint_index(self, last_token_idx):
        """last_token_idx[d] = datastore index of the last token of training datapoint d
        (datapoints stored back to back, in datastore order). Datapoint d covers
        last_token_idx[d-1] + 1 ... last_token_idx[d]. Can be set any time, also on a
        wrapper loaded with from_saved_stats; save_knn_stats then stores the mapping."""
        last = np.asarray(last_token_idx, dtype=np.int64).reshape(-1)
        if last.size and np.any(np.diff(last) <= 0):
            logger.warning("set_datapoint_index: indices are not strictly increasing; "
                           "the datapoint mapping assumes they are")
        self._dp_last = last
        logger.info(f"Datapoint index set: {last.size} datapoints, datastore entries 0..{last[-1] if last.size else -1}")

    def _map_datapoints(self, ids):
        """Datastore indices -> (datapoint id, position of the token inside the datapoint).
        -1 for empty slots and for indices past the last datapoint."""
        last = self._dp_last
        ids = np.asarray(ids, dtype=np.int64)
        valid = ids >= 0
        dp = np.searchsorted(last, np.where(valid, ids, 0), side="left")
        valid &= dp < last.size
        dpc = np.clip(dp, 0, max(last.size - 1, 0))
        start = np.where(dpc > 0, last[np.clip(dpc - 1, 0, None)] + 1, 0)
        return np.where(valid, dpc, -1), np.where(valid, ids - start, -1)

    def get_winner_neighbours(self, num_beams=None, tokenizer=None):
        """The winning beam's top-k neighbours at every step, one row per neighbour
        (dict of 1-D arrays, for pandas.DataFrame):
          prompt, step, token (winning token at that step), rank (0 = nearest),
          dstore_idx, dist, source ('search' / 'pointer' / 'cluster'),
          nn_val (token the neighbour predicts), predicts_token (nn_val == token),
          and with a datapoint index (set_datapoint_index, or saved in the file):
          datapoint, pos_in_datapoint, crossed_boundary (a pointer that came from the
          last token of the previous datapoint)."""
        w = self._winner_full(num_beams, tokenizer=tokenizer)
        if w is None or "nn_ids" not in w:
            logger.warning("No neighbours recorded (needs track_neighbours=True and this version)")
            return None
        ids = w["nn_ids"].astype(np.int64)
        ok = ids >= 0
        r_i, k_i = np.nonzero(ok)
        out = {"prompt": w["prompt"][r_i], "step": w["step"][r_i], "token": w["token"][r_i]}
        if "token_text" in w:
            out["token_text"] = w["token_text"][r_i]
        out["rank"] = k_i
        out["dstore_idx"] = ids[ok]
        out["dist"] = w["nn_dists"][ok].astype(np.float64)
        if "nn_src" in w:
            s = w["nn_src"][ok].astype(np.int64)
            out["source"] = np.where(s >= 0, self.SOURCE_NAMES[np.clip(s, 0, 2)], "")
        if "nn_vals" in w:
            out["nn_val"] = w["nn_vals"][ok].astype(np.int64)
            out["predicts_token"] = out["nn_val"] == out["token"]
            if tokenizer is not None:
                uniq, inv = np.unique(out["nn_val"], return_inverse=True)
                out["nn_val_text"] = np.array([tokenizer.decode([int(t)]) for t in uniq])[inv]
        if "nn_datapoint" in w:
            out["datapoint"] = w["nn_datapoint"][ok].astype(np.int64)
            out["pos_in_datapoint"] = w["nn_pos"][ok].astype(np.int64)
            if "source" in out:
                out["crossed_boundary"] = ((out["source"] == "pointer") & (out["pos_in_datapoint"] == 0)
                                           & (out["datapoint"] > 0))
        return out

    def summarize_winner_datapoints(self, num_beams=None, top=10, prompt_names=None):
        """Per prompt: the training datapoints that appear most often among the winning
        beam's top-k neighbours, with how many steps each appeared at and its share of
        all neighbour slots. Logged and returned as {prompt: list of rows}."""
        nb = self.get_winner_neighbours(num_beams)
        if nb is None or "datapoint" not in nb:
            logger.warning("No datapoint mapping: call set_datapoint_index(last_token_idx) first")
            return {}
        prompts = np.unique(nb["prompt"])
        labels = self._prompt_labels(prompts, prompt_names)
        result, lines = {}, []
        for q, lab in zip(prompts, labels):
            m = (nb["prompt"] == q) & (nb["datapoint"] >= 0)
            dp, st = nb["datapoint"][m], nb["step"][m]
            if dp.size == 0:
                continue
            uniq, counts = np.unique(dp, return_counts=True)
            order = np.argsort(-counts)[:top]
            n_steps = len(np.unique(nb["step"][nb["prompt"] == q]))
            rows = []
            for i in order:
                d = uniq[i]
                steps_with = len(np.unique(st[dp == d]))
                rows.append({"datapoint": int(d), "slots": int(counts[i]),
                             "share_of_slots": float(counts[i] / dp.size),
                             "steps": steps_with, "share_of_steps": steps_with / max(n_steps, 1)})
            result[int(q)] = rows
            lines.append(f"{lab}: {len(uniq)} distinct datapoints over {n_steps} steps")
            lines += [f"    datapoint {r['datapoint']:>9}  {100 * r['share_of_slots']:5.1f}% of slots, "
                      f"at {r['steps']} steps ({100 * r['share_of_steps']:.0f}%)" for r in rows]
        logger.info("Training datapoints behind the winning beam's neighbours:\n" + "\n".join(lines))
        return result

    # ---------- all beams ----------

    def get_knn_stats(self):
        """Every beam, one row per (generation, step, beam), as a dict of 1-D numpy arrays
        (pandas.DataFrame(...) works directly). Loaded rows first, then live ones."""
        return {c: v for c, v in self._all_rows().items() if np.ndim(v) == 1}

    def _all_rows(self):
        """All beams, including the 2-D candidate / neighbour columns."""
        live = self._live_knn_stats()
        loaded = self._loaded_rows
        if loaded is None:
            return live
        if live["step"].size == 0:
            return dict(loaded)
        live = dict(live)
        live["gen"] = live["gen"] + loaded["gen"].max() + 1
        if "prompt_id" not in loaded:
            live.pop("prompt_id", None)
        return self._concat_rows([loaded, live])

    def _concat_rows(self, parts):
        out = {}
        if all("prompt_id" in p for p in parts):
            out["prompt_id"] = np.concatenate([np.asarray(p["prompt_id"], dtype=np.int64) for p in parts])
        for c in self._STAT_COLUMNS:
            if c in self._CAND_COLUMNS:
                out[c] = self._stack_cand([p[c] for p in parts], [len(p["gen"]) for p in parts], c)
            else:
                out[c] = np.concatenate([p[c] for p in parts])
        return out

    def _live_knn_stats(self):
        """Rows of this session not loaded from a file: finished calls (CPU) + current (GPU)."""
        parts = list(self._flushed_rows)
        gpu = self._gpu_rows()
        if gpu["step"].size:
            parts.append(gpu)
        if not parts:
            return gpu
        return parts[0] if len(parts) == 1 else self._concat_rows(parts)

    def _gpu_rows(self):
        """The not-yet-flushed steps as CPU numpy rows. Each field is stacked on the device
        first, so there is one copy per field rather than one per step."""
        entries = self._knn_stats
        out = {}
        if not entries:
            for name in self._STAT_COLUMNS:
                fill, dt = self._MATRIX_SPEC.get(name, (0, np.float64))
                out[name] = np.zeros((0, 1), dtype=dt) if name in self._MATRIX_SPEC else np.array([])
            out["prompt_id"] = np.array([], dtype=np.int64)
            return out
        Bs = [e["n_candidates"].numel() for e in entries]
        out["gen"] = np.repeat([e["gen"] for e in entries], Bs)
        out["step"] = np.repeat([e["step"] for e in entries], Bs)
        out["beam"] = np.concatenate([np.arange(B) for B in Bs])
        for name in ("n_candidates", "n_top", "mean_top_dist", "nearest_dist", "searched", "n_pointers"):
            out[name] = torch.cat([e[name].reshape(-1).float() for e in entries]).cpu().numpy()
        for name in ("parent", "token"):
            out[name] = torch.cat([
                e[name].reshape(-1).long() if e.get(name) is not None else
                (torch.arange(B) if name == "parent" else torch.full((B,), -1)).to(e["n_candidates"].device)
                for e, B in zip(entries, Bs)]).cpu().numpy()
        for name in self._CAND_COLUMNS:
            fill, dt = self._MATRIX_SPEC[name]
            have = [e[name] for e in entries if e.get(name) is not None]
            if not have:
                out[name] = np.full((sum(Bs), 1), fill, dtype=dt)
                continue
            width = max(t.shape[1] for t in have)
            dev = have[0].device
            blocks = []
            for e, B in zip(entries, Bs):
                t = e.get(name)
                if t is None:
                    t = torch.full((B, width), fill, device=dev,
                                   dtype=torch.float32 if np.issubdtype(dt, np.floating) else torch.long)
                elif t.shape[1] < width:
                    t = torch.nn.functional.pad(t.float() if np.issubdtype(dt, np.floating) else t.long(),
                                                (0, width - t.shape[1]), value=fill)
                blocks.append(t.float() if np.issubdtype(dt, np.floating) else t.long())
            out[name] = torch.cat(blocks).cpu().numpy().astype(dt)
        # global prompt ids (known once num_beams is), so prompts stay numbered across flushes
        nb = self._num_beams
        if nb:
            local = self._prompt_ids(out, nb, use_stored=False)
            out["prompt_id"] = local + self._prompt_base + self._n_flushed_prompts
        else:
            out["prompt_id"] = np.full(out["gen"].shape, -1, dtype=np.int64)
        return out

    def flush_knn_stats(self):
        """Move the current stats off the GPU. Called automatically after every generate()
        (also through a pipeline); call it yourself only if you use add_winner_tokens by
        hand. Keeps the winning beam's table, plus every beam if keep_all_beams=True or
        if the winner of these prompts is unknown (so nothing is lost)."""
        if not self._knn_stats:
            return
        rows = self._gpu_rows()
        self._knn_stats = []                       # GPU tensors released here
        if torch.cuda.is_available():
            torch.cuda.empty_cache()               # hand the freed blocks back (fragmentation)
        nb = self._num_beams
        if not nb:
            logger.warning("flush_knn_stats: num_beams unknown, keeping all beams")
            self._flushed_rows.append(rows)
            return
        n_here = int(self._prompt_ids(rows, nb, use_stored=False).max()) + 1
        start = self._n_flushed_prompts
        tokens = self._winner_tokens[start:start + n_here]
        have_winner = len(tokens) == n_here and all(t is not None for t in tokens)
        if have_winner:
            self._flushed_winner.append(
                self._rows_to_winner(rows, nb, tokens, prompt_offset=self._prompt_base + start))
        else:
            logger.warning(f"No winning sequence for {n_here - len(tokens)} of the {n_here} prompts of "
                           "this generate() call: keeping all their beams instead")
            self._winner_tokens += [None] * (start + n_here - len(self._winner_tokens))
        if self.keep_all_beams or not have_winner:
            self._flushed_rows.append(rows)
        self._n_flushed_prompts = start + n_here

    @classmethod
    def _stack_cand(cls, parts, lengths, name):
        """Stack (rows, N) blocks, padding to the widest N; missing blocks are empty."""
        width = max([p.shape[1] for p in parts if p is not None and p.ndim == 2] + [1])
        fill, dt = cls._MATRIX_SPEC[name]
        out = []
        for p, n in zip(parts, lengths):
            blk = np.full((n, width), fill, dtype=dt)
            if p is not None and p.ndim == 2:
                blk[:, :p.shape[1]] = p
            out.append(blk)
        return np.concatenate(out) if out else np.zeros((0, width), dtype=dt)

    def _prompt_ids(self, s, num_beams, use_stored=True):
        """Prompt index of every row. Rows of one step are laid out like HF beam search:
        prompt 0's beams, then prompt 1's, ... (row // num_beams). Prompts from later
        generate() calls continue the numbering, so one batched call or one call per
        prompt give the same ids. Rows that carry a prompt_id (set when the stats left
        the GPU) keep it."""
        stored = s.get("prompt_id") if use_stored else None
        if stored is not None and len(stored) == len(s["beam"]) and len(stored) and np.all(stored >= 0):
            return np.asarray(stored, dtype=np.int64)
        prompt = np.empty(s["beam"].shape, dtype=np.int64)
        offset = 0
        for g in np.unique(s["gen"]):
            m = s["gen"] == g
            rows = s["beam"][m].astype(np.int64)
            if (rows.max() + 1) % num_beams != 0:
                logger.warning(f"generation {int(g)}: {rows.max() + 1} rows is not a multiple of "
                               f"num_beams={num_beams}")
            prompt[m] = offset + rows // num_beams
            offset += int(rows.max()) // num_beams + 1
        return prompt

    def get_knn_stats_per_prompt(self, num_beams=None):
        """All beams: per (prompt, step) the mean over the prompt's beams (NaNs skipped)
        of each metric, plus the std over beams of mean_top_dist."""
        num_beams = num_beams or self._num_beams
        s = self._all_rows()
        if s["step"].size == 0:
            return {}
        prompt = self._prompt_ids(s, num_beams)
        step = s["step"].astype(np.int64)
        key = prompt * (step.max() + 1) + step
        uk, inv = np.unique(key, return_inverse=True)
        out = {"prompt": uk // (step.max() + 1), "step": uk % (step.max() + 1),
               "n_beams": np.bincount(inv, minlength=uk.size)}

        def by_group(v):
            v = v.astype(np.float64)
            ok = np.isfinite(v)
            vz = np.where(ok, v, 0.0)
            cnt = np.bincount(inv, weights=ok, minlength=uk.size)
            mean = np.bincount(inv, weights=vz, minlength=uk.size) / np.maximum(cnt, 1)
            sq = np.bincount(inv, weights=vz ** 2, minlength=uk.size) / np.maximum(cnt, 1)
            std = np.sqrt(np.maximum(sq - mean ** 2, 0))
            return np.where(cnt > 0, mean, np.nan), np.where(cnt > 0, std, np.nan)

        for name in ("n_candidates", "mean_top_dist", "nearest_dist", "searched", "n_pointers"):
            out[name], std = by_group(s[name])
            if name == "mean_top_dist":
                out["mean_top_dist_std"] = std
        return out

    def _has_rows(self):
        return self._loaded_rows is not None or bool(self._flushed_rows) or len(self._knn_stats) > 0

    def _has_winner(self):
        return (self._loaded_winner is not None or bool(self._flushed_winner)
                or (len(self._knn_stats) > 0 and len(self._winner_tokens) > self._n_flushed_prompts))

    def _resolve_beams(self, beams):
        """'winner' or 'all'; None = winner when available. Falls back with a warning
        instead of failing."""
        if beams is None:
            beams = "winner" if self._has_winner() else "all"
        if beams == "winner" and not self._has_winner():
            logger.warning("No winning-beam data (call add_winner_tokens after generate); "
                           "using the mean over all beams")
            beams = "all"
        if beams == "all" and not self._has_rows():
            if self._has_winner():
                logger.warning("Only the winning beam was saved; using it")
                beams = "winner"
        return beams

    def _per_prompt_table(self, num_beams, beams):
        """(prompt, step) table used by the plots: the winner's values, or beam means."""
        if beams == "winner":
            w = self._winner_full(num_beams)
            if w is None:
                return {}
            out = {c: w[c] for c in ("prompt", "step", "mean_top_dist", "searched", "token",
                                     "knn_share") if c in w}
            out["mean_top_dist_std"] = np.full(w["step"].shape, np.nan)
            return out
        return self.get_knn_stats_per_prompt(num_beams)

    # ---------- saving / loading ----------

    def pop_knn_stats(self, num_beams=None, prompt_names=None, beams="winner", tokenizer=None,
                      datapoint_last_idx=None, **extra_meta):
        """Take the stats recorded so far out of the wrapper (as CPU numpy arrays, the same
        content save_knn_stats would write) and clear the wrapper. Call it after each
        batch and keep the parts in your script; combine them at the end with
        RetomatonWrapper.from_saved_stats(parts) and save once:
            parts.append(knn_wrapper.pop_knn_stats(num_beams=5, prompt_names=batch_names))
            ...
            diag, meta = RetomatonWrapper.from_saved_stats(parts)
            diag.save_knn_stats("run.npz")"""
        arrays = self._stats_arrays(num_beams, prompt_names, beams, tokenizer, datapoint_last_idx, **extra_meta)
        self.reset_knn_stats()
        return arrays

    def save_knn_stats(self, path, num_beams=None, prompt_names=None, beams="winner", tokenizer=None,
                       datapoint_last_idx=None, **extra_meta):
        """Save the stats to a compressed .npz after generation.
        beams="winner": only the winning beam of each prompt (needs add_winner_tokens;
                        without it, all beams are saved instead, with a warning).
        beams="all":    every beam, plus the winner when available.
        tokenizer:      optional, stores the decoded text of each winner token.
        datapoint_last_idx: optional (same as set_datapoint_index): also stores which
                        training datapoint each of the winner's neighbours belongs to.
        num_beams, prompt_names, track_top_k, k and any extra key=value settings
        (e.g. lmbda=0.25) are stored as metadata. num_beams / prompt_names default to
        what this wrapper already knows (e.g. after from_saved_stats). Returns the path."""
        path = str(path) if str(path).lower().endswith(".npz") else f"{path}.npz"
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        arrays = self._stats_arrays(num_beams, prompt_names, beams, tokenizer, datapoint_last_idx, **extra_meta)
        np.savez_compressed(path, **arrays)
        logger.info(f"Saved kNN stats to {path}")
        return path

    def _stats_arrays(self, num_beams=None, prompt_names=None, beams="winner", tokenizer=None,
                      datapoint_last_idx=None, **extra_meta):
        """Everything save_knn_stats writes, as a dict of numpy arrays."""
        import json
        num_beams = num_beams or self._num_beams
        if prompt_names is None:
            prompt_names = getattr(self, "_all_prompt_names", None)
        self._num_beams = num_beams
        if datapoint_last_idx is not None:
            self.set_datapoint_index(datapoint_last_idx)
        winner = self._winner_full(num_beams, tokenizer=tokenizer) if self._has_winner() else None
        if beams == "winner" and winner is None:
            logger.warning("save_knn_stats: no winner tokens added, saving all beams instead")
            beams = "all"
        if beams == "all" and not self._has_rows():
            logger.warning("save_knn_stats: all beams were not kept (keep_all_beams=False), "
                           "saving the winning beam only")
            beams = "winner"
        rows = self._all_rows() if beams == "all" else None
        if rows is not None and rows["step"].size:
            n_prompts = int(self._prompt_ids(rows, num_beams).max()) + 1
        else:
            n_prompts = int(winner["prompt"].max()) + 1 if winner is not None and winner["prompt"].size else 0
        meta = {"beams": beams, "num_beams": num_beams, "n_prompts": n_prompts,
                "track_top_k": self.track_top_k, "k": getattr(self, "k", None),
                "lmbda": self._get_lmbda(),
                "knn_temperature": getattr(self, "knn_temperature", None),
                "prompt_names": None if prompt_names is None else
                    ({str(k): str(v) for k, v in prompt_names.items()} if isinstance(prompt_names, dict)
                     else [str(n) for n in prompt_names]),
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"), **extra_meta}
        arrays = {"__meta__": np.array(json.dumps(meta, default=str))}
        if winner is not None:
            arrays.update({f"w_{c}": self._compact(v) for c, v in winner.items()})
        if rows is not None:
            arrays.update({c: self._compact(v) for c, v in rows.items()})
            arrays["prompt_id"] = self._compact(self._prompt_ids(rows, num_beams))
        logger.info(f"kNN stats: {beams} beams, {n_prompts} prompts")
        return arrays

    def load_knn_stats(self, paths):
        """Load one or more files written by save_knn_stats (replacing what this wrapper
        holds). Several files are appended in order; prompt numbering continues across
        files. Returns the metadata (a list if several files)."""
        import json
        if isinstance(paths, (str, os.PathLike, dict)):
            paths = [paths]
        row_parts, win_parts, metas = [], [], []
        gen_off, prompt_off = 0, 0
        for pth in paths:
            with (_ArraysFile(pth) if isinstance(pth, dict) else np.load(pth, allow_pickle=False)) as f:
                meta = json.loads(str(f["__meta__"])) if "__meta__" in f.files else {}
                rows = ({c: (f[c] if c in f.files else None) for c in self._STAT_COLUMNS + ("prompt_id",)}
                        if "step" in f.files else None)
                win = ({k[2:]: f[k] for k in f.files if k.startswith("w_")}
                       if "w_step" in f.files else None)
            nb = meta.get("num_beams")
            if rows is not None:
                if rows["parent"] is None:
                    rows["parent"] = rows["beam"].astype(np.int64)
                    logger.warning(f"{pth}: no beam-reorder data; search-aligned plots will be wrong")
                if rows["token"] is None:
                    rows["token"] = np.full(rows["beam"].shape, -1, dtype=np.int64)
                for c in self._CAND_COLUMNS:
                    if rows[c] is None:
                        fill, dt = self._MATRIX_SPEC[c]
                        rows[c] = np.full((rows["beam"].shape[0], 1), fill, dtype=dt)
                if rows["prompt_id"] is not None:
                    rows["prompt_id"] = rows["prompt_id"].astype(np.int64) + prompt_off
                else:
                    rows.pop("prompt_id")
                if rows["step"].size:
                    rows["gen"] = rows["gen"] + gen_off
                    gen_off = int(rows["gen"].max()) + 1
                row_parts.append(rows)
            if win is not None:
                win["prompt"] = win["prompt"] + prompt_off
                win_parts.append(win)
            n_prompts = meta.get("n_prompts")
            if n_prompts is None and rows is not None and nb:
                n_prompts = int(self._prompt_ids(rows, nb).max()) + 1
            prompt_off += int(n_prompts or 0)
            metas.append(meta)

        self._knn_stats, self._winner_tokens = [], []
        self._flushed_rows, self._flushed_winner, self._n_flushed_prompts = [], [], 0
        self._knn_gen_id, self._knn_step = -1, 0
        if row_parts and len(row_parts) < len(paths):
            logger.warning("Some files hold only the winning beam: the all-beams view uses only "
                           "the files saved with beams='all'")
        self._loaded_rows = self._concat_rows(row_parts) if row_parts else None
        if win_parts:
            keys = set.intersection(*(set(p) for p in win_parts))
            self._loaded_winner = {c: np.concatenate([p[c] for p in win_parts]) for c in keys}
        else:
            self._loaded_winner = None
        if len({m.get("num_beams") for m in metas}) > 1:
            logger.warning("Loaded files use different num_beams values")
        if len({m.get("track_top_k") for m in metas}) > 1:
            logger.warning("Loaded files use different track_top_k values")
        self._num_beams = metas[0].get("num_beams") if metas else None
        if metas and metas[0].get("track_top_k") is not None:
            self.track_top_k = metas[0]["track_top_k"]
        if metas and metas[0].get("k") is not None and getattr(self, "k", None) is None:
            self.k = metas[0]["k"]
        if metas and metas[0].get("lmbda") is not None and getattr(self, "lmbda", None) is None:
            self.lmbda = metas[0]["lmbda"]
        if metas and metas[0].get("knn_temperature") is not None and getattr(self, "knn_temperature", None) is None:
            self.knn_temperature = metas[0]["knn_temperature"]
        # prompt names of all files, in order
        names = []
        for m in metas:
            pn, n = m.get("prompt_names"), int(m.get("n_prompts") or 0)
            if isinstance(pn, dict):
                pn = [pn.get(str(i), f"prompt {len(names) + i}") for i in range(n)]
            pn = list(pn or [])
            names += pn[:n] + [None] * max(0, n - len(pn))
        if metas:
            metas[0]["all_prompt_names"] = names if any(names) else None
        self._all_prompt_names = metas[0].get("all_prompt_names") if metas else None
        self._prompt_base = prompt_off
        logger.info(f"Loaded {len(paths)} part(s): {prompt_off} prompts")
        return metas[0] if len(metas) == 1 else metas

    @staticmethod
    def _compact(v):
        """Smaller integer type for saving when the values fit (ids, tokens)."""
        v = np.asarray(v)
        if v.dtype == np.int64 and v.size and v.min() >= -2 ** 31 and v.max() < 2 ** 31:
            return v.astype(np.int32)
        return v

    @classmethod
    def from_saved_stats(cls, paths):
        """A stats-only wrapper for diagnostics: no model, datastore or GPU needed.
            diag, meta = RetomatonWrapper.from_saved_stats("run1.npz")
            diag.plot_knn_stats_per_prompt(path="dist.pdf", prompt_names=meta["prompt_names"])"""
        self = cls.__new__(cls)               # skip __init__: nothing to load
        self.k, self.track_top_k, self.track_knn_stats, self._num_beams = None, None, False, None
        self.lmbda, self.track_token_candidates = None, None
        self.track_neighbours, self._dp_last = False, None
        self.reset_knn_stats()
        meta = self.load_knn_stats(paths)
        if self.k is None:
            self.k = self.track_top_k
        return self, meta

    # ---------- summaries and plots ----------

    @staticmethod
    def _prompt_labels(prompts, prompt_names=None):
        """Label for each prompt index. prompt_names: list (in prompt order) or dict
        {prompt index: name}. Missing or extra names only log a warning; prompts without
        a name are labelled "prompt <i>"."""
        labels = [f"prompt {q}" for q in prompts]
        if prompt_names is None:
            return labels
        if isinstance(prompt_names, dict):
            names = {int(k): str(v) for k, v in prompt_names.items() if v is not None}
        else:
            names = {i: str(v) for i, v in enumerate(prompt_names) if v is not None}
        missing = [int(q) for q in prompts if int(q) not in names]
        extra = sorted(set(names) - {int(q) for q in prompts})
        if missing or extra:
            logger.warning(f"prompt_names: {len(names)} names for {len(prompts)} prompts "
                           f"(no name for {missing}, unused names for {extra}); "
                           f"unnamed prompts are labelled 'prompt <i>'")
        return [names.get(int(q), lab) for q, lab in zip(prompts, labels)]

    def summarize_knn_stats_per_prompt(self, num_beams=None, skip_prompt_step=True,
                                       prompt_names=None, beams=None):
        """One row per prompt: mean top-k distance over the steps (winning beam, or the
        beam mean with beams='all'). Also logged as a table."""
        beams = self._resolve_beams(beams)
        p = self._per_prompt_table(num_beams, beams)
        if not p:
            return {}
        if skip_prompt_step:
            keep = p["step"] > 0
            p = {k: v[keep] for k, v in p.items()}
        prompts = np.unique(p["prompt"])
        summary = {"prompt": prompts,
                   "n_steps": np.array([(p["prompt"] == q).sum() for q in prompts])}
        vals = []
        for q in prompts:
            v = p["mean_top_dist"][p["prompt"] == q]
            v = v[np.isfinite(v)]
            vals.append(v.mean() if v.size else np.nan)
        summary["mean_top_dist"] = np.array(vals)
        has_share = "knn_share" in p and np.isfinite(p["knn_share"]).any()
        if has_share:
            summary["knn_share"] = np.array([np.nanmean(p["knn_share"][p["prompt"] == q])
                                             if np.isfinite(p["knn_share"][p["prompt"] == q]).any()
                                             else np.nan for q in prompts])
        k = self.track_top_k or self.k
        summary["name"] = np.array(self._prompt_labels(prompts, prompt_names), dtype=object)
        w = max(6, max(len(n) for n in summary["name"]))
        lines = [f"{'prompt':<{w}} {'steps':>6} {f'top-{k} dist':>14}" + (f" {'kNN share':>10}" if has_share else "")]
        for i in range(prompts.size):
            lines.append(f"{summary['name'][i]:<{w}} {summary['n_steps'][i]:>6} "
                         f"{summary['mean_top_dist'][i]:>14.4f}"
                         + (f" {summary['knn_share'][i]:>10.3f}" if has_share else ""))
        who = "winning beam" if beams == "winner" else "mean over beams"
        logger.info(f"Mean top-k kNN distance per prompt ({who}, averaged over steps):\n"
                    + "\n".join(lines))
        return summary

    @staticmethod
    def _rolling_mean(y, window):
        """Centred moving average that skips NaNs (window <= 1: unchanged)."""
        y = np.asarray(y, dtype=np.float64)
        if window is None or window <= 1 or y.size == 0:
            return y
        window = min(int(window), y.size)        # np.convolve 'same' grows the output otherwise
        ok = np.isfinite(y)
        kern = np.ones(window)
        num = np.convolve(np.where(ok, y, 0.0), kern, mode="same")
        den = np.convolve(ok.astype(np.float64), kern, mode="same")
        return np.where(den > 0, num / np.maximum(den, 1), np.nan)

    @staticmethod
    def _show_or_close(fig, show):
        """show=True: display the figure (inline in a notebook); else just free it."""
        import matplotlib.pyplot as plt
        if show:
            try:
                from IPython.display import display
                display(fig)
            except ImportError:
                plt.show()
        plt.close(fig)

    @staticmethod
    def _save_pdf(fig, path):
        path = str(path) if str(path).lower().endswith(".pdf") else f"{path}.pdf"
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        fig.savefig(path, format="pdf", bbox_inches="tight")
        return path

    def plot_knn_stats_per_prompt(self, num_beams=None, path="knn_stats_per_prompt.pdf",
                                  skip_prompt_step=False, prompt_names=None, smooth=25,
                                  ncols=2, ylim_quantile=0.995, share_x=True, beams=None,
                                  show=False):
        """One panel per prompt. Thin line: mean top-k distance at each step (winning beam
        by default; beams='all' for the mean over beams). Bold line: moving average over
        `smooth` steps. Strip under each panel: faiss searches (winner: black = searched;
        all beams: darker = more beams searched). The shared y-axis is cut at the
        `ylim_quantile` quantile so rare spikes don't flatten everything (None = no cut)."""
        return self._plot_metric_per_prompt(
            "mean_top_dist", num_beams=num_beams, path=path, skip_prompt_step=skip_prompt_step,
            prompt_names=prompt_names, smooth=smooth, ncols=ncols, ylim_quantile=ylim_quantile,
            share_x=share_x, beams=beams, show=show)

    def plot_knn_share_per_prompt(self, num_beams=None, path="knn_share_per_prompt.pdf",
                                  skip_prompt_step=False, prompt_names=None, smooth=25,
                                  ncols=2, share_x=True, show=False):
        """One panel per prompt: the retomaton's share of the probability of the winning
        token at each step, lmbda*p_knn / (lmbda*p_knn + (1-lmbda)*p_lm), for the winning
        beam. 1 = the token's probability came from the retomaton, 0 = from the LM. The
        dotted line is lmbda: where kNN and LM gave the token the same probability.
        Same layout as plot_knn_stats_per_prompt, with the search strip underneath."""
        return self._plot_metric_per_prompt(
            "knn_share", num_beams=num_beams, path=path, skip_prompt_step=skip_prompt_step,
            prompt_names=prompt_names, smooth=smooth, ncols=ncols, ylim_quantile=None,
            share_x=share_x, beams="winner", show=show)

    def _plot_metric_per_prompt(self, metric, num_beams=None, path=None, skip_prompt_step=False,
                                prompt_names=None, smooth=25, ncols=2, ylim_quantile=0.995,
                                share_x=True, beams=None, show=False):
        import matplotlib.pyplot as plt
        from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

        beams = self._resolve_beams(beams)
        num_beams = num_beams or self._num_beams
        p = self._per_prompt_table(num_beams, beams)
        if not p:
            logger.info("No kNN stats recorded, nothing to plot")
            return None
        is_share = metric == "knn_share"
        if is_share and (beams != "winner" or metric not in p or not np.isfinite(p[metric]).any()):
            logger.warning("No kNN share available: it needs the winning beam, lmbda, and stats "
                           "recorded with this version (track_token_candidates > 0)")
            return None
        if skip_prompt_step:
            keep = p["step"] > 0
            p = {k: v[keep] for k, v in p.items()}
        prompts = np.unique(p["prompt"])
        labels = self._prompt_labels(prompts, prompt_names)
        k = self.track_top_k or self.k
        n = prompts.size
        ncols = max(1, min(ncols, n))
        nrows = int(np.ceil(n / ncols))

        all_d = p[metric][np.isfinite(p[metric])]
        y_hi = np.quantile(all_d, ylim_quantile) * 1.05 if (ylim_quantile and all_d.size) else None
        y_lo = np.quantile(all_d, 1 - ylim_quantile) * 0.9 if (ylim_quantile and all_d.size) else None
        x_lo, x_hi = p["step"].min() - 0.5, p["step"].max() + 0.5

        fig_h = 2.45 * nrows + 0.8
        fig = plt.figure(figsize=(6.2 * ncols, fig_h))
        outer = GridSpec(nrows, ncols, figure=fig, hspace=0.55, wspace=0.12,
                         top=1 - 0.75 / fig_h, bottom=0.45 / fig_h)
        raw_c, smooth_c = "#9ab7e0", "#1c4e9c"
        cmap_s = plt.get_cmap("Greys").copy()
        cmap_s.set_bad("white")
        first_ax = None
        unit = "steps" if beams == "winner" else "beam-steps"
        for i, q in enumerate(prompts):
            r, c = divmod(i, ncols)
            inner = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[r, c],
                                            height_ratios=[1, 0.2], hspace=0.06)
            ax = fig.add_subplot(inner[0], sharey=first_ax)
            ax_s = fig.add_subplot(inner[1], sharex=ax)
            first_ax = first_ax or ax

            m = p["prompt"] == q
            st, d, srch = p["step"][m], p[metric][m], p["searched"][m]
            ax.plot(st, d, color=raw_c, lw=0.6, alpha=0.8)
            ax.plot(st, self._rolling_mean(d, smooth), color=smooth_c, lw=1.6)
            if is_share:
                ax.set_ylim(-0.03, 1.03)
                lm = self._get_lmbda()
                if lm is not None:
                    ax.axhline(lm, color="#c92a2a", lw=0.8, ls=":")
            elif y_hi is not None:
                ax.set_ylim(y_lo, y_hi)
                n_cut = int((d > y_hi).sum())
                if n_cut:
                    ax.text(0.995, 0.97, f"{n_cut} step{'s' if n_cut > 1 else ''} above axis",
                            transform=ax.transAxes, ha="right", va="top", fontsize=7, color="#666")
            ax.grid(alpha=0.25, lw=0.5)
            ax.tick_params(labelbottom=False, labelsize=8)
            if c != 0:
                ax.tick_params(labelleft=False)
            frac = float(np.nanmean(srch)) if srch.size else np.nan
            extra = (f"   ·   mean share: {np.nanmean(d):.2f}" if is_share and np.isfinite(d).any() else "")
            ax.set_title(f"{labels[i]}   ·   searches: {100 * frac:.0f}% of {unit}{extra}",
                         fontsize=9, loc="left")

            full = np.full(int(st.max() - st.min() + 1), np.nan)
            full[(st - st.min()).astype(int)] = srch
            ax_s.imshow(full[None, :], aspect="auto", cmap=cmap_s, vmin=0, vmax=1,
                        extent=(st.min() - 0.5, st.max() + 0.5, 0, 1), interpolation="nearest")
            ax_s.set_yticks([])
            ax_s.set_ylabel("search", rotation=0, ha="right", va="center", fontsize=7)
            ax_s.tick_params(labelsize=8)
            if share_x:
                ax.set_xlim(x_lo, x_hi)
            last_in_col = (r == nrows - 1) or (i + ncols >= n)
            ax_s.tick_params(labelbottom=last_in_col)
            if last_in_col:
                ax_s.set_xlabel("Generation step", fontsize=9)

        who = "winning beam" if beams == "winner" else f"mean over {num_beams} beams"
        smooth_txt = f"bold = {smooth}-step moving average; " if smooth and smooth > 1 else ""
        strip_txt = ("black = the winning beam ran a faiss search" if beams == "winner"
                     else "grey strip = fraction of beams that ran a faiss search")
        if is_share:
            lm = self._get_lmbda()
            ylab = "Retomaton share of p(winning token)"
            title = (f"Retomaton's share of the winning token's probability (λ = {lm})\n"
                     f"{smooth_txt}dotted = λ (kNN and LM agree); {strip_txt}")
        else:
            ylab = f"Mean top-{k} distance ({who})"
            title = f"Mean top-{k} kNN distance per prompt ({who})\n{smooth_txt}{strip_txt}"
        fig.text(0.07, 0.5, ylab, rotation=90, va="center", ha="center", fontsize=10)
        fig.suptitle(title, fontsize=11, y=1 - 0.12 / fig_h, va="top")
        path = self._save_pdf(fig, path) if path else None
        self._show_or_close(fig, show)
        if path:
            logger.info(f"Saved per-prompt {'kNN share' if is_share else 'kNN distance'} plot to {path}")
        return path

    def _winner_aligned_windows(self, num_beams, window, onset_only):
        """Winner only: the distance from `window` steps before to after each search."""
        w = self._winner_full(num_beams)
        W, out = int(window), {}
        for q in np.unique(w["prompt"]):
            m = w["prompt"] == q
            order = np.argsort(w["step"][m])
            st, D, S = w["step"][m][order], w["mean_top_dist"][m][order], w["searched"][m][order] > 0.5
            T = int(st.max()) + 1
            Dg = np.full(T, np.nan)
            Sg = np.zeros(T, dtype=bool)
            Dg[st], Sg[st] = D, S
            ev = Sg.copy()
            ev[0] = False                                     # prompt step: always a search
            if onset_only:
                ev[1:] &= ~Sg[:-1]
            et = np.flatnonzero(ev)
            if et.size == 0:
                continue
            idx = et[:, None] + np.arange(-W, W + 1)[None, :]
            ok = (idx >= 0) & (idx < T)
            win = np.full(idx.shape, np.nan)
            win[ok] = Dg[idx[ok]]
            out[int(q)] = win
        return out

    def _search_aligned_windows(self, num_beams, window, onset_only):
        """All beams: follow each hypothesis through the beam reorders and cut the
        distance from `window` steps before to `window` steps after each search.
        Returns {prompt id: (n_events, 2 * window + 1) array}, NaN where out of range.
        Before the search: the hypothesis' own ancestors. After: the mean over all its
        descendants still in the beam (NaN if none)."""
        s = self._all_rows()
        prompt_of_row = self._prompt_ids(s, num_beams)
        W = int(window)
        out = defaultdict(list)
        for g in np.unique(s["gen"]):
            m = s["gen"] == g
            steps = s["step"][m].astype(np.int64)
            T, B = int(steps.max()) + 1, int(s["beam"][m].max()) + 1
            D = np.full((T, B), np.nan)
            S = np.zeros((T, B), dtype=bool)
            P = np.tile(np.arange(B), (T, 1))
            PR = np.zeros(B, dtype=np.int64)
            rows = s["beam"][m].astype(np.int64)
            D[steps, rows] = s["mean_top_dist"][m]
            S[steps, rows] = s["searched"][m] > 0.5
            P[steps, rows] = np.clip(s["parent"][m], 0, B - 1)
            PR[rows] = prompt_of_row[m]

            # anc[j][t, r]: row at step t - j that (t, r) descends from (-1 if t - j < 0)
            tt = np.arange(T)[:, None]
            cur = np.tile(np.arange(B), (T, 1))
            anc = []
            for j in range(W + 1):
                anc.append(np.where(tt - j >= 0, cur, -1))
                prev = np.clip(tt - j, 0, T - 1)
                cur = np.where(tt - j >= 1, P[prev, cur], cur)

            ev = S.copy()
            if onset_only:
                prev_s = np.zeros_like(S)
                prev_s[1:] = S[np.arange(T - 1)[:, None], P[1:]]
                ev &= ~prev_s
            ev[0] = False                                      # prompt step: every beam searches
            et, er = np.nonzero(ev)
            if et.size == 0:
                continue
            win = np.full((et.size, 2 * W + 1), np.nan)
            for j in range(W + 1):
                ok = et - j >= 0
                a = anc[j][et[ok], er[ok]]
                win[np.flatnonzero(ok), W - j] = D[et[ok] - j, a]
            for j in range(1, W + 1):
                t2 = np.arange(j, T)
                if t2.size == 0:
                    break
                a = anc[j][t2]
                key = np.repeat(t2 - j, B) * B + a.reshape(-1)
                vals = D[t2].reshape(-1)
                okv = np.isfinite(vals)
                sums = np.bincount(key[okv], weights=vals[okv], minlength=T * B)
                cnts = np.bincount(key[okv], minlength=T * B)
                ek = et * B + er
                has = cnts[ek] > 0
                win[np.flatnonzero(has), W + j] = sums[ek[has]] / cnts[ek[has]]
            for q in np.unique(PR[er]):
                out[int(q)].append(win[PR[er] == q])
        return {q: np.concatenate(v) for q, v in out.items()}

    def plot_distance_around_searches(self, num_beams=None, path="knn_distance_around_searches.pdf",
                                      window=30, onset_only=True, prompt_names=None,
                                      normalize=True, beams=None, show=False):
        """Search-triggered average: the mean top-k distance in the steps before and after
        a faiss search (step 0), averaged over all searches of a prompt. Winning beam by
        default; beams='all' follows every hypothesis through the beam reorders.
        onset_only: count a search only when the previous step did not search (the
        pointer chain just ran out). normalize: divide by the prompt's median distance."""
        import matplotlib.pyplot as plt
        import warnings

        beams = self._resolve_beams(beams)
        num_beams = num_beams or self._num_beams
        wins = (self._winner_aligned_windows(num_beams, window, onset_only) if beams == "winner"
                else self._search_aligned_windows(num_beams, window, onset_only))
        if not wins:
            logger.info("No searches found after the prompt step, nothing to plot")
            return None
        p = self._per_prompt_table(num_beams, beams)
        prompts = np.array(sorted(wins))
        labels = self._prompt_labels(prompts, prompt_names)
        x = np.arange(-window, window + 1)
        k = self.track_top_k or self.k

        fig, ax = plt.subplots(figsize=(9, 5))
        cmap = plt.get_cmap("tab20" if prompts.size > 10 else "tab10")
        curves = []
        for i, q in enumerate(prompts):
            w = wins[q]
            if normalize:
                d = p["mean_top_dist"][(p["prompt"] == q) & (p["step"] > 0)]
                w = w / (np.nanmedian(d) if np.isfinite(d).any() else np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                y = np.nanmean(w, axis=0)
            curves.append(y)
            ax.plot(x, y, color=cmap(i % cmap.N), lw=1, alpha=0.55,
                    label=f"{labels[i]} (n={w.shape[0]})")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            overall = np.nanmean(np.vstack(curves), axis=0)
        ax.plot(x, overall, color="black", lw=2.4, label="mean over prompts")
        ax.axvline(0, color="#c92a2a", lw=1.2, ls="--")
        ax.text(0.5, 0.98, "search", color="#c92a2a", fontsize=9, ha="left", va="top",
                transform=ax.get_xaxis_transform())
        if normalize:
            ax.axhline(1.0, color="#888", lw=0.8, ls=":")
        ax.set_xlabel("Steps relative to the search (negative = before)")
        ax.set_ylabel(f"Mean top-{k} distance" + (" / prompt median" if normalize else ""))
        ax.grid(alpha=0.25, lw=0.5)
        kind = "first search after pointer-only steps" if onset_only else "every search"
        who = "winning beam" if beams == "winner" else "all beams"
        ax.set_title(f"kNN distance around faiss searches ({who}, {kind})", fontsize=11)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=8)
        path = self._save_pdf(fig, path) if path else None
        self._show_or_close(fig, show)
        if path:
            logger.info(f"Saved search-aligned distance plot to {path}")
        return path

    def _replay_lookup_stats(self):
        """Apply the original per-beam counter logic to the stored search masks."""
        if not self._pending_search_masks:
            return
        flat = torch.cat([m.reshape(-1) for m in self._pending_search_masks]).cpu().numpy()
        self._pending_search_masks = []
        hits = np.flatnonzero(flat)
        if hits.size == 0:
            self.no_lookup_counter += int(flat.size)
            return
        gaps = np.diff(np.concatenate([[-1], hits])) - 1     # beams without a search before each search
        gaps[0] += self.no_lookup_counter
        self.no_lookup_counter_history.extend(gaps.tolist())
        self.no_lookup_counter = int(flat.size - 1 - hits[-1])

    # ==================================================================
    # Original per-beam loop (used when the keys are not available).
    # ==================================================================

    def post_forward_hook_loop(self, module, input, output):
        batch, time_dim, vocab_size = output.shape
        shift = 0 if self.is_encoder_decoder else 1

        lm_logits = output
        lm_logits = torch.nn.functional.log_softmax(lm_logits, dim=-1) # (batch, time, vocab)
        queries = self.activation_capturer.captured.to(self.device).float().contiguous() # (batch, time, dim) 
        
        beam_order = None
        if self.labels.shape[1]>1:
            # New batch for generation. Emptying the pointers and neighbors
            self.generate_cur_knns = [] #torch.tensor([], dtype=torch.int64)
        else:
            order = utils.get_retoMaton_beam_idx() # fetching order of beams from beam seach
            beam_order = order
            # Reorder the order of neighbors to match the beam
            reordered_curr_knns = [self.generate_cur_knns[i] for i in order]
            reordered_vals_at_knns = [self.all_vals_at_knns[i] for i in order]
            self.generate_cur_knns = reordered_curr_knns
            self.all_vals_at_knns =  reordered_vals_at_knns
            # Labels hold the token prediction of previous timestep.
            # If that matches the vals of the knns then it's a valid neighbnor to explore.
            for idx, (lab, vals) in enumerate(zip(self.labels, self.all_vals_at_knns)):
                knns = self.generate_cur_knns[idx]
                vals_are_correct_and_pointer_available = (vals == lab) & (knns < self.dstore_size - 1)
                self.generate_cur_knns[idx] = knns[vals_are_correct_and_pointer_available]
             
        nonpad_mask = torch.cat([
            torch.zeros([batch, time_dim - 1], dtype=torch.bool),
            torch.ones([batch, 1], dtype=torch.bool),
        ], axis=-1).to(self.device)

        captured_labels = None
        queries = queries[nonpad_mask] # (nonpad, dim)
        lm_logits = lm_logits[nonpad_mask] # (nonpad, vocab)

        all_knn_probs = []
        self.all_vals_at_knns = []
        new_generation = self.labels.shape[1] > 1
        step_dists, step_searched, step_n_ptr = [], [], []
        step_ids, step_src, step_vals = [], [], []

        for idx, timestep_query in enumerate(queries):
            perform_search = False
            extended_pointers = None
            if len(self.generate_cur_knns)<queries.shape[0]: # at first timestep filling the list of neighbors
                cur_knns = torch.tensor([], dtype=torch.int64)
            else:
                temp_knns = self.generate_cur_knns[idx]
                valid_mask = temp_knns != -1
                cur_knns = temp_knns[valid_mask]
            pointers = cur_knns + 1 # go to next entry usign pointer
            if (pointers == self.dstore_size).any():
                pointers[pointers == self.dstore_size] = self.dstore_size-1
            if self.no_pointer or cur_knns.numel() < self.min_knns: # too few neighbors
                perform_search = True
                self.no_lookup_counter_history.append(self.no_lookup_counter)
                self.no_lookup_counter = 0
            else:
                self.no_lookup_counter += 1

            if self.no_pointer:
                extended_pointers = None
            elif pointers.numel() >= self.max_knns:
                extended_pointers = pointers[:self.max_knns] # cap max neighbors
            else:
                extended_pointers = self.extend_pointers_using_clusters(pointers) # using valid neighbors extend to the cluster
            
            # sources of the pointer candidates: the real pointers first, then cluster members
            if extended_pointers is not None:
                n_real = min(pointers.numel(), extended_pointers.numel())
                self._pointer_src = torch.where(
                    torch.arange(extended_pointers.numel(), device=extended_pointers.device) < n_real, 1, 2)
            else:
                self._pointer_src = None
            # (vocab_size, ) , (k, ), (k, ), (k, )
            cur_knn_log_prob, knns, dists, vals_at_knns = self.get_knn_log_prob(
                timestep_query, 
                pointers=extended_pointers,
                perform_search=perform_search)
            # logger.info(f'Beam {idx}: knns: {vals_at_knns}\n val indices: {knns}')
            # logger.info(f'Neighbour: {self.tokenizer.decode((self.vals[knns[0]-10:knns[0]+1].squeeze()))}')
            all_knn_probs.append(cur_knn_log_prob)
            step_dists.append((-dists).reshape(-1).float())       # dists here are negative distances
            step_searched.append(perform_search)
            step_n_ptr.append(0 if extended_pointers is None else extended_pointers.numel())
            step_ids.append(knns.reshape(-1).to(self.device).long())
            step_src.append(self._last_knn_src.reshape(-1).to(self.device).long())
            step_vals.append(torch.as_tensor(vals_at_knns).reshape(-1).to(self.device).long())

            if not self.no_pointer:
                sort_order = dists.argsort(descending=True)
                cur_knns = knns[sort_order].unsqueeze(0)
                vals_at_knns = vals_at_knns[sort_order]
                if len(self.generate_cur_knns) < queries.shape[0]:
                    self.generate_cur_knns.append(cur_knns) # 
                else:
                    self.generate_cur_knns[idx] = cur_knns # update neighbors
            self.all_vals_at_knns.append(vals_at_knns)

        if self.track_knn_stats:
            pad = lambda xs, v: torch.nn.utils.rnn.pad_sequence(xs, batch_first=True, padding_value=v)
            padded = pad(step_dists, float("inf"))
            ids = pad(step_ids, -1)
            self._record_knn_stats(padded, torch.isfinite(padded) & (ids >= 0), searched=step_searched,
                                   n_pointers=step_n_ptr, new_generation=new_generation,
                                   parent=beam_order, cand_ids=ids, cand_src=pad(step_src, -1),
                                   cand_vals=pad(step_vals, -1))

        knn_bf = torch.stack(all_knn_probs).bfloat16()
        interpolated_scores = KNNWrapper.interpolate(knn_bf, lm_logits, self.lmbda) # (nonpad, vocab)
        self._record_token_probs(knn_bf, lm_logits, interpolated_scores)
        output[nonpad_mask] = interpolated_scores
        del pointers
        torch.cuda.empty_cache()
        return output

    def get_knn_log_prob(self, query, pointers, perform_search):
        pointer_dists = torch.tensor([[]]).to(self.device)
        if pointers is not None and pointers.numel() > 0 and not self.recompute_dists:
            pointer_vectors = self.reconstruct_ids(pointers)
            pointer_dists = self.dist_func(query, pointer_vectors)
        
        p_src = getattr(self, "_pointer_src", None)
        if pointers is not None and (p_src is None or p_src.numel() != pointers.numel()):
            p_src = torch.ones(pointers.numel(), dtype=torch.long, device=pointers.device)
        if perform_search:
            dists, knns = self.get_knns(query.unsqueeze(0)) # (1, k)
            dists, knns = dists.squeeze(0), knns.squeeze(0) # (k, )
            src = torch.zeros(knns.numel(), dtype=torch.long, device=knns.device)
            if pointers is not None and pointers.numel() > 0:
                knns = torch.cat([knns, pointers], axis=-1)
                dists = torch.cat([dists, pointer_dists], axis=-1)
                src = torch.cat([src, p_src.to(src.device)])
                if self.dedup_candidates:
                    knns, dists, src = self.dedup_keep_first(knns, dists, src)
        else:
            knns = pointers
            dists = pointer_dists
            src = p_src
        self._last_knn_src = src   # 0 = search, 1 = pointer, 2 = cluster member (for the stats)

        if self.recompute_dists:
            knns_vecs = torch.from_numpy(self.keys[knns]).to(self.device)
            dists = self.dist_func(query, knns_vecs) 
        
        neg_dists = -dists       
        knn_log_probs, vals_at_knns = self.knns_to_log_prob(knns, neg_dists)
        
        return knn_log_probs, knns, neg_dists, vals_at_knns

    def extend_pointers_using_clusters(self, pointers):
        if pointers.numel() == 0:
            return pointers
        # Don't take the same cluster twice
        # pointers = pointers.numpy()
        clusters, cluster_counts = torch.unique(self.cluster[pointers], return_counts=True)
        # Take smaller clusters first
        clusters = clusters[torch.argsort(-cluster_counts)]
        members = torch.from_numpy(np.nonzero(self.members[clusters.cpu().numpy()])[1]).to(self.device)
        # Prefer datastore entries that were directly pointed to by the previous time step's
        # datastore entries, over other members of their cluster
        extended_pointers = torch.cat([pointers, members])
        if self.dedup_candidates:      # drop repeats before the cap, so the slots hold distinct entries
            (extended_pointers,) = self.dedup_keep_first(extended_pointers)
        if len(extended_pointers) > self.max_knns:
            extended_pointers = extended_pointers[:self.max_knns]
        return extended_pointers

    def reconstruct_ids(self, ids):

        if self.keys is not None:
            vecs = self.keys_gpu[ids.to(self.device, dtype=torch.long)]
            return vecs.float()
        # Converting to numpy only because GPU indexes do not support reconstructing vectors:
        # https://github.com/facebookresearch/faiss/issues/2181
        ids = ids.cpu().numpy()
        # faiss's index.reconstruct supports a single ID at a time, so batching is performed
        # using numpy.vectorize:
        # https://github.com/facebookresearch/faiss/issues/1163
        reconstruct_func = np.vectorize(lambda x: self.reconstruct_index.reconstruct(int(x)), otypes=[object])
        vectors = reconstruct_func(ids)
        vectors = np.stack(vectors).reshape(ids.shape + (self.dimension, ))
        vectors_t = torch.from_numpy(vectors).to(self.device)
        return vectors_t

    def get_metrics(self):
        self._replay_lookup_stats()
        return {'lookups_saved': np.sum(self.no_lookup_counter_history)/
            (np.sum(self.no_lookup_counter_history) + len(self.no_lookup_counter_history)),
        }

    def break_into(self, model, *args, **kwargs):
        out = super().break_into(model, *args, **kwargs)
        if getattr(self, "capture_winners", False):
            self._wrap_generate(model)
        return out

    def break_out(self):
        self._unwrap_generate()
        super().break_out()
        self.print_stats()
    
    def print_stats(self):
        self._replay_lookup_stats()
        if len(self.no_lookup_counter_history) > 0:
            saved = np.sum(self.no_lookup_counter_history) / \
                (np.sum(self.no_lookup_counter_history) + len(self.no_lookup_counter_history))
            logger.info(f'Lookups saved: {saved*100}%')

    def cluster_dstore(self, num_clusters, sample_size, model, batch_size=500000):
        keys_vals_prefix = get_dstore_path(self.dstore_dir, model.config.model_type, self.dstore_size, self.dimension)
        keys = np.memmap(f'{keys_vals_prefix}_keys.npy', dtype=np.float16, mode='r', shape=(self.dstore_size, self.dimension))

        if sample_size > self.dstore_size:
            logger.info('Taking all data for training')
            to_cluster = keys[:]
        else:
            idx = np.arange(self.dstore_size)[:sample_size]
            # np.random.RandomState(1).choice(np.arange(self.dstore_size), size=sample_size, replace=False)
            to_cluster = keys[idx]

        to_cluster = to_cluster.astype(np.float32)
        logger.info(f'Starting to cluster {sample_size} examples into {num_clusters} clusters')
        kmeans = faiss.Kmeans(self.dimension, num_clusters, niter=20, verbose=True, gpu=True, seed=1)
        kmeans.train(to_cluster)
        logger.info(f'Done training, assigning {self.dstore_size} examples to the clusters')

        index = IndexFlatL2(self.dimension)
        index.add(kmeans.centroids)
        logger.info('Index created, added centroids')
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            logger.info('Moving index to GPU')
            co = faiss.GpuClonerOptions()
            co.useFloat16 = True
            index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, index, co)
            logger.info('Moved index to GPU')

        start = 0
        centroid_ids = []
        logger.info('Starting to add tokens')
        while start < self.dstore_size:
            end = min(self.dstore_size, start + batch_size)
            to_search = keys[start:end].copy()
            _, key_i = index.search(torch.from_numpy(to_search).float(), 1)
            centroid_ids.append(key_i.squeeze())
            start += batch_size
            if (start % 1000000) == 0:
                print('Assigned %d tokens so far' % start)

        centroid_ids = np.concatenate(centroid_ids)

        logger.info('Processing the mapping of cluster->members')
        parent_cluster = centroid_ids
        cluster_to_members = defaultdict(set)
        for key_i, cluster in tqdm(enumerate(parent_cluster), total=self.dstore_size):
            cluster_to_members[cluster.item()].add(key_i)

        row_ind = [k for k, v in cluster_to_members.items() for _ in range(len(v))]
        col_ind = [i for ids in cluster_to_members.values() for i in ids]
        members_sp = sp.csr_matrix(([1]*len(row_ind), (row_ind, col_ind)))

        members_filename = get_members_path(self.dstore_dir, 
            model.config.model_type, self.dstore_size, self.dimension,
            sample_size, num_clusters)
        with open(members_filename, 'wb') as f:
            pickle.dump(members_sp, f)

        logger.info(f'Done, found {len(cluster_to_members)} clusters, written to {members_filename}')

def get_boundaries_path(dstore_dir, model_type, dstore_size, dimension):
    return f'{dstore_dir}/endo_{model_type}_{dstore_size}_{dimension}_bounds.pkl'

def get_members_path(dstore_dir, model_type, dstore_size, dimension, sample_size, num_clusters):
    return f'{dstore_dir}/members_{model_type}_{dstore_size}_{dimension}_{sample_size}_{num_clusters}.pkl'