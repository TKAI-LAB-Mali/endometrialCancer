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

class RetomatonWrapper(KNNWrapper):
    def __init__(self, no_pointer=False, min_knns=1, max_knns=1024, members=None, dedup_candidates=True, **kwargs):
        super().__init__(**kwargs)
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
            # print("We got keys on GPU")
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
        if self.no_pointer or self.labels.shape[1] > 1 or state is None or state.shape[0] != batch:
            pointers, n_ptr = minus1(batch, M), torch.zeros(batch, dtype=torch.long, device=dev)
        else:
            order = utils.get_retoMaton_beam_idx()
            # print(order)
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

        output[:, -1] = KNNWrapper.interpolate(knn_log_probs.bfloat16(), lm_log_probs, self.lmbda)
        return output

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
        
        if self.labels.shape[1]>1:
            # New batch for generation. Emptying the pointers and neighbors
            self.generate_cur_knns = [] #torch.tensor([], dtype=torch.int64)
        else:
            order = utils.get_retoMaton_beam_idx() # fetching order of beams from beam seach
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
            
            # (vocab_size, ) , (k, ), (k, ), (k, )
            cur_knn_log_prob, knns, dists, vals_at_knns = self.get_knn_log_prob(
                timestep_query, 
                pointers=extended_pointers,
                perform_search=perform_search)
            # logger.info(f'Beam {idx}: knns: {vals_at_knns}\n val indices: {knns}')
            # logger.info(f'Neighbour: {self.tokenizer.decode((self.vals[knns[0]-10:knns[0]+1].squeeze()))}')
            all_knn_probs.append(cur_knn_log_prob)
                        
            if not self.no_pointer:
                sort_order = dists.argsort(descending=True)
                cur_knns = knns[sort_order].unsqueeze(0)
                vals_at_knns = vals_at_knns[sort_order]
                if len(self.generate_cur_knns) < queries.shape[0]:
                    self.generate_cur_knns.append(cur_knns) # 
                else:
                    self.generate_cur_knns[idx] = cur_knns # update neighbors
            self.all_vals_at_knns.append(vals_at_knns)

        interpolated_scores = KNNWrapper.interpolate(torch.stack(all_knn_probs).bfloat16(), lm_logits, self.lmbda) # (nonpad, vocab)
        output[nonpad_mask] = interpolated_scores
        del pointers
        torch.cuda.empty_cache()
        return output

    def get_knn_log_prob(self, query, pointers, perform_search):
        pointer_dists = torch.tensor([[]]).to(self.device)
        if pointers is not None and pointers.numel() > 0 and not self.recompute_dists:
            pointer_vectors = self.reconstruct_ids(pointers)
            pointer_dists = self.dist_func(query, pointer_vectors)
        
        if perform_search:
            dists, knns = self.get_knns(query.unsqueeze(0)) # (1, k)
            dists, knns = dists.squeeze(0), knns.squeeze(0) # (k, )
            if pointers is not None and pointers.numel() > 0:
                knns = torch.cat([knns, pointers], axis=-1)
                dists = torch.cat([dists, pointer_dists], axis=-1)
                if self.dedup_candidates:
                    knns, dists = self.dedup_keep_first(knns, dists)
        else:
            knns = pointers
            dists = pointer_dists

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

    def break_out(self):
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
    

def get_members_path(dstore_dir, model_type, dstore_size, dimension, sample_size, num_clusters):
    return f'{dstore_dir}/members_{model_type}_{dstore_size}_{dimension}_{sample_size}_{num_clusters}.pkl'