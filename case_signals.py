"""Four signals for each token the winning beam generated, for one case:
  p_lm     how sure the LM was of the token
  p_knn    how much the retrieval backed it (T = 1: ~1 if the nearest neighbour predicted it, else ~0)
  nearest  distance to the nearest neighbour (how close the evidence was)
  searched whether the step had to run a faiss search
  doubt    (1 - p_lm) * (1 - p_knn): near 1 when neither the LM nor the retrieval backed the token
  neighbor_lead p_knn - p_lm: positive where the retrieval gave the token more probability than the LM
           (near +1: the LM barely considered it, the nearest neighbour predicted it)
  combined C_sup(t): mean of doubt over the window W_t = {u : t-10 <= u <= t+9}, step 0
           excluded, truncated at the ends; values in [0, 1], no standardization

    python case_signals.py run.npz TCGA-BG-A0M3 1163 2059    # a stretch you already know
    python case_signals.py run.npz TCGA-BG-A0M3              # find the most doubtful stretches
    python case_signals.py jbhi_stats/with_ins_reto_0.15/run2026-12-08_19:00:37.npz TCGA-B5-A0K1 --tokenizer openai/gpt-oss-20b
    python case_signals.py jbhi_stats/with_ins_reto_0.15/run2026-12-08_19:00:37.npz TCGA-A5-A0GQ --tokenizer openai/gpt-oss-20b
    python case_signals.py jbhi_stats/with_ins_reto_0.15/run2026-12-08_19:59:55.npz TCGA-BG-A0M3 --tokenizer openai/gpt-oss-20b
    python case_signals.py jbhi_stats/with_ins_reto_0.15/run2026-12-08_19:59:55.npz TCGA-BG-A0M2 --tokenizer openai/gpt-oss-20b
    add --tokenizer meta-llama/Llama-3.2-1B to decode the text if the file has none saved
    add --out_path results/plots to choose where the PDF goes (default: current folder; created if missing)
    add --by neighbor_lead to rank the windows by where the kNN backed tokens more than the LM did
        (any column works: combined, doubt, neighbor_lead, p_knn, searched, ...)
    add --highlight combined to also shade, in light green, the windows ranked by that column
    add --wordcloud to save a word cloud of the words in the yellow spans and one for the green
        spans (needs: pip install wordcloud)
    use the case name `all` to run every case in the file; with --wordcloud this also saves two
        clouds pooled over all cases (all_cases_wordcloud_<ranking>.png)
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from retomaton_stats import RetomatonWrapper

# text size for every figure (signals PDF and word clouds); raise it for papers or slides
FONT_SIZE = 17
plt.rcParams.update({
    "font.size": FONT_SIZE,
    "axes.labelsize": FONT_SIZE,
    "axes.titlesize": FONT_SIZE + 1,
    "xtick.labelsize": FONT_SIZE - 2,
    "ytick.labelsize": FONT_SIZE - 2,
    "legend.fontsize": FONT_SIZE - 2,
    "figure.titlesize": FONT_SIZE + 2,
})


def load_winner(path):
    """The winning beam of every case in the file, one row per (case, step), with `name`."""
    stats, meta = RetomatonWrapper.from_saved_stats(path)
    meta = meta[0] if isinstance(meta, list) else meta
    names = meta.get("all_prompt_names") or meta.get("prompt_names") or []
    w = pd.DataFrame(stats.get_winner_knn_stats())
    w["name"] = [names[q] if q < len(names) else f"prompt {q}" for q in w["prompt"]]
    return w


def case_names(w):
    """Case names in the order they were generated."""
    return list(w.sort_values("prompt").drop_duplicates("prompt")["name"])


def load_case(path, case):
    return case_frame(load_winner(path), case, path)


def case_frame(w, case, path=""):
    c = w[w["name"] == case].sort_values("step")
    if c.empty:
        raise KeyError(f"{case!r} not in the file; cases: {sorted(set(w['name']))}")
    out = pd.DataFrame({"step": c["step"].to_numpy(),
                        "p_lm": np.exp(c["lm_logprob"].to_numpy()),
                        "p_knn": np.exp(c["knn_logprob"].to_numpy()),
                        "nearest": c["nearest_dist"].to_numpy(),
                        "searched": c["searched"].to_numpy() > 0.5,
                        "token": c["token"].to_numpy()})
    if out["p_lm"].isna().all():
        raise ValueError(f"{path} has no LM/kNN token probabilities (saved by an older version)")
    # a token missing from the 32 recorded per step had a tiny probability under both
    out["doubt"] = (1 - out["p_lm"].fillna(0)) * (1 - out["p_knn"].fillna(0))
    out["neighbor_lead"] = out["p_knn"].fillna(0) - out["p_lm"].fillna(0)
    if "token_text" in c:
        out["text"] = c["token_text"].to_numpy()
    return combine(out)


def combine(c, w=20):
    """combined = C_sup(t) = (1/|W_t|) * sum over u in W_t of D(u), D(u) = doubt =
    (1 - p_lm(u)) * (1 - p_knn(u)), W_t = {u >= 1 : t - w/2 <= u <= t + w/2 - 1}.
    Step 0 is excluded; windows at the ends hold only the tokens that exist."""
    d = c["doubt"].astype(float).where(c["step"] > 0)
    c["combined"] = d.rolling(w, center=True, min_periods=1).mean()   # pandas centres on t-10 .. t+9
    return c


def find_windows(c, window=20, top=7, by="combined"):
    """The `top` non-overlapping stretches of `window` steps where `by` (combined, or doubt)
    is highest on average."""
    c = c[c["step"] > 0].reset_index(drop=True)          # step 0 is in no window
    # combined is already C_sup(t), a window mean; any other column is averaged over W_t here
    col = c[by].astype(float)
    score = (col if by == "combined" else col.rolling(window, center=True, min_periods=1).mean()).to_numpy()
    rows, taken = [], np.zeros(len(c), bool)
    for i in np.argsort(-np.nan_to_num(score, nan=-1)):
        a, b = max(i - window // 2, 0), min(i + window // 2 - 1, len(c) - 1)   # W_t = t-10 .. t+9
        if len(rows) == top or np.isnan(score[i]):
            break
        if taken[a:b + 1].any():
            continue
        taken[a:b + 1] = True
        seg = c.iloc[a:b + 1]
        rows.append({"start": int(seg["step"].iloc[0]), "end": int(seg["step"].iloc[-1]),
                     "C_sup": seg["doubt"].mean(),                      # = C_sup(t) of this window
                     "neighbor_lead": seg["neighbor_lead"].mean(), "p_lm": seg["p_lm"].mean(), "p_knn": seg["p_knn"].mean(),
                     "nearest": seg["nearest"].mean(), "searched": seg["searched"].mean()})
    return pd.DataFrame(rows)


def span_text(c, start, end, tokenizer=None):
    """The text the winning beam generated from step `start` to `end` (inclusive)."""
    seg = c[c["step"].between(start, end)]
    if tokenizer is not None:
        return tokenizer.decode([int(t) for t in seg["token"] if t >= 0])
    if "text" in seg:
        return "".join(seg["text"])
    raise ValueError("no text saved in the file: pass a tokenizer")


def print_spans(c, spans, tokenizer=None):
    for start, end in spans:
        seg = c[c["step"].between(start, end)]
        print("=" * 100)
        seg = seg[seg["step"] > 0]
        print(f"steps {start}-{end}: C_sup {seg['doubt'].mean():.2f}, "
              f"kNN lead {seg['neighbor_lead'].mean():.2f}, "
              f"LM p {seg['p_lm'].mean():.2f}, "
              f"kNN p {seg['p_knn'].mean():.2f}, searched {seg['searched'].mean():.0%}")
        print(span_text(c, start, end, tokenizer))


def compare(c, start, end):
    inside = c["step"].between(start, end)
    c = c[c["step"] > 0]
    inside = c["step"].between(start, end)
    cols = ["p_lm", "p_knn", "nearest", "searched", "doubt", "neighbor_lead"]
    t = pd.DataFrame({f"steps {start}-{end}": c.loc[inside, cols].astype(float).mean(),
                      "rest of the case": c.loc[~inside, cols].astype(float).mean()})
    t = t.rename(index={"searched": "searched (share)", "doubt": "C_sup (mean D)"})
    t.loc["steps"] = [inside.sum(), (~inside).sum()]
    return t


def plot(c, case, spans=(), path=None, smooth=20, green_spans=(), labels=None):
    """spans: (start, end) list shaded yellow; green_spans: a second list shaded light green.
    labels: (yellow label, green label) for the legend."""
    c = c[c["step"] <= 2000]   
    s = lambda col: c[col].astype(float).rolling(smooth, center=True, min_periods=1).mean()
    fig, ax = plt.subplots(6, 1, figsize=(13, 14), sharex=True)
    # panels: 0 LM p, 1 kNN p, 2 kNN p - LM p, 3 nearest distance, 4 searched, 5 combined
    for a, col, label in ((ax[0], "p_lm", "P_LM"), (ax[1], "p_knn", "P_ERM"),
                          (ax[3], "nearest", "nearest distance")):
        a.plot(c["step"], c[col], color="#9ab7e0", lw=0.5)
        a.plot(c["step"], s(col), color="#1c4e9c", lw=1.5)
        a.set_ylabel(label)
    lead = c["neighbor_lead"].astype(float)
    ax[2].fill_between(c["step"], 0, lead, where=lead > 0, color="#e8a07a", alpha=0.35, lw=0)
    ax[2].fill_between(c["step"], 0, lead, where=lead < 0, color="#9ab7e0", alpha=0.35, lw=0)
    ax[2].plot(c["step"], s("neighbor_lead"), color="black", lw=1.5)
    ax[2].axhline(0, color="#888", lw=0.6)
    ax[2].set_ylim(-1.05, 1.05)
    ax[2].set_ylabel("C_lead\nP_ERM- PLM\n(up = neighbors lead)")
    ax[4].vlines(c.loc[c["searched"], "step"], 0, 1, color="#1c4e9c", lw=0.6)
    ax[4].set_yticks([])
    ax[4].set_ylabel("searched")
    ax[5].plot(c["step"], c["doubt"], color="#9ab7e0", lw=0.5, label="D(u)")
    ax[5].plot(c["step"], c["combined"], color="black", lw=1.6, label="C_sup(t)")
    ax[5].set_ylim(-0.02, 1.02)
    ax[5].set_ylabel("C_sup\n(1-P_LM)(1-P_ERM),\nwindow mean")
    ax[5].legend(loc="upper right", frameon=False, ncol=2)
    ax[5].set_xlabel("generation step")
    for a in ax:
        a.grid(alpha=0.25, lw=0.5)
        for start, end in spans:
            a.axvspan(start, end, color="#f2c94c", alpha=0.3, lw=0)
        for start, end in green_spans:
            a.axvspan(start, end, color="#7fd17f", alpha=0.3, lw=0)
    from matplotlib.patches import Patch
    yl, gl = labels or ("windows", "highlighted windows")
    fig.tight_layout(rect=(0, 0, 1, 0.955 if green_spans else 0.975))
    # title just above the first panel (and above the shading legend, when there is one);
    # the empty margin above it is cropped when saving
    top = ax[0].get_position().y1 + (0.028 if green_spans else 0.006)
    fig.suptitle(f"{case}: per-token signals of the winning beam (bold = {smooth}-step average)",
                 y=top, va="bottom")
    if green_spans:
        # sits right on top of the first panel, under the title
        ax[0].legend(handles=[Patch(color="#f2c94c", alpha=0.5, label=yl), Patch(color="#7fd17f", alpha=0.5, label=gl)],
                     loc="lower center", bbox_to_anchor=(0.5, 1.0), borderaxespad=0.2, frameon=False, ncol=2)
    if path:
        fig.savefig(path, bbox_inches="tight")
    return fig
def lead_tokens(c, tokenizer=None, lm_max=0.3, knn_min=0.7, context=15):
    """Single tokens the LM gave < lm_max but the kNN gave > knn_min, each with the
    `context` generated tokens before it (the token itself in [[ ]])."""
    hits = c[(c["p_lm"].fillna(0) < lm_max) & (c["p_knn"].fillna(0) > knn_min) & (c["step"] > 0)]
    rows = []
    for _, r in hits.iterrows():
        s = int(r["step"])
        before = span_text(c, s - context, s - 1, tokenizer)
        tok = span_text(c, s, s, tokenizer)
        rows.append({"step": s, "p_lm": round(r["p_lm"], 3), "p_knn": round(r["p_knn"], 3),
                     "text": f"...{before}[[{tok}]]"})
    return pd.DataFrame(rows, columns=["step", "p_lm", "p_knn", "text"])


# words too common in the chain of thought to tell spans apart; add your own with extra_stop
COT_STOP = {"so", "we", "but", "maybe", "actually", "would", "could", "need", "say", "says", "let",
            "also", "one", "might", "still", "thus", "however", "us", "will", "can", "may", "stage"}


# words always counted, even if a stop list has them (e.g. "no" in "no or focal LVSI")
KEEP = {"no"}


def span_words(c, spans, tokenizer=None, extra_stop=()):
    """Word counts over the text of `spans`. Words with 2+ capitals (LVSI, IIB, IBm, Im_NSMP)
    keep their case, other words are counted lower-case; common English and
    chain-of-thought words are dropped."""
    import re
    from collections import Counter
    from wordcloud import STOPWORDS
    stop = {w.lower() for w in STOPWORDS} | COT_STOP | {w.lower() for w in extra_stop}
    stop -= KEEP
    text = " ".join(span_text(c, a, b, tokenizer) for a, b in spans)
    text = re.sub(r"<[^>]+>", " ", text)                        # html such as <sub>
    text = text.replace("\u2019", "'")
    words = re.findall(r"[A-Za-z][A-Za-z0-9_'\-\u2011]*[A-Za-z0-9]|[A-Za-z]{2,}", text)
    counts = Counter()
    for w in words:
        w = w.replace("\u2011", "-")
        # LVSI, IIB, IBm, Im_NSMP, POLEmut keep their case; Stage / stage are merged
        key = w if sum(ch.isupper() for ch in w) >= 2 else w.lower()
        if key.lower() not in stop and len(key) > 1:
            counts[key] += 1
    return counts


def save_word_cloud(counts, path, title):
    from wordcloud import WordCloud
    if not counts:
        print(f"no words for {title}")
        return None
    wc = WordCloud(width=1400, height=700, background_color="white", collocations=False,
                   colormap="viridis", prefer_horizontal=0.95).generate_from_frequencies(counts)
    fig, ax = plt.subplots(figsize=(11, 5.8))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", format='pdf')
    plt.close(fig)
    return path


def ranges(c, sizes=(20, 30, 50)):
    c = c[c["step"] > 0]                        # skip the prompt step
    rows = []
    for w in sizes:
        r = lambda col: c[col].astype(float).rolling(w, center=True, min_periods=w).mean()
        d, s = r("nearest"), r("searched")
        rows.append({"window": w,
                     "nearest min": d.min(), "nearest median": d.median(), "nearest max": d.max(),
                     "search min": s.min(), "search median": s.median(), "search max": s.max()})
    return pd.DataFrame(rows).round(3)


def pop_option(args, name, default=None):
    """Removes `name value` from args and returns value (or default if absent)."""
    if name not in args:
        return default
    i = args.index(name)
    if i + 1 >= len(args):
        sys.exit(f"{name} needs a value")
    value = args[i + 1]
    del args[i:i + 2]
    return value


def run_case(c, case, by, highlight, tokenizer, out_path, start=None, end=None,
             wordcloud=False, print_text=True):
    """Windows, printed tables (and texts), the signals PDF and, with wordcloud, the clouds.
    Returns {ranking name: word counts} for pooling over cases."""
    import os
    green, labels = [], None
    if highlight is not None:
        if highlight not in c:
            sys.exit(f"--highlight {highlight}: no such column")
        g = find_windows(c, by=highlight)
        print(f"windows ranked by {highlight} (light green):")
        print(g.round(3).to_string(index=False))
        green = list(zip(g["start"], g["end"]))
    if start is not None:
        print(compare(c, start, end).round(3).to_string())
        spans = [(start, end)]
        labels = (f"steps {start}-{end}", f"ranked by {highlight}")
    else:
        if by not in c:
            numeric = [k for k in c.columns if pd.api.types.is_numeric_dtype(c[k]) and k not in ("step", "token")]
            sys.exit(f"--by {by}: no such column; use one of {numeric}")
        w = find_windows(c, by=by)
        print(f"windows ranked by {by}" + (" (yellow):" if highlight else ":"))
        print(w.round(3).to_string(index=False))
        spans = list(zip(w["start"], w["end"]))
        # labels = (f"ranked by {by}", f"ranked by {highlight}")
        labels = (f"ranked by C_lead", f"ranked by C_sup")

    if print_text:
        print_spans(c, spans, tokenizer)
        if green:
            print("\n" + "#" * 100 + f"\ntext of the windows ranked by {highlight}:")
            print_spans(c, green, tokenizer)
    counts = {}
    if wordcloud:
        yellow_name = by if start is None else f"steps {start}-{end}"
        for spans_, name in ((spans, yellow_name), (green, highlight)):
            if not spans_:
                continue
            counts[name] = span_words(c, spans_, tokenizer)
            tag = name.replace(" ", "_")
            p = save_word_cloud(counts[name], os.path.join(out_path, f"{case}_wordcloud_{tag}.pdf"),
                                f"{case}: words in the {len(spans_)} spans ranked by {name}")
            print(f"most frequent words, spans ranked by {name}:",
                  ", ".join(f"{w_} ({n})" for w_, n in counts[name].most_common(20)))
            if p:
                print(f"saved {p}")
    pdf = os.path.join(out_path, f"{case}_signals.pdf")
    plot(c, case, spans, path=pdf, green_spans=green, labels=labels)
    print(f"saved {pdf}")
    return counts


if __name__ == "__main__":
    import os
    from collections import Counter
    args = sys.argv[1:]
    tokenizer_name = pop_option(args, "--tokenizer")
    out_path = pop_option(args, "--out_path", default=".")
    by = pop_option(args, "--by", default="LM+ERM")
    highlight = pop_option(args, "--highlight")
    wordcloud = "--wordcloud" in args
    if wordcloud:
        args.remove("--wordcloud")
    tokenizer = None
    if tokenizer_name:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    os.makedirs(out_path, exist_ok=True)
    path, case = args[0], args[1]
    start, end = (int(args[2]), int(args[3])) if len(args) > 3 else (None, None)
    winner = load_winner(path)

    if case != "all":
        run_case(case_frame(winner, case, path), case, by, highlight, tokenizer, out_path,
                 start, end, wordcloud)
    else:
        if start is not None:
            sys.exit("a start and end step only make sense for one case, not 'all'")
        cases = case_names(winner)
        pooled = {}
        for name in cases:
            print("\n" + "=" * 100 + f"\n{name}")
            counts = run_case(case_frame(winner, name, path), name, by, highlight, tokenizer, out_path,
                              wordcloud=wordcloud, print_text=False)
            for ranking, cnt in counts.items():
                pooled.setdefault(ranking, Counter()).update(cnt)
        for ranking, cnt in pooled.items():
            tag = ranking.replace(" ", "_")
            p = save_word_cloud(cnt, os.path.join(out_path, f"all_cases_wordcloud_{tag}.pdf"),
                                f"all {len(cases)} cases: words in the spans ranked by {ranking}")
            print("\n" + "#" * 100 + f"\nall {len(cases)} cases, most frequent words, spans ranked by {ranking}:")
            print(", ".join(f"{w_} ({n})" for w_, n in cnt.most_common(30)))
            if p:
                print(f"saved {p}")