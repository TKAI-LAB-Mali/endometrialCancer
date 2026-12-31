#!/usr/bin/env python3
"""
Build the figure (response colored by source, trace plot, zoomed callouts)
from the JSON exported by RetomatonWrapper.export_trace.

Usage:
    python trace_figure.py trace.json -o figure.pdf
    python trace_figure.py trace.json --start 0 --end 30 --max-examples 5 --panels B C -o figure.pdf

Expected JSON keys: response_tokens, steps[{n_neighbors, hits[{example, offset}]}],
examples[{id, length, tokens|null}].
"""
import argparse
import json
import logging
import math
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # quiet "font family not found" for unused fallbacks
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, Rectangle

# All text in Times New Roman. If it is not installed, metric-compatible fonts are used; DejaVu covers glyphs
# such as the newline arrow that Times lacks.
plt.rcParams["font.family"] = ["Times New Roman", "Times", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"]
plt.rcParams["pdf.fonttype"] = 42          # embed TrueType so the text stays editable/selectable in the PDF
plt.rcParams["svg.fonttype"] = "none"

INK = "#1d2126"
MUTED = "#6b7280"
CHARCOAL = "#36454F"                       # dark grey for the supporting text in panel C
GREY = "#B8B8B8"
OTHER = "#8A8F98"
# Okabe-Ito colorblind-safe palette
PALETTE = ["#0072B2", "#009E73", "#CC79A7", "#D55E00", "#E69F00", "#56B4E9", "#F0E442", "#000000"]


def show(s):
    """Make whitespace/newlines visible."""
    s = s.replace("\n", "\u21b5")
    return "\u00b7" if s.strip() == "" and s else s


def show_join(s):
    return s.replace("\n", "\u21b5")


def load(path, start, end):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    for k in ("response_tokens", "steps", "examples"):
        if k not in d:
            raise SystemExit(f"JSON is missing '{k}'. Re-export with export_trace.")
    end = len(d["response_tokens"]) if end is None else min(end, len(d["response_tokens"]))
    toks = d["response_tokens"][start:end]
    steps = d["steps"][start:end]
    steps += [{"n_neighbors": 0, "hits": []}] * (len(toks) - len(steps))
    ex = {e["id"]: e for e in d["examples"]}
    return d, toks, steps, ex


def pick_examples(steps, k):
    c = Counter(h["example"] for s in steps for h in s.get("hits", []))
    return [e for e, _ in sorted(c.items(), key=lambda x: (-x[1], x[0]))[:k]]


def find_runs(steps):
    """Pointer-following chains: (t, offset) -> (t+1, offset+1) within the same example."""
    pts = defaultdict(set)  # ex -> {(t, offset)}
    for t, s in enumerate(steps):
        for h in s.get("hits", []):
            pts[h["example"]].add((t, h["offset"]))
    links, runs = defaultdict(list), []
    for ex, P in pts.items():
        for (t, o) in P:
            if (t + 1, o + 1) in P:
                links[ex].append(((t, o), (t + 1, o + 1)))
        for (t, o) in P:
            if (t - 1, o - 1) in P:
                continue
            n, tt, oo = 1, t, o
            while (tt + 1, oo + 1) in P:
                tt, oo, n = tt + 1, oo + 1, n + 1
            runs.append((n, ex, t, o))
    return pts, links, runs


def layout_tokens(toks, measure, x0, max_x, pad):
    """measure(text) -> rendered width in x data units; boxes are sized to their text."""
    pos, x, line = [], x0, 0
    for tk in toks:
        w = measure(show(tk)) + pad
        if x + w > max_x:
            x, line = x0, line + 1
        pos.append((x, line, w))
        x += w + 0.35
    return pos, line + 1


def text_width(ax, s, **kw):
    """Rendered width of a string in the axes' data units (so fitting does not depend on --size)."""
    fig = ax.figure
    t = ax.text(0, 0, s, **kw)
    bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
    t.remove()
    inv = ax.transData.inverted()
    return inv.transform((bb.x1, 0))[0] - inv.transform((bb.x0, 0))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json")
    ap.add_argument("-o", "--out", default="trace_figure.pdf")
    ap.add_argument("--start", type=int, default=0, help="first response token to show")
    ap.add_argument("--end", type=int, default=None, help="last response token (exclusive)")
    ap.add_argument("--max-examples", type=int, default=5, help="examples shown in color; the rest are grouped")
    ap.add_argument("--callouts", type=int, default=2)
    ap.add_argument("--panels", nargs="+", default=["A", "B", "C"], type=str.upper, choices=["A", "B", "C"],
                    help="which panels to draw, e.g. --panels B C (the figure labels are renumbered A, B, ... in order)")
    ap.add_argument("--font-size", type=float, default=16, help="size (pt) of ALL text in the figure")
    ap.add_argument("--size", type=float, nargs=2, default=[16, 10], metavar=("W", "H"),
                    help="figure width and height (in); the height grows if the text needs more room")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--title-a", default="Response, colored by the datastore example each token was retrieved from")
    ap.add_argument("--title-b", default="Where each token's neighbors sit in the datastore (position inside the exemplar case drawn as height)")
    ap.add_argument("--title-c", default="Zoom: the retrieved text behind selected tokens")
    a = ap.parse_args()

    d, toks, steps, ex = load(a.json, a.start, a.end)
    n = len(toks)
    if n == 0:
        raise SystemExit("No tokens in the selected range.")
    top = pick_examples(steps, a.max_examples)
    color = {e: PALETTE[i % len(PALETTE)] for i, e in enumerate(top)}

    def primary(s):
        hs = [h["example"] for h in s.get("hits", [])]
        for e in hs:
            if e in color:
                return e
        return "other" if hs else None

    prim = [primary(s) for s in steps]
    col = lambda p: color.get(p, OTHER if p == "other" else GREY)
    pts, links, runs = find_runs(steps)

    # ================= layout (everything in real units: points / inches) =================
    FS = a.font_size                                  # every piece of text uses this size
    W_IN = a.size[0]
    LEFT, RIGHT, TOP, BOTTOM = 0.09, 0.97, 0.93, 0.05
    AXES_W = (RIGHT - LEFT) * W_IN * 72               # width of every panel's axes, in points
    UNIT = AXES_W / 100                               # points per x data unit (A and C use a 0..100 x range)

    want = [p for p in "ABC" if p in a.panels]
    LABEL = {p_: "ABC"[i_] for i_, p_ in enumerate(want)}      # panel letters restart from A for whatever is drawn
    grey_legend = "B" in want and "A" not in want              # panel A normally carries the legend; replace it

    # measuring helper: width in points of a string at a given style
    _tmp = plt.figure(figsize=a.size, dpi=100)
    _r = _tmp.canvas.get_renderer()
    def pt_w(txt, size=FS, weight="normal", style="normal"):
        fp = FontProperties(family=plt.rcParams["font.family"], size=size, weight=weight, style=style)
        return _r.get_text_width_height_descent(txt, fp, False)[0] * 72 / _tmp.dpi

    # shared left anchor: B's row labels start here (data units); letters/titles sit left of it, for A, B and C alike
    row_names = [f"Case {e}" for e in sorted(top)]
    lbl_w = max((pt_w(s_, FS, "bold") for s_ in row_names), default=0) if "B" in want else 0
    GAP_LBL = 8.0                                                 # points between a row label and the plot
    X_LEFT = -(lbl_w + GAP_LBL) / UNIT                            # left edge of the label column (data units)
    LET_X = X_LEFT - (FS * 0.8 + 10) / UNIT                       # panel letter
    TIT_X = LET_X + (FS * 0.8 + 8) / UNIT                         # panel title

    # ---- panel A (points) ----
    leg = [(e, f"Case {e}") for e in sorted(top)]
    if any(p == "other" for p in prim):
        leg.append(("other", "no match KNNs"))
    leg.append((None, "none survived"))
    A_HEAD, A_BOX, A_IDX, A_PITCH_GAP, LEG_PITCH = FS * 2.0, FS * 1.5, FS * 1.25, 6, FS * 1.5
    LEG_X = 100 - max(pt_w(nm, FS) for _, nm in leg) / UNIT - (FS * 1.2 + 6) / UNIT     # legend column start (data units)
    LEG_X = min(LEG_X, 87)
    pos, lines = layout_tokens(toks, lambda s_: pt_w(s_, FS) / UNIT, X_LEFT, LEG_X - 2, FS * 1.0 / UNIT)
    A_PITCH = A_BOX + A_IDX + A_PITCH_GAP
    A_pt = max(A_HEAD + lines * A_PITCH, FS * 1.7 + len(leg) * LEG_PITCH)
    A_in = A_pt / 72.0

    # ---- panel C (points) ----
    run_lines = 1                                   # lines the highlighted run may wrap over (1 or more)
    RL = max(run_lines, 1)
    run_tokens = 20                                 # upper bound on tokens shown per run
    C_HEAD, C_TITLE, C_BEFORE, C_RUN, C_GEN, C_PAD = FS * 2.0, FS * 1.15, FS * 1.5, FS * 1.75, FS * 1.6, FS * 0.85
    C_BOX = C_TITLE + C_BEFORE + C_RUN * RL + C_GEN + C_PAD   # box height (pt)
    C_H = C_HEAD + C_BOX                                      # panel height (pt)
    C_in = C_H / 72.0

    # ---- panel B: x tick labels (thinned if they would collide) ----
    step = max(1, math.ceil(n * FS * 1.5 / AXES_W))
    tick_idx = list(range(0, n, step))
    tick_txt = [show(toks[i].strip()) if toks[i].strip() else "\u00b7" for i in tick_idx]
    tick_w = max(pt_w(s_, FS, "bold") for s_ in tick_txt)
    tick_pt = 0.71 * (tick_w + FS)                  # vertical room a 45-degree label needs
    GAP_AB, GAP_AC = 0.4, 0.4                       # inches between panels (B's heading sits in this gap)
    GAP_BC = tick_pt / 72.0 + 0.15                  # B's rotated labels hang into this gap
    TRAIL_B = tick_pt / 72.0 + 0.2                  # room under B when it is the last panel

    avail_full = a.size[1] * (TOP - BOTTOM)
    B_in = max(avail_full - A_in - C_in - GAP_AB - GAP_BC, 2.6)    # B takes what is left of the full-size figure

    heights = {"A": A_in, "B": B_in, "C": C_in}
    ratios, idx, prev = [], {}, None
    for p_ in want:
        if prev is not None:
            ratios.append(GAP_AB if (prev, p_) == ("A", "B") else GAP_BC if prev == "B" else GAP_AC)
        ratios.append(heights[p_])
        idx[p_] = len(ratios) - 1
        prev = p_
    if prev == "B":
        ratios.append(TRAIL_B)
    fig_h = sum(ratios) / (TOP - BOTTOM)
    if fig_h > a.size[1] + 0.05:
        print(f"note: figure height grown from {a.size[1]} to {fig_h:.1f} in to fit {FS:g} pt text")
    plt.close(_tmp)
    fig = plt.figure(figsize=(W_IN, fig_h), dpi=a.dpi, facecolor="white")
    gs = fig.add_gridspec(len(ratios), 1, height_ratios=ratios, hspace=0,
                          left=LEFT, right=RIGHT, top=TOP, bottom=BOTTOM)

    # ================= panel A =================
    if "A" in want:
        ax = fig.add_subplot(gs[idx["A"]])
        ax.set_xlim(0, 100); ax.set_ylim(0, A_pt); ax.axis("off")       # 1 y unit = 1 pt
        ax.text(LET_X, A_pt - 4, LABEL["A"], fontsize=FS, fontweight="bold", va="top", color=INK, clip_on=False)
        ax.text(TIT_X, A_pt - 4, a.title_a, fontsize=FS, va="top", color=INK, clip_on=False)
        for t, (tk, (x, line, w)) in enumerate(zip(toks, pos)):
            ytop = A_pt - A_HEAD - line * A_PITCH
            c = col(prim[t])
            ax.add_patch(Rectangle((x, ytop - A_BOX), w, A_BOX, fc=c, alpha=0.30 if prim[t] else 0.35, ec=c, lw=1.6, clip_on=False))
            ax.text(x + w / 2, ytop - A_BOX / 2, show(tk), ha="center", va="center", fontsize=FS, color=INK)
            ax.text(x + w / 2, ytop - A_BOX - A_IDX * 0.5, str(a.start + t), ha="center", va="center", fontsize=FS, color=MUTED)
        y0 = A_pt - FS * 1.2
        ax.text(LEG_X, y0, "Source", fontsize=FS, fontweight="bold", va="center", color=INK)
        for i, (e, nm) in enumerate(leg):
            yy = y0 - LEG_PITCH * (i + 1)
            ax.add_patch(Rectangle((LEG_X, yy - FS * 0.4), FS * 1.0 / UNIT, FS * 0.8, fc=col(e), alpha=0.5, ec=col(e), lw=1.4))
            ax.text(LEG_X + (FS * 1.0 + 6) / UNIT, yy, nm, fontsize=FS, va="center", color=INK)

    # ================= panel B =================
    if "B" in want:
        ax = fig.add_subplot(gs[idx["B"]])
        B_pt = B_in * 72
        yh = 1 + 6 / B_pt                                          # heading baseline just above the axes
        ax.text(LET_X / 100, yh, LABEL["B"], transform=ax.transAxes, fontsize=FS, fontweight="bold", va="bottom", color=INK)
        ax.text(TIT_X / 100, yh, a.title_b, transform=ax.transAxes, fontsize=FS, va="bottom", color=INK)
        if grey_legend:        # panel A (which normally has the legend) is not drawn: explain the grey bands here
            txt = "grey: no neighbor survived (LM alone)"
            end_pt = TIT_X * UNIT + pt_w(a.title_b, FS) + 20
            if end_pt + FS * 1.2 + 6 + pt_w(txt, FS) > AXES_W:
                txt = "grey: no neighbor survived"
                if end_pt + FS * 1.2 + 6 + pt_w(txt, FS) > AXES_W:
                    print("warning: the title and the grey legend do not fit on one line; use a wider --size or a shorter --title-b")
            gx = end_pt / AXES_W
            ax.add_patch(Rectangle((gx, yh + 1 / B_pt), FS * 1.0 / AXES_W, FS * 0.72 / B_pt, transform=ax.transAxes,
                                   fc=GREY, alpha=0.4, ec="none", clip_on=False))
            ax.text(gx + (FS * 1.0 + 6) / AXES_W, yh, txt, transform=ax.transAxes, fontsize=FS, va="bottom", ha="left",
                    color=INK, clip_on=False)
        rows = sorted(top)                                          # case ids in ascending order, top to bottom
        rowy = {e: len(rows) - 1 - i for i, e in enumerate(rows)}
        ax.set_xlim(-0.8, n - 0.2); ax.set_ylim(-0.6, max(len(rows), 1) - 0.4)
        for e in rows:
            r = rowy[e]
            ax.add_patch(Rectangle((-0.8, r - 0.42), n + 0.6, 0.84, fc=color[e], alpha=0.07, ec="none"))
            ax.text(-GAP_LBL / AXES_W, r, f"Case {e}", transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=FS, color=color[e], fontweight="bold")

        def yof(e, o):
            offs = [oo for (_, oo) in pts[e]]
            mid, span = (min(offs) + max(offs)) / 2, max(max(offs) - min(offs), 8)
            return rowy[e] + 0.8 * (o - mid) / span

        ms = max(30, min(95, 1800 / n))
        for e in rows:
            for (p, q) in links[e]:
                ax.plot([p[0], q[0]], [yof(e, p[1]), yof(e, q[1])], color=color[e], lw=3.2, alpha=0.85, solid_capstyle="round")
            if pts[e]:
                xs, ys = zip(*[(t, yof(e, o)) for (t, o) in pts[e]])
                ax.scatter(xs, ys, s=ms, color=color[e], edgecolor="white", linewidth=1.2, zorder=3)
        # shade runs of tokens with no surviving neighbor
        t = 0
        while t < n:
            if prim[t] is None:
                u = t
                while u + 1 < n and prim[u + 1] is None:
                    u += 1
                ax.axvspan(t - 0.5, u + 0.5, color=GREY, alpha=0.22, lw=0)
                if u - t >= 1:
                    ax.text((t + u) / 2, max(len(rows), 1) - 0.45, "LM alone", ha="center", va="top", fontsize=FS, color="#555")
                t = u + 1
            else:
                t += 1
        ax.set_xticks(tick_idx)
        ax.set_xticklabels(tick_txt, rotation=45, ha="right", fontsize=FS, fontweight="bold")
        ax.set_yticks([])
        for s_ in ("top", "right", "left"):
            ax.spines[s_].set_visible(False)
        ax.tick_params(axis="x", length=0)
        # axis label for the token axis, in the corner under the "Case" labels
        ax.text(-GAP_LBL / AXES_W, -6 / B_pt, "Generated\ntokens \u2192", transform=ax.transAxes, ha="right", va="top",
                fontsize=FS, color=MUTED, fontstyle="italic", linespacing=1.1)

    # ================= panel C =================
    if "C" in want:
        # the N longest unbroken pointer-following runs (needs the example text to be exported)
        chosen = []
        for (L, e, t, o) in sorted(runs, key=lambda r: (-r[0], r[2], r[1])):
            if len(chosen) >= a.callouts:
                break
            if e in ex and ex[e].get("tokens"):
                chosen.append((e, (L, t, o)))
        # selected by length above; DISPLAYED in order of first appearance in the response
        chosen.sort(key=lambda c: (c[1][1], -c[1][0]))

        ax = fig.add_subplot(gs[idx["C"]])
        ax.set_xlim(0, 100); ax.set_ylim(0, C_H); ax.axis("off")     # 1 y unit = 1 pt
        ax.text(LET_X, C_H - 4, LABEL["C"], fontsize=FS, fontweight="bold", va="top", color=INK, clip_on=False)
        ax.text(TIT_X, C_H - 4, a.title_c, fontsize=FS, va="top", color=INK, clip_on=False)
        k = max(len(chosen), 1)
        EDGE, GUT = 0.12, 3                       # inset for the border line width; gutter between boxes (data units)
        x_left = X_LEFT + EDGE                    # boxes start where B's row labels start...
        w = (100 - EDGE - x_left - GUT * (k - 1)) / k      # ...and end where B's plot ends
        xpt = UNIT                                # points per x data unit (for round corners)

        box_top = C_H - C_HEAD
        y_title = box_top - C_TITLE
        y_before = y_title - C_BEFORE

        HIL = dict(fontsize=FS, fontweight="bold")
        pad_in, gap = 2.6, 1.4
        avail = w - pad_in
        wid = lambda txt, **kw: text_width(ax, txt, **kw)

        # pass 1: fit the text of every callout
        items = []
        for i, (e, (L, t, o)) in enumerate(chosen):
            tok_list = ex[e]["tokens"]
            n_max = min(L, len(tok_list) - o, run_tokens or 60)

            # highlighted run, wrapped over up to RL lines; the last line ends with " …" if truncated
            lines_txt, ix = [], 0
            for li in range(RL):
                last = li == RL - 1
                rem = n_max - ix
                if rem <= 0:
                    break
                take = 1
                for kk in range(rem, 0, -1):
                    txt = show_join("".join(tok_list[o + ix:o + ix + kk]))
                    if last and ix + kk < L:
                        txt += " …"
                    if wid(txt, **HIL) + 0.8 <= avail:
                        take = kk
                        break
                txt = show_join("".join(tok_list[o + ix:o + ix + take]))
                ix += take
                if last and ix < L:
                    txt += " …"
                lines_txt.append(txt)
            shown, more = ix, L - ix

            # context before the run
            before_full = show_join("".join(tok_list[max(0, o - 40):o]))
            before = ""
            for kk in range(len(before_full), -1, -1):
                cand = ("…" if kk < len(before_full) or o > 40 else "") + before_full[len(before_full) - kk:]
                if wid(cand, fontsize=FS) <= avail:
                    before = cand
                    break

            # context after the run, only when the whole run is shown
            after = ""
            last_w = wid(lines_txt[-1], **HIL) + 0.8
            if not more:
                after_full = show_join("".join(tok_list[o + shown:o + shown + 30]))
                for kk in range(len(after_full), 0, -1):
                    cand = after_full[:kk] + "…"
                    if wid(cand, fontsize=FS) <= avail - last_w - gap:
                        after = cand
                        break

            # generated tokens for the same span (one line, shortened only if needed)
            gn = shown
            while gn > 1 and wid("generated: “" + show_join("".join(toks[t:t + gn])) + " …”", fontsize=FS) > avail:
                gn -= 1
            resp = "generated: “" + show_join("".join(toks[t:t + gn])) + (" …”" if gn < L else "”")
            items.append(dict(e=e, L=L, t=t, shown=shown, more=more, lines=lines_txt, before=before,
                              after=after, last_w=last_w, resp=resp))

        # the boxes are as tall as the longest run actually drawn, so short runs leave no empty line
        n_lines = max((len(it["lines"]) for it in items), default=1)
        y_run = [y_before - C_RUN * (i + 1) for i in range(n_lines)]
        y_gen = y_run[-1] - C_GEN
        box_bot = y_gen - C_PAD

        # pass 2: draw
        for i, it in enumerate(items):
            x0 = x_left + i * (w + GUT)
            e, L, t = it["e"], it["L"], it["t"]
            c = color.get(e, OTHER)
            ax.add_patch(FancyBboxPatch((x0, box_bot), w, box_top - box_bot, boxstyle="round,pad=0,rounding_size=0.8",
                                        mutation_aspect=xpt, fc="white", ec=c, lw=2.4, clip_on=False))
            note = f"first {it['shown']} of {L}" if it["more"] else f"{L}-token run"
            ax.text(x0 + 1.2, y_title, f"Case {e} · response tokens {a.start + t}–{a.start + t + L - 1}  ({note})",
                    fontsize=FS, color=c, fontweight="bold", va="center")
            ax.text(x0 + 1.2, y_before, it["before"], fontsize=FS, va="center", color=CHARCOAL)
            for li, ltxt in enumerate(it["lines"]):
                ax.text(x0 + 1.2, y_run[li], ltxt, va="center", color="white", **HIL,
                        bbox=dict(boxstyle="round,pad=0.25", fc=c, ec="none"))
            if it["after"]:
                ax.text(x0 + 1.2 + it["last_w"] + gap, y_run[len(it["lines"]) - 1], it["after"],
                        fontsize=FS, va="center", color=CHARCOAL)
            ax.text(x0 + 1.2, y_gen, it["resp"], fontsize=FS, color=CHARCOAL, va="center")
        if not chosen:
            ax.text(50, C_H / 2, "No pointer-following runs with available example text in this range.",
                    ha="center", color=CHARCOAL, fontsize=FS)

    # footer statistics
    covered = sum(1 for p in prim if p is not None)
    mean_run = (sum(r[0] for r in runs) / len(runs)) if runs else 0
    # fig.text(0.09, 0.012, f"{covered}/{n} shown tokens had ≥1 surviving neighbor ({100 * covered / n:.0f}%) · "
            #  f"{len(runs)} pointer-following runs, mean length {mean_run:.1f} tokens",
            #  fontsize=10, color="#666")
    fig.savefig(a.out, dpi=a.dpi, format='pdf')
    print(f"saved {a.out}  ({covered}/{n} covered, {len(runs)} runs)")


if __name__ == "__main__":
    main()