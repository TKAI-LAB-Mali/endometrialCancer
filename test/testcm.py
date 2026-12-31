import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib import cm, colors
from mpl_toolkits.axes_grid1 import make_axes_locatable
import re

"""Usage:
python test/testcm.py accuracy/jbhi/jbhi_test_unif.csv accuracy/jbhi/jbhi_test_unif_reto_0.15.csv --name-a LLM --name-b ERM --out accuracy/jbhi/unocm.pdf
python test/testcm.py accuracy/jbhi/jbhi_test_dual.csv accuracy/jbhi/jbhi_test_dual_reto_0.15.csv --name-a LLM --name-b ERM --out accuracy/jbhi/dualcm.pdf
python test/testcm.py accuracy/jbhi/jbhi_test_base.csv accuracy/jbhi/jbhi_test_base_reto_0.3.csv --name-a LLM --name-b ERM --out accuracy/jbhi/basecm.pdf
"""

STAGE_PREFIX = re.compile(r"^(IV|I{1,3})[ABC]?m?")  # IA, IIC, IIIB, IVB, ...
plt.rcParams["font.family"] = "DejaVu Serif"

def hyphenate(label, max_chars=5, line_chars=7):
    """Break a label longer than max_chars over lines with a hyphen.
    Splits after the stage prefix when there is one (IAmPOLEmb -> IA-/mPOLEmb);
    any remaining piece longer than line_chars is broken every line_chars characters."""
    s = str(label)
    if len(s) <= max_chars:
        return s
    m = STAGE_PREFIX.match(s)
    if m and 0 < m.end() < len(s):
        head, tail = s[:m.end()], s[m.end():]
    else:
        head, tail = s[:line_chars], s[line_chars:]
    if not tail:
        return head
    rest = tail if len(tail) <= line_chars else hyphenate(tail, line_chars, line_chars)
    return head + "\n-" + rest


def plot_dual_confusion_matrix(cm_a, cm_b, labels,
                               name_a="Model A", name_b="Model B",
                               cmap_a="Blues", cmap_b="Oranges",
                               normalize=False, ax=None):
    """Draw two confusion matrices in one grid.
    Each cell is split diagonally: upper-left triangle = cm_a, lower-right = cm_b."""
    cm_a, cm_b = np.asarray(cm_a, float), np.asarray(cm_b, float)
    if normalize:  # row-normalize (per true class)
        cm_a = cm_a / cm_a.sum(axis=1, keepdims=True)
        cm_b = cm_b / cm_b.sum(axis=1, keepdims=True)

    n = len(labels)
    if ax is None:
        _, ax = plt.subplots(figsize=(7,5))

    # Shared scale so colors are comparable between the two matrices
    vmax = max(cm_a.max(), cm_b.max())
    norm = colors.Normalize(vmin=0, vmax=vmax)
    cmap_a, cmap_b = plt.get_cmap(cmap_a), plt.get_cmap(cmap_b)
    fmt = "{:.2f}" if normalize else "{:.0f}"

    def text_color(rgba):
        r, g, b, _ = rgba
        return "white" if (0.299 * r + 0.587 * g + 0.114 * b) < 0.5 else "black"

    for i in range(n):          # row = true label
        for j in range(n):      # col = predicted label
            # corners: top-left, top-right, bottom-right, bottom-left
            tl, tr, br, bl = (j, i), (j + 1, i), (j + 1, i + 1), (j, i + 1)

            ca = cmap_a(norm(cm_a[i, j]))
            cb = cmap_b(norm(cm_b[i, j]))
            ax.add_patch(Polygon([tl, tr, bl], facecolor=ca, edgecolor="white", lw=1))
            ax.add_patch(Polygon([tr, br, bl], facecolor=cb, edgecolor="white", lw=1))

            ax.text(j + 0.28, i + 0.32, fmt.format(cm_a[i, j]),
                    ha="center", va="center", fontsize= 10, color=text_color(ca))
            ax.text(j + 0.72, i + 0.70, fmt.format(cm_b[i, j]),
                    ha="center", va="center", fontsize= 10, color=text_color(cb))

    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)  # row 0 at top
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(n) + 0.5)
    ax.set_yticks(np.arange(n) + 0.5)
    # Hyphenated labels are short enough to sit flat, which avoids diagonal overlap
    tick_labels = [hyphenate(l) for l in labels]
    ax.set_xticklabels(tick_labels, fontsize=8, multialignment="center")
    ax.set_yticklabels(tick_labels, fontsize=9, multialignment="center")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    for s in ax.spines.values():
        s.set_visible(False)

    # Two colorbars, one per matrix
    fig = ax.figure
    divider = make_axes_locatable(ax)
    cax_a = divider.append_axes("right", size="4%", pad=0.15)
    cax_b = divider.append_axes("right", size="4%", pad=0.5)
    cb_a = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap_a), cax=cax_a)
    cb_a.ax.tick_params(labelsize=6)
    cb_a.set_label(f"{name_a} (upper-left)", fontsize=9)
    cb_b = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap_b), cax=cax_b)
    cb_b.set_label(f"{name_b} (lower-right)", fontsize=9)
    cb_b.ax.tick_params(labelsize=6)
    return ax


def _find_col(df, given, keywords, fallback_idx, exclude=()):
    """Pick a column: explicit name > name containing a keyword > position."""
    if given:
        return given
    for c in df.columns:
        name = str(c).lower()
        if any(k in name for k in keywords) and not any(x in name for x in exclude):
            return c
    return df.columns[fallback_idx]


ACC_WORDS = ["acc", "correct", "match", "right", "hit", "is_"]

def clean_label(content):
    """Strip markdown/HTML artifacts from a label (same replacements, same order)."""
    content = str(content)
    content = content.replace('*', '')
    content = content.replace("<sub>", "")
    content = content.replace("</sub>", "")
    content = content.replace("_", '')
    content = content.replace('\\n', '\n')
    content = content.replace('\\', '')
    content = content.replace("‑", "-")
    content = content.replace(" ", " ")
    content = content.replace("&nbsp;", " ")
    content = content.replace(" ", " ")
    content = content.replace('MolecularModifier', 'Molecular-Integrated')
    content = content.strip()
    content = re.sub(r'[123]$', '', content)  # drop trailing sub-stage digit
    return content

def read_predictions(path, true_col=None, pred_col=None, acc_col=None):
    """Read a CSV with columns: true label, predicted label, 0/1 accuracy.
    Returns (y_true, y_pred) as strings. The 0/1 column is only used to sanity-check."""
    df = pd.read_csv(path)
    ac = _find_col(df, acc_col, ACC_WORDS, 2 if df.shape[1] > 2 else -1)
    rest = df.drop(columns=[ac]) if ac in df.columns else df
    tc = _find_col(rest, true_col, ["true", "actual", "label", "target", "gt", "gold"], 0,
                   exclude=["pred"] + ACC_WORDS)
    pc = _find_col(rest, pred_col, ["pred", "output", "guess"], 1, exclude=ACC_WORDS)
    if len({tc, pc, ac}) < 3:
        raise ValueError(f"{path}: couldn't tell the columns apart; pass --true-col, "
                         f"--pred-col and --acc-col. Columns: {list(df.columns)}")

    df = df[[tc, pc, ac]].dropna(subset=[tc, pc])
    y_true = df[tc].map(clean_label).to_numpy()
    y_pred = df[pc].map(clean_label).to_numpy()

    # Cross-check the 0/1 column against true == pred
    acc = pd.to_numeric(df[ac], errors="coerce").to_numpy()
    derived = (y_true == y_pred).astype(int)
    ok = ~np.isnan(acc)
    mismatches = int((acc[ok] != derived[ok]).sum())
    print(f"{path}: true='{tc}', pred='{pc}', acc='{ac}', {len(df)} rows, "
          f"accuracy={derived.mean():.3f} (from 0/1 column: {np.nanmean(acc):.3f})")
    if mismatches:
        print(f"  warning: {mismatches} rows where '{ac}' disagrees with true == pred")
    return y_true, y_pred


def confusion(y_true, y_pred, labels):
    idx = {lab: k for k, lab in enumerate(labels)}
    cm_ = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm_[idx[t], idx[p]] += 1
    return cm_


def _sort_labels(values):
    try:
        return sorted(values, key=float)  # numeric labels in numeric order
    except ValueError:
        return sorted(values)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Overlay two confusion matrices from CSVs.")
    p.add_argument("csv_a", help="first CSV (true label, predicted label, 0/1 accuracy)")
    p.add_argument("csv_b", help="second CSV (true label, predicted label, 0/1 accuracy)")
    p.add_argument("--name-a", default="Model A")
    p.add_argument("--name-b", default="Model B")
    p.add_argument("--true-col", default="Actual stage")
    p.add_argument("--pred-col", default="Predicted stage")
    p.add_argument("--acc-col", default="Accuracy", help="0/1 accuracy column name (auto-detected if omitted)")
    p.add_argument("--normalize", action="store_true", help="show per-class rates instead of counts")
    p.add_argument("--out", default="dual_confusion_matrix.pdf")
    args = p.parse_args()

    ta, pa = read_predictions(args.csv_a, args.true_col, args.pred_col, args.acc_col)
    tb, pb = read_predictions(args.csv_b, args.true_col, args.pred_col, args.acc_col)

    # Same class list (and order) for both matrices
    labels = _sort_labels(set(ta) | set(pa) | set(tb) | set(pb))
    cm1 = confusion(ta, pa, labels)
    cm2 = confusion(tb, pb, labels)

    ax = plot_dual_confusion_matrix(cm1, cm2, labels, args.name_a, args.name_b,
                                    normalize=args.normalize)
    if "test" in args.csv_a:
        split = "Test set"
    elif "prompt" in args.csv_a:
        split = "Prompt set"
    else:
        raise ValueError(f"Can't tell prompt vs test set from '{args.csv_a}'")

    if "base" in args.csv_a:
        model = "Base"
    elif "unif" in args.csv_a:
        model = "Unified-ERM"
    elif "dual" in args.csv_a:
        model = "Dual-ERM"
    else:
        raise ValueError(f"Can't tell the model from '{args.csv_a}'")
    ax.set_title(f"{model}: {args.name_a} vs {args.name_b} ({split})", fontsize=15, multialignment="center")
    
    plt.tight_layout()
    plt.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"saved {args.out}")
    plt.show()