"""Figures for A1/A2. Saves PDF (vector, for LaTeX) + PNG (preview).

  degradation_curves : per corruption family, accuracy vs severity, per model (CI band)
  bar_with_ci        : accuracy per model per condition with bootstrap CIs
  cd_diagram         : classic Demsar critical-difference diagram (avg ranks + CD bar)
"""
from __future__ import annotations
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path + ".pdf", bbox_inches="tight")
    fig.savefig(path + ".png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def bar_with_ci(rows, path, title=""):
    """rows: list of dicts {label, mean, lo, hi}. One grouped bar chart."""
    labels = [r["label"] for r in rows]
    means = [r["mean"] for r in rows]
    lo = [r["mean"] - r["lo"] for r in rows]
    hi = [r["hi"] - r["mean"] for r in rows]
    fig, ax = plt.subplots(figsize=(max(6, len(rows) * 0.7), 4))
    x = np.arange(len(rows))
    ax.bar(x, means, yerr=[lo, hi], capsize=3, color="#4477aa")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("accuracy")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    _save(fig, path)


_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h"]


def grouped_bars(groups, series, path, title="", ylabel="accuracy",
                 err=None, rotate=45):
    """Grouped bar chart. groups: list of x-axis labels (e.g. models).
    series: dict[series_name] -> list of values aligned with `groups`.
    err (optional): dict[series_name] -> list of (lo_err, hi_err) or symmetric errs.
    """
    names = list(series)
    x = np.arange(len(groups))
    w = 0.8 / max(1, len(names))
    fig, ax = plt.subplots(figsize=(max(6, len(groups) * 0.9), 4))
    cmap = plt.get_cmap("tab10")
    for i, s in enumerate(names):
        yerr = None
        if err and s in err:
            e = np.asarray(err[s], float)
            yerr = e.T if e.ndim == 2 else e
        ax.bar(x + i * w - 0.4 + w / 2, series[s], w, label=s,
               yerr=yerr, capsize=3, color=cmap(i % 10))
    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=rotate, ha="right" if rotate else "center")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    _save(fig, path)


def degradation_curves(curves, path, title="", xlabel="severity", split_outlier=True):
    """curves: dict[model] -> list of (severity, mean, lo, hi). One line+band per model.

    If a single model sits far below the rest (e.g. a degenerate exact-match outlier),
    the y-axis is broken into a tall bulk panel and a short outlier panel so the
    near-flat majority curves stay legible. Distinct colour+marker per model.
    """
    models = sorted(curves)
    cmap = plt.get_cmap("tab10")
    mean_of = {m: [p[1] for p in sorted(curves[m])] for m in models}

    # detect a low outlier: lowest-mean model clearly separated from the bulk
    do_split = False
    if split_outlier and len(models) > 2:
        lo_m = min(models, key=lambda m: np.mean(mean_of[m]))
        bulk = [v for m in models if m != lo_m for v in mean_of[m]]
        lo_vals = mean_of[lo_m]
        spread = (max(bulk) - min(bulk)) if bulk else 0.0
        gap = (min(bulk) - max(lo_vals)) if bulk else 0.0
        do_split = bool(bulk) and gap > 0.05 and gap > 0.4 * (spread + 1e-9)

    def _plot(ax):
        for i, m in enumerate(models):
            pts = sorted(curves[m])
            xs = [p[0] for p in pts]
            ms = [p[1] for p in pts]
            los = [p[2] for p in pts]
            his = [p[3] for p in pts]
            c = cmap(i % 10)
            ax.plot(xs, ms, marker=_MARKERS[i % len(_MARKERS)], color=c,
                    label=m, lw=1.3, ms=4)
            ax.fill_between(xs, los, his, alpha=0.12, color=c)
        ax.grid(alpha=0.3)

    if do_split:
        fig, (axt, axb) = plt.subplots(
            2, 1, sharex=True, figsize=(6.5, 4.6),
            gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08})
        _plot(axt); _plot(axb)
        pad_b = 0.4 * (spread + 1e-9)
        axt.set_ylim(min(bulk) - pad_b, max(bulk) + pad_b)
        pad_l = 0.5 * (max(lo_vals) - min(lo_vals) + 1e-9) + 0.02
        axb.set_ylim(min(lo_vals) - pad_l, max(lo_vals) + pad_l)
        # broken-axis cosmetics
        axt.spines["bottom"].set_visible(False)
        axb.spines["top"].set_visible(False)
        axt.tick_params(labelbottom=False)
        d = 0.008
        for ax, ys in ((axt, (-d, +d)), (axb, (1 - d, 1 + d))):
            kw = dict(transform=ax.transAxes, color="k", clip_on=False, lw=0.8)
            ax.plot((-d, +d), ys, **kw)
            ax.plot((1 - d, 1 + d), ys, **kw)
        axb.set_xlabel(xlabel)
        axt.set_ylabel("accuracy")
        axt.yaxis.set_label_coords(-0.085, 0.35)
        axt.set_title(title)
        axt.legend(fontsize=7, ncol=2, loc="best")
    else:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        _plot(ax)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("accuracy")
        ax.set_title(title)
        ax.legend(fontsize=7, ncol=2)
    _save(fig, path)


def box_by_group(groups, values, path, title="", ylabel="accuracy", rotate=45):
    """One box per group (e.g. per model) over its list of values (per-permutation
    accuracies) — shows the ORDER-INDUCED spread directly, not just a point + CI."""
    labels = list(groups)
    data = [values[g] for g in labels]
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.8), 4))
    ax.boxplot(data, showfliers=True, widths=0.6)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=rotate, ha="right" if rotate else "center")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    _save(fig, path)


def dumbbell(labels, left, right, path, title="", left_name="perm0",
             right_name="CircularEval", xlabel="accuracy"):
    """Dumbbell / slope plot: two dots per row (e.g. single-order vs circular accuracy)
    joined by a line, so the INFLATION gap reads at a glance. Rows sorted by the gap."""
    order = sorted(range(len(labels)), key=lambda i: (left[i] - right[i]))
    labels = [labels[i] for i in order]
    left = [left[i] for i in order]; right = [right[i] for i in order]
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6.5, 0.5 * len(labels) + 1.2))
    for i in y:
        ax.plot([right[i], left[i]], [i, i], color="#bbbbbb", lw=2, zorder=1)
    ax.scatter(left, y, color="#4477aa", label=left_name, zorder=2)
    ax.scatter(right, y, color="#cc6677", label=right_name, zorder=2)
    ax.set_yticks(y); ax.set_yticklabels(labels)
    ax.set_xlabel(xlabel); ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    _save(fig, path)


def position_heatmap(models, letters, dist, path, title="", cbar_label="P(chosen)"):
    """models x option-letter heatmap of the predicted-ID distribution (the canonical
    selection-bias picture). dist: dict[model] -> {letter: prob}. A uniform row = no
    position bias; a spike (e.g. all mass on 'A') = a first-position shortcut."""
    M = np.array([[dist.get(m, {}).get(L, 0.0) for L in letters] for m in models], float)
    fig, ax = plt.subplots(figsize=(max(4, len(letters) * 0.7), 0.5 * len(models) + 1.2))
    im = ax.imshow(M, aspect="auto", cmap="magma", vmin=0,
                   vmax=max(1e-6, float(M.max())))
    ax.set_xticks(range(len(letters))); ax.set_xticklabels(letters)
    ax.set_yticks(range(len(models))); ax.set_yticklabels(models)
    for i in range(len(models)):
        for j in range(len(letters)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                    color="white" if M[i, j] < 0.6 * M.max() else "black", fontsize=7)
    fig.colorbar(im, ax=ax, label=cbar_label, fraction=0.046, pad=0.04)
    ax.set_title(title)
    _save(fig, path)


def bump_chart(conditions, models, score_by_cond, path, title="", tau=None):
    """Rank-trajectory (bump) chart: x = conditions (permutations/seeds), y = leaderboard
    rank (1 = best, at top), one line per model. A flat line = a rank-stable model; a
    steep line = a model whose leaderboard position depends on the arbitrary order.
    score_by_cond: dict[condition] -> np.array of per-model scores aligned to `models`."""
    ranks = {}
    for c in conditions:
        s = np.asarray(score_by_cond[c], float)
        order = np.argsort(-s)                        # best first
        r = np.empty(len(s)); r[order] = np.arange(1, len(s) + 1)
        ranks[c] = r
    x = np.arange(len(conditions))
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(max(6, len(conditions) * 0.9), 0.45 * len(models) + 1.5))
    for mi, m in enumerate(models):
        ys = [ranks[c][mi] for c in conditions]
        ax.plot(x, ys, marker="o", ms=5, lw=1.4, color=cmap(mi % 10))
        ax.text(x[0] - 0.08, ys[0], m, ha="right", va="center", fontsize=7)
        ax.text(x[-1] + 0.08, ys[-1], m, ha="left", va="center", fontsize=7)
    ax.set_yticks(range(1, len(models) + 1))
    ax.invert_yaxis()
    ax.set_xticks(x)
    ax.set_xticklabels(conditions, rotation=45, ha="right")
    ax.set_ylabel("leaderboard rank")
    t = title + (f"  (mean Kendall-$\\tau$={tau:.2f})" if tau is not None else "")
    ax.set_title(t)
    ax.grid(axis="y", alpha=0.3)
    _save(fig, path)


def cd_diagram(names, avg_ranks, cd, path, title=""):
    """Classic critical-difference diagram. Lower rank = better (left)."""
    names = list(names)
    avg_ranks = np.asarray(avg_ranks, float)
    order = np.argsort(avg_ranks)
    names = [names[i] for i in order]
    ranks = avg_ranks[order]
    k = len(names)
    lo, hi = 1, k
    fig, ax = plt.subplots(figsize=(7, 1.2 + 0.3 * k))
    ax.set_xlim(lo - 0.5, hi + 0.5)
    ax.set_ylim(0, k + 1)
    ax.invert_xaxis()
    ax.hlines(k + 0.5, lo, hi, color="k")
    for r in range(lo, hi + 1):
        ax.vlines(r, k + 0.4, k + 0.6, color="k")
        ax.text(r, k + 0.8, str(r), ha="center", fontsize=8)
    for i, (n, r) in enumerate(zip(names, ranks)):
        y = k - i
        ax.plot([r, r], [y, k + 0.5], color="gray", lw=0.8)
        ax.plot([r, lo - 0.4 if i < k / 2 else hi + 0.4], [y, y], color="gray", lw=0.8)
        side = lo - 0.45 if i < k / 2 else hi + 0.45
        ha = "right" if i < k / 2 else "left"
        ax.text(side, y, f"{n} ({r:.2f})", ha=ha, va="center", fontsize=8)
    # CD bar
    ax.hlines(0.4, hi, hi - cd, color="k", lw=2)
    ax.text(hi - cd / 2, 0.7, f"CD = {cd:.2f}", ha="center", fontsize=8)
    ax.set_title(title)
    ax.axis("off")
    _save(fig, path)
