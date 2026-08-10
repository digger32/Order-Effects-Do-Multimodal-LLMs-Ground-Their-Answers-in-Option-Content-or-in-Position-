#!/usr/bin/env python
"""A2 (BEAM 2) analysis. Reads results/<a2__...>.items.jsonl and quantifies how much
option ORDER — a benign, content-preserving perturbation — moves multiple-choice VLM
scores and rankings. The thesis (BEAM-aligned): accuracy hides a position shortcut;
a model that truly grounds its answer in the option CONTENT is invariant to order.

Per (model, dataset) it computes:
  * accuracy under each permutation condition + across-permutation spread/std;
  * Cochran's Q (paired omnibus): does option order change per-item correctness?
  * position bias: predicted-letter distribution + accuracy vs the gt's position;
  * content-consistency: does the model pick the SAME ORIGINAL option across
    permutations of the same item (the direct position-shortcut probe)?
  * CircularEval accuracy and the perm0->circular inflation gap.
Across models, per dataset:
  * Friedman + Nemenyi CD diagram over permutation conditions (ranking robustness);
  * rank-flip / Kendall-tau of the model leaderboard across seeds AND across single
    permutations (would a different reported ordering crown a different winner?).

Safe to run REPEATEDLY while the run is in progress — uses whatever units exist. Run:
  python -m analysis.run_a2 --results results --config configs/a2_beam.yaml
"""
from __future__ import annotations
import argparse
import glob
import json
import os
from collections import Counter, defaultdict

import numpy as np
import yaml
from scipy import stats as sp

from analysis import stats, figures

LETTERS = "ABCDEFGH"


# --------------------------------------------------------------------- loading
def load_a2(results_dir, paper="a2"):
    """-> dict[(model,dataset,condition,seed)] -> dict[item_id] -> row.
    Keeps the A2-specific fields (order, chosen_orig, gt_orig, rotations) that the
    generic loader drops. Error rows are skipped."""
    data = defaultdict(dict)
    pat = os.path.join(results_dir, f"{paper}__*.items.jsonl")
    for path in glob.glob(pat):
        base = os.path.basename(path)[:-len(".items.jsonl")]
        try:
            _p, model, dataset, condition, seedtag = base.split("__")
        except ValueError:
            continue
        seed = int(seedtag.replace("seed", ""))
        for line in open(path):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" in row or "correct" not in row:
                continue
            data[(model, dataset, condition, seed)][row["id"]] = row
    return data


def _axes(data):
    models = sorted({k[0] for k in data})
    datasets = sorted({k[1] for k in data})
    seeds = sorted({k[3] for k in data})
    return models, datasets, seeds


# Condition ROLES. A condition is only a permutation if it re-orders the options while
# leaving the item otherwise untouched. `circular` is the order-invariant REFERENCE, and
# `txt` is the text-only CONTROL (the image is withheld), so neither belongs in the
# permutation set. This distinction is not cosmetic: when the control leaked into the
# permutation set, the reported spread became perm0-minus-txt (0.51 instead of 0.008 on
# MMBench), Cochran's Q tested "removing the image changes correctness" instead of
# order-invariance, and the no-image leaderboard was counted as a ranking judge.
REFERENCE_CONDITIONS = {"circular"}
CONTROL_CONDITIONS = {"txt"}            # image withheld -> never a permutation
NON_PERM_CONDITIONS = REFERENCE_CONDITIONS | CONTROL_CONDITIONS


def perm_conditions(data, model, dataset, seed):
    """The identity + random-permutation conditions present for this cell, sorted so perm0
    comes first. Reference and control conditions are excluded by construction; every
    order-sensitivity metric funnels through here, so this is the single place that defines
    what counts as a permutation."""
    conds = sorted({k[2] for k in data
                    if k[0] == model and k[1] == dataset and k[3] == seed
                    and k[2] not in NON_PERM_CONDITIONS})
    return sorted(conds, key=lambda c: (c != "perm0", c))


def control_accuracy(data, model, dataset, seed, cond="txt"):
    """Accuracy of the text-only control: what the model scores with NO image. Reported
    beside the permutation results, never inside them, because accuracy reachable without
    the image is by construction not evidence-aligned."""
    vals = list(cell_correct(data, model, dataset, cond, seed).values())
    return float(np.mean(vals)) if vals else None


# --------------------------------------------------------------------- metrics
def cell_correct(data, model, dataset, cond, seed):
    """dict[item_id] -> correct(0/1) for one permutation cell."""
    return {i: float(r["correct"]) for i, r in
            data.get((model, dataset, cond, seed), {}).items()}


def permutation_matrix(data, model, dataset, seed):
    """Aligned binary matrix (items x permutation conditions) over items present in
    EVERY permutation condition -> feeds Cochran's Q and the spread. Returns
    (matrix, conds, item_ids)."""
    conds = perm_conditions(data, model, dataset, seed)
    if len(conds) < 2:
        return None, conds, []
    cells = {c: cell_correct(data, model, dataset, c, seed) for c in conds}
    common = sorted(set.intersection(*[set(cells[c]) for c in conds]))
    if not common:
        return None, conds, []
    M = np.array([[cells[c][i] for c in conds] for i in common], float)
    return M, conds, common


def content_consistency(data, model, dataset, seed):
    """Per item, does the model pick the SAME ORIGINAL option across permutations?
    Returns (agreement_rate, n_items). agreement_rate averages, over items, the modal
    fraction of chosen_orig across the permutation conditions. 1.0 = perfectly
    content-following; ~1/n_opts = position-following (choice tracks the slot, so the
    original index it lands on is effectively random)."""
    conds = perm_conditions(data, model, dataset, seed)
    if len(conds) < 2:
        return None, 0
    by_item = defaultdict(list)
    for c in conds:
        for i, r in data.get((model, dataset, c, seed), {}).items():
            co = r.get("chosen_orig")
            if co is not None:
                by_item[i].append(co)
    rates = []
    for i, choices in by_item.items():
        if len(choices) >= 2:
            modal = Counter(choices).most_common(1)[0][1]
            rates.append(modal / len(choices))
    if not rates:
        return None, 0
    return float(np.mean(rates)), len(rates)


def position_profile(data, model, dataset, seed):
    """Pooled over permutation conditions: distribution of PREDICTED letters (position
    bias) and accuracy as a function of the gt's position. Uses the letter actually
    chosen and the gt letter for each permuted presentation."""
    pred_pos = Counter()
    acc_by_gtpos = defaultdict(list)
    for c in perm_conditions(data, model, dataset, seed):
        for r in data.get((model, dataset, c, seed), {}).values():
            pred = r.get("pred")
            if pred and pred in LETTERS:      # a None pred = no parsable letter, not a crash
                pred_pos[pred] += 1
            gt = r.get("gt")
            if gt and gt in LETTERS and r.get("correct") is not None:
                acc_by_gtpos[gt].append(float(r["correct"]))
    total = sum(pred_pos.values())
    pred_dist = {L: pred_pos.get(L, 0) / total for L in LETTERS if total} if total else {}
    acc_by_pos = {L: float(np.mean(v)) for L, v in sorted(acc_by_gtpos.items()) if v}
    return pred_dist, acc_by_pos


def circular_gap(data, model, dataset, seed):
    """(perm0_acc, circular_acc, drop). CircularEval marks an item correct only if the
    model is right under EVERY rotation; the drop from perm0 is accuracy that a single
    lucky ordering inflated."""
    p0 = cell_correct(data, model, dataset, "perm0", seed)
    circ = cell_correct(data, model, dataset, "circular", seed)
    if not p0 or not circ:
        return None
    common = sorted(set(p0) & set(circ))
    if not common:
        return None
    a = float(np.mean([p0[i] for i in common]))
    b = float(np.mean([circ[i] for i in common]))
    return (a, b, a - b)


def marginal_accuracy(data, model, dataset, seed):
    """Permutation-marginalised accuracy: mean correctness pooled over ALL permutation
    presentations (the order-robust point estimate we recommend reporting instead of a
    single ordering), with a bootstrap CI over items."""
    vals = []
    for c in perm_conditions(data, model, dataset, seed):
        vals.extend(cell_correct(data, model, dataset, c, seed).values())
    if not vals:
        return (None, None, None)
    return stats.bootstrap_ci(np.array(vals, float))


# --------------------------------------------------------------------- ranking
def leaderboard_by_seed(data, models, dataset, seed):
    """Per-model marginal accuracy for one seed -> a leaderboard vector aligned to
    `models` (nan where absent)."""
    return np.array([(marginal_accuracy(data, m, dataset, seed)[0] or np.nan)
                     for m in models], float)


def leaderboard_by_perm(data, models, dataset, seed, cond):
    """Per-model accuracy under ONE specific permutation condition."""
    out = []
    for m in models:
        v = list(cell_correct(data, m, dataset, cond, seed).values())
        out.append(np.mean(v) if v else np.nan)
    return np.array(out, float)


def rank_instability(vectors, labels):
    """Given score vectors (higher=better) under different 'judges' (seeds or single
    permutations), report: distinct top-1 winners, mean pairwise Kendall-tau, and the
    fraction of model PAIRS whose order flips between at least one judge pair."""
    vecs = [(lab, v) for lab, v in zip(labels, vectors)
            if not np.all(np.isnan(v))]
    if len(vecs) < 2:
        return None
    winners = {}
    for lab, v in vecs:
        winners[lab] = int(np.nanargmax(v))
    taus = []
    for a in range(len(vecs)):
        for b in range(a + 1, len(vecs)):
            va, vb = vecs[a][1], vecs[b][1]
            mask = ~(np.isnan(va) | np.isnan(vb))
            if mask.sum() >= 3:
                t, _ = sp.kendalltau(va[mask], vb[mask])
                if not np.isnan(t):
                    taus.append(t)
    return {
        "n_judges": len(vecs),
        "distinct_top1": len(set(winners.values())),
        "top1_by_judge": {lab: int(i) for lab, i in winners.items()},
        "mean_kendall_tau": float(np.mean(taus)) if taus else None,
        "min_kendall_tau": float(np.min(taus)) if taus else None,
    }


# --------------------------------------------------------------------- driver
def _fmt(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--config", default="configs/a2_beam.yaml")
    ap.add_argument("--outdir", default="analysis/out_a2")
    ap.add_argument("--seed", type=int, default=0, help="primary seed for per-model tables")
    args = ap.parse_args()

    yaml.safe_load(open(args.config))            # validate config exists/parses
    data = load_a2(args.results)
    if not data:
        print("no completed A2 units yet — nothing to analyse.")
        return
    models, datasets, seeds = _axes(data)
    os.makedirs(args.outdir, exist_ok=True)
    figdir = os.path.join(args.outdir, "figs")
    report = {"config": os.path.basename(args.config), "seeds": seeds,
              "datasets": {}}

    for ds in datasets:
        s = args.seed if args.seed in seeds else seeds[0]
        print(f"\n=== A2 {ds} (per-model table at seed {s}) ===")
        hdr = (f"{'model':16s} {'marg_acc':>8s} {'perm_std':>8s} {'spread':>7s} "
               f"{'cochQ_p':>8s} {'consist':>7s} {'circ':>6s} {'inflate':>7s} {'posA':>6s}")
        print(hdr); print("-" * len(hdr))
        ds_rep = {"models": {}}
        cons_series, circ0_series, circu_series, posA_series = {}, [], [], []
        marg_bar = []

        for m in models:
            row = {"model": m}
            M, conds, ids = permutation_matrix(data, m, ds, s)
            if M is not None:
                per_cond = M.mean(axis=0)
                row["perm_acc"] = dict(zip(conds, per_cond.tolist()))
                row["perm_std"] = float(per_cond.std())
                row["perm_spread"] = float(per_cond.max() - per_cond.min())
                Q, p, df = stats.cochran_q(M)
                row["cochran_q"] = {"Q": Q, "p": p, "df": df, "n_items": len(ids)}
            else:
                row["perm_std"] = row["perm_spread"] = None
                row["cochran_q"] = None

            marg = marginal_accuracy(data, m, ds, s)
            row["marginal_acc"] = marg
            if marg[0] is not None:
                marg_bar.append({"label": m, "mean": marg[0], "lo": marg[1], "hi": marg[2]})

            cons, n_cons = content_consistency(data, m, ds, s)
            row["content_consistency"] = cons
            if cons is not None:
                cons_series[m] = cons

            cg = circular_gap(data, m, ds, s)
            row["circular"] = ({"perm0_acc": cg[0], "circular_acc": cg[1],
                                "inflation": cg[2]} if cg else None)

            pred_dist, acc_by_pos = position_profile(data, m, ds, s)
            row["pred_letter_dist"] = pred_dist
            row["acc_by_gt_position"] = acc_by_pos
            posA = pred_dist.get("A")

            # text-only control, reported SEPARATELY from the permutation statistics
            txt_acc = control_accuracy(data, m, ds, s)
            row["control_txt"] = {
                "acc": txt_acc,
                "frac_of_perm0": (txt_acc / cg[0]) if (txt_acc and cg and cg[0]) else None}

            ds_rep["models"][m] = row
            cq_p = row["cochran_q"]["p"] if row["cochran_q"] else None
            print(f"{m:16s} {_fmt(marg[0]):>8s} {_fmt(row['perm_std']):>8s} "
                  f"{_fmt(row['perm_spread']):>7s} {_fmt(cq_p):>8s} {_fmt(cons):>7s} "
                  f"{_fmt(cg[1]) if cg else 'n/a':>6s} {_fmt(cg[2]) if cg else 'n/a':>7s} "
                  f"{_fmt(posA):>6s}")

            if cg:
                circ0_series.append(cg[0]); circu_series.append(cg[1])
            posA_series.append(posA if posA is not None else np.nan)

        # ---- figures per dataset
        if marg_bar:
            figures.bar_with_ci(marg_bar, os.path.join(figdir, f"marginal_acc_{ds}"),
                                title=f"{ds}: permutation-marginalised accuracy (95% CI)")
        present = [m for m in models if data.get((m, ds, "circular", s))
                   and data.get((m, ds, "perm0", s))]
        if present:
            figures.grouped_bars(
                present,
                {"perm0 (single order)": [ds_rep["models"][m]["circular"]["perm0_acc"]
                                          for m in present],
                 "CircularEval (all orders)": [ds_rep["models"][m]["circular"]["circular_acc"]
                                               for m in present]},
                os.path.join(figdir, f"circular_inflation_{ds}"),
                title=f"{ds}: accuracy inflation from a single option order")
        if cons_series:
            figures.bar_with_ci(
                [{"label": m, "mean": v, "lo": v, "hi": v} for m, v in cons_series.items()],
                os.path.join(figdir, f"content_consistency_{ds}"),
                title=f"{ds}: content-consistency (1=order-invariant choice)")

        # ---- ranking robustness across permutation conditions (CD diagram)
        conds_all = perm_conditions(data, models[0], ds, s) if models else []
        mat = []
        for c in conds_all:
            rowv = leaderboard_by_perm(data, models, ds, s, c)
            if not np.any(np.isnan(rowv)):
                mat.append(rowv)
        if len(mat) >= 2 and len(models) >= 3:
            fn = stats.friedman_nemenyi(mat)
            ds_rep["friedman_nemenyi"] = {
                "friedman_p": fn["friedman_p"], "cd": fn["cd"],
                "avg_ranks": dict(zip(models, fn["avg_ranks"].tolist()))}
            figures.cd_diagram(models, fn["avg_ranks"], fn["cd"],
                               os.path.join(figdir, f"cd_models_{ds}"),
                               title=f"{ds}: models ranked across {len(mat)} permutations "
                                     f"(Friedman p={fn['friedman_p']:.1e})")

        ds_rep["conditions_used"] = list(conds_all)   # permutations only (see perm_conditions)

        # ---- rank instability across seeds and across single permutations
        seed_vecs = [leaderboard_by_seed(data, models, ds, sd) for sd in seeds]
        ds_rep["rank_instability_across_seeds"] = rank_instability(
            seed_vecs, [f"seed{sd}" for sd in seeds])
        perm_vecs = [leaderboard_by_perm(data, models, ds, s, c) for c in conds_all]
        ds_rep["rank_instability_across_permutations"] = rank_instability(
            perm_vecs, conds_all)

        ri = ds_rep["rank_instability_across_permutations"]
        if ri:
            print(f"  rank stability across {ri['n_judges']} single permutations: "
                  f"{ri['distinct_top1']} distinct top-1 model(s), "
                  f"mean Kendall-tau={_fmt(ri['mean_kendall_tau'])}, "
                  f"min={_fmt(ri['min_kendall_tau'])}")

        report["datasets"][ds] = ds_rep

    with open(os.path.join(args.outdir, "a2_stats.json"), "w") as f:
        json.dump(report, f, indent=2,
                  default=lambda o: o.tolist() if isinstance(o, np.ndarray) else o)

    # Gate artifacts. `conditions_used` is written so the gate can VERIFY that the omnibus
    # was computed over permutations only: a control condition appearing there means the
    # statistics were contaminated, which is exactly the failure this release fixes.
    statsdir = os.path.join(args.results, "stats")
    os.makedirs(statsdir, exist_ok=True)
    omnibus, posthoc = {}, {}
    for ds, ds_rep in report["datasets"].items():
        fn = ds_rep.get("friedman_nemenyi")
        if fn:
            omnibus[ds] = {"friedman_p": fn["friedman_p"],
                           "conditions_used": ds_rep.get("conditions_used", []),
                           "control_conditions_excluded": sorted(CONTROL_CONDITIONS),
                           "reference_conditions_excluded": sorted(REFERENCE_CONDITIONS)}
            posthoc[ds] = {"cd": fn["cd"], "avg_ranks": fn["avg_ranks"]}
    json.dump(omnibus, open(os.path.join(statsdir, "omnibus.json"), "w"), indent=2)
    json.dump(posthoc, open(os.path.join(statsdir, "posthoc.json"), "w"), indent=2)
    print(f"\nwrote {args.outdir}/a2_stats.json, {statsdir}/omnibus.json + posthoc.json, "
          f"figures in {figdir}/")


if __name__ == "__main__":
    main()
