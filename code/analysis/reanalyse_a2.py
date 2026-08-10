#!/usr/bin/env python3
"""Corrected A2 analysis over results_final/*.items.jsonl.

WHY THIS EXISTS. The text-only control (`txt`) was declared in the same `conditions:` block
as the permutations, so every downstream routine that iterates conditions swallowed it as if
it were one. That silently corrupted the permutation statistics: the reported spread became
perm0 minus txt (0.51 instead of 0.008 on MMBench), Cochran's Q was run over 10 conditions
including the no-image one (so it tested "removing the image changes correctness", which is
trivially true, not order-invariance), and the rank-stability judges included the no-image
ranking. The runs themselves are clean and gate-certified; only the GROUPING was wrong, so
this recomputes from the same per-item files. No GPU time is needed.

Condition roles, kept strictly apart here:
  PERMUTATIONS  perm0, perm_rand_*   -> order-sensitivity, EAS, Cochran's Q, ranking
  REFERENCE     circular             -> order-invariant accuracy, inflation gap
  CONTROL       txt                  -> accuracy reachable with NO image (never a permutation)

EAS is reported two ways because unparsable answers are a real behaviour, not noise:
  EAS_strict  an unparsable answer is its own category, so letter -> unparsable counts as a
              flip. This is the conservative reading and the one to report.
  EAS_dropna  unparsable presentations are ignored (the older, more permissive definition).
The gap between them is the sensitivity of the headline to that choice.

Run:  python3 reanalyse_a2.py --results results_final --out analysis/out_a2_final
"""
from __future__ import annotations
import argparse, glob, json, os
from collections import Counter, defaultdict

import numpy as np
from scipy import stats as sp

UNPARSED = "<unparsed>"          # sentinel category for a missing/None answer


def parse_uid(base):
    p = base.split("__")
    return (p[1], p[2], p[3], p[4]) if len(p) >= 5 else (None,) * 4


def load(results_dir, paper="a2"):
    """-> data[(model,dataset)][item_id] = list of presentation rows; plus anomaly counts."""
    data = defaultdict(lambda: defaultdict(list))
    anomalies = Counter()
    for path in sorted(glob.glob(os.path.join(results_dir, f"{paper}__*.items.jsonl"))):
        base = os.path.basename(path)[:-len(".items.jsonl")]
        model, dataset, cond, seed = parse_uid(base)
        if model is None:
            anomalies["unparsable_filename"] += 1
            continue
        for ln in open(path):
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                anomalies["unparsable_row"] += 1
                continue
            if "id" not in r:
                anomalies["row_without_id"] += 1
                continue
            for k in ("correct", "chosen_orig", "pred"):
                if k not in r:
                    anomalies[f"row_missing_{k}"] += 1
            r["_cond"], r["_seed"] = cond, seed
            data[(model, dataset)][r["id"]].append(r)
    return data, anomalies


def is_perm(cond):
    return cond == "perm0" or cond.startswith("perm_rand")


def correct_of(r):
    """Correctness as a float, or None when the row does not record it. A row without
    `correct` is counted, never silently treated as a zero."""
    v = r.get("correct")
    return None if v is None else float(v)


def chosen_of(r):
    """The originally-indexed option the model chose, or the UNPARSED sentinel when no
    option could be parsed from the generation."""
    v = r.get("chosen_orig")
    return UNPARSED if v is None else v


def cochran_q(mat):
    M = np.asarray(mat, float)
    if M.size == 0 or M.shape[1] < 2:
        return float("nan"), float("nan"), 0
    k = M.shape[1]
    col, row, N = M.sum(0), M.sum(1), M.sum()
    denom = k * N - (row ** 2).sum()
    if denom == 0:
        return 0.0, 1.0, k - 1
    Q = (k - 1) * (k * (col ** 2).sum() - N ** 2) / denom
    return float(Q), float(sp.chi2.sf(Q, k - 1)), k - 1


def boot_ci(vals, n=2000, seed=0):
    v = np.asarray([x for x in vals if x is not None], float)
    if v.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, (n, v.size))].mean(1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def analyse_cell(items):
    perm, circ, txt = defaultdict(list), defaultdict(list), defaultdict(list)
    for iid, plist in items.items():
        for r in plist:
            c = r["_cond"]
            (perm if is_perm(c) else circ if c == "circular" else txt)[iid].append(r)

    # ---- accuracy per permutation condition (permutations ONLY)
    cond_vals = defaultdict(list)
    for iid, pl in perm.items():
        for r in pl:
            v = correct_of(r)
            if v is not None:
                cond_vals[r["_cond"]].append(v)
    cond_acc = {c: float(np.mean(v)) for c, v in cond_vals.items() if v}
    spread = (max(cond_acc.values()) - min(cond_acc.values())) if cond_acc else float("nan")
    pstd = float(np.std(list(cond_acc.values()))) if cond_acc else float("nan")
    marg = float(np.mean(list(cond_acc.values()))) if cond_acc else float("nan")
    all_perm_correct = [v for vs in cond_vals.values() for v in vs]
    ci = boot_ci(all_perm_correct)

    # ---- EAS over permutation presentations
    kappa_strict, kappa_drop = {}, {}
    consistent_letter, all_unparsed = {}, {}
    unparsed_rows = total_rows = 0
    for iid, pl in perm.items():
        chosen_all = [chosen_of(r) for r in pl]
        total_rows += len(chosen_all)
        unparsed_rows += sum(1 for c in chosen_all if c is UNPARSED)
        if chosen_all:
            top_cat, top_n = Counter(chosen_all).most_common(1)[0]
            kappa_strict[iid] = top_n / len(chosen_all)
            # An item is evidence-consistent only if every presentation agrees ON A REAL
            # OPTION. An item the model never managed to answer agrees trivially (all
            # unparsable) and must NOT be credited as grounded; it is tracked separately.
            consistent_letter[iid] = (top_n == len(chosen_all)) and (top_cat is not UNPARSED)
            all_unparsed[iid] = all(c is UNPARSED for c in chosen_all)
        kept = [c for c in chosen_all if c is not UNPARSED]
        if kept:
            kappa_drop[iid] = Counter(kept).most_common(1)[0][1] / len(kept)
    eas_strict = float(np.mean(list(consistent_letter.values()))) if consistent_letter else float("nan")
    eas_drop = float(np.mean([v == 1.0 for v in kappa_drop.values()])) if kappa_drop else float("nan")
    unparsed_rate = unparsed_rows / total_rows if total_rows else float("nan")
    all_unparsed_rate = float(np.mean(list(all_unparsed.values()))) if all_unparsed else float("nan")

    # ---- Cochran's Q on items with a complete permutation set
    npres = Counter(len(pl) for pl in perm.values())
    kfull = npres.most_common(1)[0][0] if npres else 0
    mat = []
    for iid, pl in perm.items():
        if len(pl) != kfull:
            continue
        vals = [correct_of(r) for r in pl]
        if any(v is None for v in vals):
            continue
        mat.append(vals)
    Q, p, dfq = cochran_q(mat)

    # ---- circular reference and text-only control
    def acc(d):
        v = [correct_of(r) for pl in d.values() for r in pl]
        v = [x for x in v if x is not None]
        return float(np.mean(v)) if v else float("nan")
    perm0_acc = cond_acc.get("perm0", float("nan"))
    circ_acc, txt_acc = acc(circ), acc(txt)

    # ---- shortcut probes among prior-driven items
    prior_ids = [i for i, ok in consistent_letter.items()
                 if not ok and not all_unparsed.get(i)]
    fo = tot = 0
    nopt = []
    for iid in prior_ids:
        for r in perm[iid]:
            pred = r.get("pred")
            if pred:
                fo += int(pred == "A")
                tot += 1
            if r.get("order"):
                nopt.append(len(r["order"]))
    n_opts = int(round(float(np.mean(nopt)))) if nopt else 4

    # ---- position profile (accuracy by the gold option's shown position)
    pos = defaultdict(list)
    for iid, pl in perm.items():
        for r in pl:
            order, gt0, v = r.get("order"), r.get("gt_orig"), correct_of(r)
            if order and gt0 is not None and v is not None and gt0 in order:
                pos[order.index(gt0)].append(v)
    rstd = float(np.std([np.mean(v) for v in pos.values()])) if pos else float("nan")

    return dict(
        n_items=len(perm), n_perm_conditions=len(cond_acc), perm_acc=cond_acc,
        marg_acc=marg, marg_ci95=ci, perm_spread=spread, perm_std=pstd,
        EAS_strict=eas_strict, EAS_dropna=eas_drop,
        prior_driven=(1 - eas_strict) if eas_strict == eas_strict else float("nan"),
        unparsed_rate=unparsed_rate, all_unparsed_rate=all_unparsed_rate,
        cochran={"Q": Q, "p": p, "df": dfq, "n_items": len(mat)},
        perm0_acc=perm0_acc, circular_acc=circ_acc,
        circular_gap=perm0_acc - circ_acc,
        control_txt_acc=txt_acc,
        control_txt_frac_of_perm0=(txt_acc / perm0_acc) if perm0_acc else float("nan"),
        first_option_rate=(fo / tot) if tot else float("nan"), chance=1.0 / n_opts,
        RStd=rstd,
    )


def rank_stability(report):
    """Kendall tau of the per-condition ranking against the native (perm0) ranking, over
    PERMUTATION conditions only. The control ranking is deliberately excluded: a leaderboard
    computed without the image is not a permutation of the benchmark."""
    out = {}
    by_ds = defaultdict(dict)
    for key, r in report.items():
        m, ds = key.split("|")
        by_ds[ds][m] = r["perm_acc"]
    for ds, models in by_ds.items():
        names = sorted(models)
        base = [models[m].get("perm0", float("nan")) for m in names]
        order = sorted(range(len(names)), key=lambda i: -base[i])
        conds = sorted({c for m in names for c in models[m] if c != "perm0"})
        taus, tops = [], {names[order[0]]}
        for c in conds:
            vals = [models[m].get(c) for m in names]
            if any(v is None for v in vals):
                continue
            if len(order) < 3:          # tau is undefined for fewer than three competitors
                continue
            t, _ = sp.kendalltau([base[i] for i in order], [vals[i] for i in order])
            if t == t:                      # skip a NaN from an all-tied ranking
                taus.append(float(t))
            tops.add(names[int(np.argmax(vals))])
        out[ds] = {"n_permutation_judges": len(taus), "distinct_top1": len(tops),
                   "top1_models": sorted(tops),
                   "mean_kendall_tau": float(np.mean(taus)) if taus else float("nan"),
                   "min_kendall_tau": float(np.min(taus)) if taus else float("nan")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_final")
    ap.add_argument("--out", default="analysis/out_a2_final")
    a = ap.parse_args()

    data, anomalies = load(a.results)
    if anomalies:
        print("=== DATA ANOMALIES (counted, not hidden) ===")
        for k, v in anomalies.most_common():
            print(f"  {k}: {v}")
        print()

    report = {}
    for (m, ds), items in sorted(data.items()):
        r = analyse_cell(items)
        if r["n_items"]:
            report[f"{m}|{ds}"] = r
    ranks = rank_stability(report)

    os.makedirs(a.out, exist_ok=True)
    outp = os.path.join(a.out, "a2_corrected.json")
    json.dump({"per_cell": report, "rank_stability": ranks,
               "anomalies": dict(anomalies)}, open(outp, "w"), indent=2)

    for ds in sorted({k.split("|")[1] for k in report}):
        print(f"\n=== {ds} ===")
        print(f"{'model':15s} {'EASstr':>7s} {'EASdrop':>8s} {'prior%':>7s} {'unpars%':>8s} "
              f"{'perm0':>7s} {'marg':>7s} {'spread':>7s} {'circ':>7s} {'gap':>7s} "
              f"{'txt':>7s} {'txt/p0':>7s} {'firstA':>7s} {'RStd':>6s} {'cochP':>9s}")
        for key in sorted(report, key=lambda k: -report[k]["perm0_acc"]):
            m, d2 = key.split("|")
            if d2 != ds:
                continue
            r = report[key]
            print(f"{m:15s} {r['EAS_strict']:7.3f} {r['EAS_dropna']:8.3f} "
                  f"{100*r['prior_driven']:7.1f} {100*r['unparsed_rate']:8.2f} "
                  f"{r['perm0_acc']:7.4f} {r['marg_acc']:7.4f} {r['perm_spread']:7.4f} "
                  f"{r['circular_acc']:7.4f} {r['circular_gap']:+7.4f} "
                  f"{r['control_txt_acc']:7.4f} {r['control_txt_frac_of_perm0']:7.3f} "
                  f"{r['first_option_rate']:7.3f} {r['RStd']:6.3f} {r['cochran']['p']:9.2e}")
        rs = ranks[ds]
        print(f"  ranking over {rs['n_permutation_judges']} PERMUTATION judges: "
              f"{rs['distinct_top1']} distinct top-1 {rs['top1_models']}, "
              f"tau mean={rs['mean_kendall_tau']:.3f} min={rs['min_kendall_tau']:.3f}")
    print(f"\nwrote {outp}")


if __name__ == "__main__":
    main()
