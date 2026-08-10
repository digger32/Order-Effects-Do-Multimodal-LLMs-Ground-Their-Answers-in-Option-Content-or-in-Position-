#!/usr/bin/env python3
"""Evidence-alignment report (EAS) for A2.

This is a thin front-end over `analysis.reanalyse_a2`, which holds the single implementation
of the metric. Two divergent copies of an evidence-alignment score is exactly how a paper
ends up quoting two different headline numbers, so the logic lives in one module and this
script only selects and prints.

WHAT CHANGED IN THIS RELEASE
1. An unparsable answer is its OWN CLASS, not a dropped row. Previously a presentation whose
   answer could not be parsed was discarded before the consistency test, so an item answered
   "A, A, <unparsable>" counted as fully consistent and EAS was inflated. It is now a
   distinct category: a letter -> unparsable transition counts as a flip.
   `EAS_dropna` keeps the old permissive definition so the sensitivity is visible; report
   `EAS_strict`.
2. An item whose answer is unparsable under EVERY ordering agrees with itself trivially and
   is NOT credited as evidence-consistent; it is reported as `all_unparsed_rate`.
3. The text-only control (`txt`) is excluded from the permutation set, along with the
   order-invariant reference (`circular`). EAS is a statement about ORDERINGS only.

Run:
  python -m analysis.eas_report --results results_final --out analysis/out_a2_final
"""
from __future__ import annotations

import argparse
import json
import os

try:                                    # normal package import
    from analysis.reanalyse_a2 import load, analyse_cell, rank_stability, UNPARSED
except ImportError:                     # running the file directly from analysis/
    from reanalyse_a2 import load, analyse_cell, rank_stability, UNPARSED


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_final")
    ap.add_argument("--out", default="analysis/out_a2_final")
    ap.add_argument("--json-name", default="eas_report.json")
    a = ap.parse_args()

    data, anomalies = load(a.results)
    if not data:
        print(f"no A2 item files under {a.results} - nothing to report.")
        return
    if anomalies:
        print("=== DATA ANOMALIES (counted, not hidden) ===")
        for k, v in anomalies.most_common():
            print(f"  {k}: {v}")
        print()

    report = {}
    for (model, dataset), items in sorted(data.items()):
        r = analyse_cell(items)
        if r["n_items"]:
            report[f"{model}|{dataset}"] = r
    ranks = rank_stability(report)

    os.makedirs(a.out, exist_ok=True)
    outp = os.path.join(a.out, a.json_name)
    json.dump({"per_cell": report, "rank_stability": ranks,
               "anomalies": dict(anomalies),
               "unparsed_category": UNPARSED}, open(outp, "w"), indent=2)

    for ds in sorted({k.split("|")[1] for k in report}):
        print(f"\n=== {ds} ===")
        print(f"{'model':15s} {'EASstrict':>9s} {'EASdropna':>9s} {'prior%':>7s} "
              f"{'unparsed%':>9s} {'allunp%':>8s} {'perm0':>7s} {'circ':>7s} "
              f"{'gap':>7s} {'txt':>7s} {'txt/p0':>7s}")
        rows = [(k, v) for k, v in report.items() if k.split("|")[1] == ds]
        for key, r in sorted(rows, key=lambda x: -x[1]["perm0_acc"]):
            print(f"{key.split('|')[0]:15s} {r['EAS_strict']:9.3f} {r['EAS_dropna']:9.3f} "
                  f"{100*r['prior_driven']:7.1f} {100*r['unparsed_rate']:9.3f} "
                  f"{100*r['all_unparsed_rate']:8.3f} {r['perm0_acc']:7.4f} "
                  f"{r['circular_acc']:7.4f} {r['circular_gap']:+7.4f} "
                  f"{r['control_txt_acc']:7.4f} {r['control_txt_frac_of_perm0']:7.3f}")
        rs = ranks[ds]
        print(f"  ranking over {rs['n_permutation_judges']} PERMUTATION judges: "
              f"{rs['distinct_top1']} distinct top-1 {rs['top1_models']}, "
              f"tau mean={rs['mean_kendall_tau']:.3f} min={rs['min_kendall_tau']:.3f}")
    print(f"\nwrote {outp}")


if __name__ == "__main__":
    main()
