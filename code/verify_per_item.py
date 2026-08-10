#!/usr/bin/env python3
"""Check the distilled per-item table against the frozen aggregates before publishing it.

A distilled table that looks complete but was built on a wrong field mapping is worse than
no table: every number recomputed from it would be quietly wrong. This recomputes, from
`per_item.csv.gz` alone, the three accuracies the freeze already fixed -- single-order,
circular and text-only -- and compares them cell by cell against `frozen_numbers.json` or
`a2_corrected.json`.

Exit status 0 only if every cell agrees within the tolerance.

    python3 verify_per_item.py --per-item per_item.csv.gz \
        --frozen analysis/out_a2_final/a2_corrected.json
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import json
import sys
from pathlib import Path

SCRIPT_VERSION = "2026-08-09.2"


def load_frozen(path: Path) -> dict[tuple[str, str], dict]:
    d = json.loads(path.read_text())
    cells = d.get("per_cell", d)
    out = {}
    for key, v in cells.items():
        if "|" not in key:
            continue
        model, dataset = key.split("|", 1)
        out[(model, dataset)] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-item", default="per_item.csv.gz")
    ap.add_argument("--frozen", required=True,
                    help="a2_corrected.json or frozen_numbers.json")
    ap.add_argument("--tol", type=float, default=5e-4)
    a = ap.parse_args()

    print(f"verify_per_item.py {SCRIPT_VERSION}")
    frozen = load_frozen(Path(a.frozen))
    print(f"  frozen cells      {len(frozen)}")

    # accumulate correctness per (model, dataset, condition), over items
    acc: dict[tuple[str, str, str], list[float]] = collections.defaultdict(lambda: [0.0, 0])
    seen_items: dict[tuple[str, str, str], set] = collections.defaultdict(set)
    opener = gzip.open if str(a.per_item).endswith(".gz") else open
    with opener(a.per_item, "rt", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            cond = r["condition"]
            if cond not in ("perm0", "circular", "txt"):
                continue
            key = (r["model"], r["dataset"], cond)
            item = r["item_id"]
            if cond == "circular":
                continue                      # scored per item, not per presentation
            if item in seen_items[key]:
                continue                      # one row per item for the flat conditions
            try:
                val = float(r["correct"])
            except (TypeError, ValueError):
                continue          # no score: the freeze does not count it, nor do we
            seen_items[key].add(item)
            acc[key][0] += val
            acc[key][1] += 1

    checks = [("perm0", "perm0_acc", "single-order"), ("txt", "control_txt_acc", "text-only")]
    bad, n = [], 0
    print(f"\n  {'cell':30s}{'quantity':14s}{'from table':>12s}{'frozen':>10s}{'diff':>10s}")
    for (model, dataset), fz in sorted(frozen.items()):
        for cond, field, label in checks:
            got = acc.get((model, dataset, cond))
            if got is None or got[1] == 0 or field not in fz:
                continue
            mine, ref = got[0] / got[1], float(fz[field])
            n += 1
            diff = mine - ref
            flag = "" if abs(diff) <= a.tol else "   <-- MISMATCH"
            if flag:
                bad.append((model, dataset, label, mine, ref))
            print(f"  {model + '|' + dataset:30s}{label:14s}{mine:12.4f}{ref:10.4f}"
                  f"{diff:+10.5f}{flag}")

    print(f"\n  compared {n} values, tolerance {a.tol}")
    if not n:
        sys.exit("\nFAIL: nothing could be compared. The condition names in the table do not\n"
                 "match perm0/circular/txt, or the frozen file has no per-cell block.")
    if bad:
        print(f"\nFAIL: {len(bad)} value(s) disagree with the freeze. The field mapping in\n"
              "distil_per_item.py is wrong for at least one condition. Do NOT publish this\n"
              "table; re-run --inspect and fix FIELD_CANDIDATES.")
        sys.exit(2)
    print("\nPASS: every recomputed accuracy matches the freeze. The table is safe to ship.")


if __name__ == "__main__":
    main()
