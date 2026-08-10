#!/usr/bin/env python3
"""Distil the per-unit `*.items.jsonl` files into one compact per-item table.

WHY. The raw per-item files on the run machine are around 2.5 MB each and there are
hundreds of them in the merged run: too large for a git repository, and most of their bulk
is prompt text and raw generations that a reanalysis does not need. What answers the
meta-review's item-level question is much smaller: for every item, under every presentation,
which option the model selected and whether it was right.

WHAT IT PRODUCES. One gzipped CSV, `per_item.csv.gz`, with a row per (model, dataset,
condition, seed, item) and the few columns a reanalysis needs. Expect it to be one to two
orders of magnitude smaller than the raw files, small enough to publish beside the code.

FIRST RUN IT WITH --inspect. The field names in the JSONL are whatever the runner wrote; this
script guesses them from a list of common spellings and REFUSES to guess when it cannot map a
required field, printing the record instead. Nothing is invented.

    python3 distil_per_item.py --run-dir results_final --inspect
    python3 distil_per_item.py --run-dir results_final --out per_item.csv.gz
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import sys
from pathlib import Path

SCRIPT_VERSION = "2026-08-09.4"   # bump on every change; printed at run time

# uid pattern written by the runner: a2__<model>__<dataset>__<condition>__seed<N>
UID_RX = re.compile(r"^a2__(?P<model>.+?)__(?P<dataset>.+?)__(?P<condition>.+?)__seed(?P<seed>\d+)")

# Candidate spellings, in priority order. Add to these rather than renaming your data.
FIELD_CANDIDATES = {
    "item_id":   ["item_id", "id", "qid", "question_id", "index", "idx", "uid"],
    "selected":  ["chosen_orig", "pred_original_index", "selected_original", "orig_index",
                  "pred_orig", "selected_index", "pred_index", "answer_index"],
    "selected_letter": ["pred", "pred_letter", "prediction", "answer", "output_letter",
                        "parsed", "parsed_answer"],
    "gold":      ["gt_orig", "gold", "gold_index", "label", "gt", "target",
                  "gold_original_index"],
    "correct":   ["correct", "is_correct", "score", "hit", "em"],
}

# `selected` is REQUIRED, not merely useful. Correctness alone cannot reproduce the
# evidence-alignment score, and it cannot answer the item-level question the meta-review
# raised: both need to know WHICH option was chosen. A table without it looks complete and
# is not, which is worse than no table.
# The worker appends a row for EVERY attempt, including failures: `{"id": ..., "error": ...}`.
# Those rows carry no score and the frozen analysis drops them (`analysis/load.py`: "'error'
# rows are dropped"), which is why n_total is smaller than the number of lines in the file.
# Keeping them would inflate every denominator, and only on the benchmark that has them.
ERROR_KEY = "error"

REQUIRED = ["item_id", "selected"]

# Shipped by default: the two fields that cannot be reconstructed from anything smaller.
CORE = ["selected", "correct"]
# Shipped only with --full. Both are verbatim in the raw archive, and `gold` is also in the
# benchmark's own answer key, so carrying them here would duplicate data for no new
# information. The release README says how to put them back.
EXTRA = ["selected_letter", "gold"]
USEFUL = CORE + EXTRA

# The runner nests one record per presentation inside the item record (circular rotations,
# and whatever the permutation conditions write). Rows are emitted per presentation.
NESTED_CANDIDATES = ["rotations", "presentations", "orderings", "perms", "trials", "shots"]
SHIFT_CANDIDATES = ["shift", "rotation", "perm", "order", "k", "i"]


def map_fields(sample: dict) -> dict[str, str | None]:
    lower = {k.lower(): k for k in sample}
    return {want: next((lower[c] for c in cands if c in lower), None)
            for want, cands in FIELD_CANDIDATES.items()}


def find_nested(sample: dict) -> tuple[str | None, dict]:
    """A field holding a list of per-presentation dicts, and one of those dicts."""
    for name in NESTED_CANDIDATES:
        v = sample.get(name)
        if isinstance(v, list) and v and isinstance(v[0], dict):
            return name, v[0]
    for name, v in sample.items():          # fall back to any list-of-dicts
        if isinstance(v, list) and v and isinstance(v[0], dict):
            return name, v[0]
    return None, {}


def merged_mapping(sample: dict) -> tuple[dict[str, str | None], str | None,
                                          dict[str, str | None], str | None]:
    """Map at the top level, then inside the nested records, preferring the nested one
    for the prediction fields, because that is where a per-presentation answer lives."""
    top = map_fields(sample)
    nest_name, nest_sample = find_nested(sample)
    nest = map_fields(nest_sample) if nest_name else {k: None for k in FIELD_CANDIDATES}
    shift = None
    if nest_name:
        low = {k.lower(): k for k in nest_sample}
        shift = next((low[c] for c in SHIFT_CANDIDATES if c in low), None)
    return top, nest_name, nest, shift


def parse_uid(path: Path) -> dict[str, str]:
    m = UID_RX.match(path.name)
    if not m:
        return {"model": "", "dataset": "", "condition": "", "seed": ""}
    return m.groupdict()


def first_record(path: Path) -> dict | None:
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    return None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True,
                    help="the MERGED run directory only, not a chunk or pilot directory")
    ap.add_argument("--pattern", default="*.items.jsonl")
    ap.add_argument("--out", default="per_item.csv.gz")
    ap.add_argument("--inspect", action="store_true",
                    help="survey every schema and the field mapping, write nothing")
    ap.add_argument("--full", action="store_true",
                    help="also write selected_letter and gold; both are recoverable, so "
                         "the default omits them")
    a = ap.parse_args()

    run = Path(a.run_dir)
    files = sorted(run.glob(a.pattern))
    print(f"distil_per_item.py {SCRIPT_VERSION}")
    print(f"  run dir  {run.resolve()}")
    print(f"  files    {len(files)} matching {a.pattern}")
    if not files:
        sys.exit("no files matched; check --run-dir and --pattern")
    total_in = sum(f.stat().st_size for f in files)
    print(f"  raw size {total_in/1e6:.1f} MB")

    # Survey several files, not one: the conditions do not share a schema.
    by_shape: dict[tuple, list[Path]] = {}
    for f in files:
        r = first_record(f)
        if r is None or ERROR_KEY in r:
            continue
        by_shape.setdefault(tuple(sorted(r.keys())), []).append(f)
    print(f"  schemas  {len(by_shape)} distinct record shapes across the run")

    for shape, group in sorted(by_shape.items(), key=lambda kv: -len(kv[1])):
        rep = first_record(group[0])
        top, nest_name, nest, shift = merged_mapping(rep)
        print(f"\n  --- {len(group)} files, e.g. {group[0].name}")
        for k, v in rep.items():
            shown = str(v)
            shown = shown[:64] + "..." if len(shown) > 64 else shown
            print(f"      {k:22s} {type(v).__name__:6s} {shown}")
        if nest_name:
            print(f"      nested list: {nest_name!r}"
                  + (f", presentation index {shift!r}" if shift else ""))
        for want in FIELD_CANDIDATES:
            src = ("nested." + nest[want]) if nest.get(want) else \
                  (top[want] if top.get(want) else None)
            print(f"      {'OK ' if src else '-- '}{want:16s} -> {src or 'not found'}")

    # A schema that cannot yield the selection is a hard stop for the whole run.
    unusable = []
    for shape, group in by_shape.items():
        rep = first_record(group[0])
        top, nest_name, nest, shift = merged_mapping(rep)
        for req in REQUIRED:
            if not (nest.get(req) or top.get(req)):
                unusable.append((group[0].name, req))
                break
    if unusable:
        print(f"\nREFUSED: {len(unusable)} schema(s) do not expose a required field.")
        for name, req in unusable[:5]:
            print(f"  {name}: no {req!r}")
        print("Add the real field name to FIELD_CANDIDATES and re-run --inspect.")
        print("Correctness alone cannot reproduce the evidence-alignment score, so a table")
        print("without the selection would look complete and answer nothing.")
        sys.exit(2)
    if a.inspect:
        print("\n--inspect: nothing written.")
        return

    fields = USEFUL if a.full else CORE
    cols = ["model", "dataset", "condition", "seed", "presentation", "item_id"] + fields
    n_rows = n_err = 0
    with gzip.open(a.out, "wt", newline="", encoding="utf-8") as gz:
        w = csv.writer(gz)
        w.writerow(cols)
        for i, f in enumerate(files, 1):
            meta = parse_uid(f)
            rep = first_record(f)
            if rep is None:
                continue
            top, nest_name, nest, shift = merged_mapping(rep)
            base = [meta["model"], meta["dataset"], meta["condition"], meta["seed"]]
            with f.open(encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if ERROR_KEY in r:
                        n_err += 1
                        continue
                    iid = r.get(top["item_id"]) if top["item_id"] else None
                    kids = r.get(nest_name) if nest_name else None
                    if isinstance(kids, list) and kids:
                        for j, kid in enumerate(kids):
                            vals = [(kid.get(nest[u]) if nest.get(u)
                                     else (r.get(top[u]) if top.get(u) else None))
                                    for u in fields]
                            w.writerow(base + [kid.get(shift, j) if shift else j, iid] + vals)
                            n_rows += 1
                    else:
                        vals = [r.get(top[u]) if top.get(u) else None for u in fields]
                        w.writerow(base + [0, iid] + vals)
                        n_rows += 1
            if i % 50 == 0 or i == len(files):
                print(f"    {i}/{len(files)} files, {n_rows} rows", flush=True)

    out_size = Path(a.out).stat().st_size
    print(f"\nwrote {a.out}: {n_rows} rows, {out_size/1e6:.1f} MB "
          f"({total_in/max(out_size,1):.0f}x smaller than the raw files)")
    print("Columns:", ", ".join(cols))
    print(f"dropped {n_err} error row(s), matching what the frozen analysis drops")
    print("\nNow VERIFY before publishing: recompute one cell's single-order accuracy from")
    print("this table and check it against RESULTS_LOCKED.md. If it differs, the field")
    print("mapping is wrong and the file must not ship.")


if __name__ == "__main__":
    main()
