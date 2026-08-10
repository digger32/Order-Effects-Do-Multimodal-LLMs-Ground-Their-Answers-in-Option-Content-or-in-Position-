# Order Effects: Do Multimodal LLMs Ground Their Answers in Option Content or in Position?

Code, frozen results and per-item outputs for the BEAM workshop paper at ECCV 2026.

Everything here reproduces the numbers in the paper from recorded run outputs. No GPU is
needed to re-derive any figure or table; a GPU is needed only to re-run the models.

## What is here

```
code/runner/        the evaluation itself: prompts, permutations, scoring, shard merging
code/harness/       model adapters and answer parsing, including the unparsable-answer rule
code/analysis/      the analysis, including the evidence-alignment score and the statistics
code/gate/          the review-proofing gate, including check G1
code/configs/       the run configuration, with the frozen prompt set
code/data/          the dataset loaders, including the fixed selection seed for SEED-Bench
code/scripts/       data checks, model fetching, smoke test
results_frozen/     the frozen aggregates behind every number in the paper
results_frozen/per_item.csv.gz   one row per presentation of every item (see below)
raw_items/          the raw per-item JSONL, packed per benchmark
docs/               RESULTS_LOCKED.md, the frozen numbers with their provenance
supplement/         tables and figures that did not fit the 14-page limit
paper/              the two asset-attribution tables used in the paper
MANIFEST.json       a SHA-256 for every file, and what was deliberately excluded
```

Verify the tree against its own manifest:

```bash
python3 - <<'EOF'
import json, hashlib, os
m = json.load(open("MANIFEST.json"))
bad = [f["path"] for f in m["files"]
       if not os.path.exists(f["path"])
       or hashlib.sha256(open(f["path"], 'rb').read()).hexdigest() != f["sha256"]]
print("files:", m["n_files"], "| failures:", bad or "none")
EOF
cd raw_items && sha256sum -c SHA256SUMS
```

## Why the analysis carries condition roles

The analysis declares three kinds of condition and keeps them apart in code: permutations
(`perm0`, `perm_rand_*`), an order-invariant reference (`circular`) and a control (`txt`).
Gate check **G1** fails a run if a reference or control condition enters the order-sensitivity
statistics. This machinery exists because an earlier version of the analysis declared the
text-only control alongside the permutations, and every routine that iterated conditions
counted it as one. The runs were correct; the grouping was not. The published numbers are from
the corrected analysis.

## Item counts on MMMU

The MMMU loader yields 847 multiple-choice items, of which 843 are scored in every unit. Four
items fail before scoring, deterministically and identically for every model and every
condition, including the text-only control that loads no image. The worker records a row for
each failed attempt carrying an `error` field; the analysis drops those rows, and so does
`per_item.csv.gz`. A raw MMMU file therefore has four more lines than the item count reported
in the paper. MMBench and SEED-Bench have no such rows.

## `results_frozen/per_item.csv.gz`

One row per presentation of every item, for every model and benchmark.

| column | meaning |
|---|---|
| `model` | short model name, resolved to a checkpoint and revision in the paper's asset table |
| `dataset` | `mmmu_val`, `mmbench_dev` or `seedbench` |
| `condition` | `perm0`, `perm_rand_0..7`, `circular` or `txt` |
| `seed` | permutation seed; only `perm_rand_*` varies with it |
| `presentation` | index of the presentation within the condition; the rotation `shift` for `circular`, otherwise 0 |
| `item_id` | benchmark item identifier |
| `selected` | index of the chosen option **in the item's original option order** |
| `correct` | 1.0 if the chosen option is the gold option, else 0.0 |

`selected` is recorded in the item's own indexing rather than as a displayed letter, which is
what makes selections comparable across orderings. The evidence-alignment score is the
fraction of items whose `selected` never changes across all 25 permutation presentations.

### Recomputing EAS from this table

Accuracies recompute exactly. EAS on MMMU will come out about 0.002 higher than the published
figure, because the published value counts all 847 MMMU item ids while this table carries only
the 843 that were scored: the four items above are treated by the analysis as never credited,
and are omitted here. MMBench and SEED-Bench reproduce exactly. The paper states this in a
footnote to the experimental setup.

### Two columns that are deliberately absent

The raw run records two further fields per presentation: `pred`, the displayed letter the
model returned, and `gt`/`gt_orig`, the gold option. Neither is carried in the distilled table,
because both are recoverable and carrying them would duplicate data already published here.

**Recovering the gold option (`gt_orig`).** It is a property of the benchmark item, constant
across every condition and presentation, and it is in the benchmark's own answer key. Either
read it from the raw archive:

```python
import json, tarfile, csv, gzip

gold = {}
with tarfile.open("raw_items/a2_items_mmbench_dev.tar.gz") as tf:
    for m in tf.getmembers():
        if not m.name.endswith(".items.jsonl"):
            continue
        for line in tf.extractfile(m).read().decode().splitlines():
            if line.strip():
                r = json.loads(line)
                if "gt_orig" in r:
                    gold[r["id"]] = r["gt_orig"]      # same for every condition

with gzip.open("results_frozen/per_item.csv.gz", "rt") as fh:
    for row in csv.DictReader(fh):
        row["gold"] = gold.get(row["item_id"])
```

or take it from the benchmark itself with the released loader in `code/data/datasets.py`,
which is the route that does not depend on this release at all.

**Recovering the displayed letter (`pred`).** Unlike the gold option this is a property of the
presentation, not of the item: the same `selected` appears under different letters in
different orderings. It is recorded verbatim in the raw archive, in the same record as
`chosen_orig`:

```python
import json, tarfile

letters = {}
with tarfile.open("raw_items/a2_items_mmbench_dev.tar.gz") as tf:
    for m in tf.getmembers():
        if not m.name.endswith(".items.jsonl"):
            continue
        # a2__<model>__<dataset>__<condition>__seed<N>.items.jsonl
        _, model, dataset, condition_seed = m.name.split("/")[-1].split("__", 3)
        condition, seed = condition_seed.replace(".items.jsonl", "").split("__seed")
        for line in tf.extractfile(m).read().decode().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if "error" in r:
                continue
            rots = r.get("rotations")
            if rots:                                   # circular: one entry per rotation
                for j, k in enumerate(rots):
                    letters[(model, dataset, condition, seed,
                             k.get("shift", j), r["id"])] = k["pred"]
            else:                                      # flat conditions
                letters[(model, dataset, condition, seed, 0, r["id"])] = r["pred"]
```

The key is exactly `(model, dataset, condition, seed, presentation, item_id)`, which is the
first six columns of the distilled table, so the join is direct.

If you would rather have both columns in the table itself, regenerate it with
`python3 code/distil_per_item.py --run-dir <run> --out per_item.csv.gz --full`.

### Checking the table before trusting it

```bash
python3 code/verify_per_item.py --per-item results_frozen/per_item.csv.gz \
    --frozen results_frozen/a2_corrected.json
```

This recomputes single-order and text-only accuracy for every model and benchmark from the
table alone and compares them against the frozen values. It exits non-zero on any
disagreement.

## `raw_items/`

The unreduced per-item JSONL from the merged run, packed per benchmark, with `SHA256SUMS` and
`CONTENTS.txt`: 567 files, 304.3 MB raw, 15.0 MB packed. These carry the prompts and raw
generations as well as the parsed answers. Only the merged run is included; the per-chunk and
pilot directories held the same units again and are not part of the release.

## `supplement/`

Material that did not fit the paper's 14-page limit. The workshop organisers permit it in the
public release; it is not part of the archival proceedings, and the paper does not rely on it
for any claim. It holds the setup table, a compact results table, the ranking-stability table,
the single-order against circular figure, the critical-difference diagrams, and the
unrestricted MMMU per-position values.

## Reproducing the paper's numbers

```bash
python3 code/analysis/reanalyse_a2.py     # per-cell aggregates from the recorded outputs
python3 code/gate/review_gate.py          # the review-proofing gate, checks A1/B1/E1/F1/G1
```

Compare the result against `docs/RESULTS_LOCKED.md`, which states what every number should be
and where it came from.

## Citation

Kurashkin, S.O., Tynchenko, V., Borodulin, A., Nelyub, V., Kukartsev, V. *Order Effects: Do
Multimodal LLMs Ground Their Answers in Option Content or in Position?* BEAM workshop, ECCV
2026.

## Licence

MIT.
