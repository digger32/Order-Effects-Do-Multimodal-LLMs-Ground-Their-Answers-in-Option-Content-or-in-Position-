#!/usr/bin/env python3
"""Unit-test the A2 review-proofing gate.

A synthetic CLEAN run must pass (exit 0); every synthetic DIRTY run must fail (exit 1).
The G1 cases encode the incident this release fixes: a run whose provenance is perfect but
whose omnibus was computed over a condition set that includes the text-only control.

Run: python gate/test_gate_a2.py
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

GATE = Path(__file__).parent / "review_gate.py"
CFG = Path(__file__).parent / "gate_config_a2.yaml"
DSETS = ["mmmu_val", "mmbench_dev", "seedbench"]
HASH = "promptset_sha256_deadbeefcafe"
PERMS = ["perm0"] + [f"perm_rand_{i}" for i in range(8)]


def _stats(outdir, conditions_used=None, omit_conditions=False):
    (outdir / "stats").mkdir(parents=True, exist_ok=True)
    used = PERMS if conditions_used is None else conditions_used
    omni = {}
    for ds in DSETS:
        rec = {"friedman_p": 1e-9}
        if not omit_conditions:
            rec["conditions_used"] = used
        omni[ds] = rec
    (outdir / "stats" / "omnibus.json").write_text(json.dumps(omni))
    (outdir / "stats" / "posthoc.json").write_text(json.dumps({"cd": 2.8}))


def build(outdir, *, no_resume=True, skip=False, fail=False, carry=False,
          stats=True, prompt_hash=HASH, mixed_hash=False,
          conditions_used=None, omit_conditions=False):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    run_started = "2026-07-20T00:00:00+00:00"
    (outdir / "run_meta.json").write_text(json.dumps(
        {"no_resume": no_resume, "run_started": run_started}))
    manifest = []
    for i, ds in enumerate(DSETS):
        for seed in (0, 1, 2):
            unit = f"a2__gemma3_12b__{ds}__perm0__seed{seed}"
            started = run_started
            if carry and i == 0 and seed == 0:
                started = "2026-07-19T00:00:00+00:00"
            status = "ok"
            if skip and i == 0 and seed == 0:
                status = "skip"
            if fail and i == 0 and seed == 0:
                status = "fail"
            manifest.append({"unit": unit, "dataset": ds, "started": started,
                             "status": status, "prompt_set_hash": prompt_hash})
            h = "other_hash" if (mixed_hash and i == 0 and seed == 0) else prompt_hash
            (outdir / f"{unit}.json").write_text(json.dumps(
                {"unit": unit, "dataset": ds, "prompt_set_hash": h,
                 "metrics": {"acc": 0.8}}))
    (outdir / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in manifest))
    if stats:
        _stats(outdir, conditions_used, omit_conditions)


def build_chunked(outdir, *, undeclared_chunk=False):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    starts = {"mmmu_val": "2026-07-20T00:00:00+00:00",
              "mmbench_dev": "2026-07-21T00:00:00+00:00",
              "seedbench": "2026-07-23T00:00:00+00:00"}
    declared = list(starts.values())
    if undeclared_chunk:
        declared = declared[:2]
    manifest = []
    for ds, st in starts.items():
        for seed in (0, 1, 2):
            unit = f"a2__gemma3_12b__{ds}__perm0__seed{seed}"
            manifest.append({"unit": unit, "dataset": ds, "started": st,
                             "status": "ok", "prompt_set_hash": HASH})
            (outdir / f"{unit}.json").write_text(json.dumps(
                {"unit": unit, "dataset": ds, "prompt_set_hash": HASH,
                 "metrics": {"acc": 0.8}}))
    (outdir / "run_meta.json").write_text(json.dumps(
        {"no_resume": True, "chunked": True, "chunk_starts": declared,
         "run_started": declared[0], "prompt_set_hash": HASH}))
    (outdir / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in manifest))
    _stats(outdir)


def run_gate(outdir):
    p = subprocess.run([sys.executable, str(GATE), str(outdir), "--config", str(CFG)],
                       capture_output=True, text=True)
    return p.returncode, p.stdout


def main():
    cases = [
        ("CLEAN (expect PASS/0)", build, dict(), 0),
        ("DIRTY resume-on", build, dict(no_resume=False), 1),
        ("DIRTY skipped-unit", build, dict(skip=True), 1),
        ("DIRTY failed-unit", build, dict(fail=True), 1),
        ("DIRTY carry-over", build, dict(carry=True), 1),
        ("DIRTY missing-stats", build, dict(stats=False), 1),
        ("DIRTY prompt-drift", build, dict(mixed_hash=True), 1),
        # --- G1: the contamination incident ---
        ("DIRTY control-in-omnibus", build, dict(conditions_used=PERMS + ["txt"]), 1),
        ("DIRTY reference-in-omnibus", build, dict(conditions_used=PERMS + ["circular"]), 1),
        ("DIRTY conditions-undeclared", build, dict(omit_conditions=True), 1),
        ("DIRTY no-permutation-used", build, dict(conditions_used=["txt"]), 1),
        # --- chunked provenance ---
        ("CHUNKED declared (expect PASS/0)", build_chunked, dict(), 0),
        ("CHUNKED undeclared", build_chunked, dict(undeclared_chunk=True), 1),
    ]
    allok = True
    for name, builder, kw, expect in cases:
        with tempfile.TemporaryDirectory() as d:
            builder(d, **kw)
            rc, out = run_gate(d)
        ok = (rc == expect)
        allok &= ok
        print(f"[{'OK' if ok else 'XX'}] {name:38s} rc={rc} (want {expect})")
    print("=" * 60)
    print("ALL GATE TESTS PASSED" if allok else "GATE TESTS FAILED")
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    main()
