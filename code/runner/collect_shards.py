#!/usr/bin/env python
"""Collect several CHUNKED final-pass directories into one run the gate can certify.

Why this exists: on a shared box an 8-day monolithic `--no-resume` pass is not survivable —
one preemption for a journal revision destroys it. So the final pass is cut into chunks
(by dataset, or by dataset x model), each run with `--no-resume` into its OWN fresh
directory. Each chunk is therefore individually clean; this tool merges them and proves the
merge is still ONE clean pass.

It does NOT weaken A1. The intent of A1 is that no stale output from a different code or
prompt version leaks into the reported numbers. That is enforced here, per chunk:
  * every chunk declares no_resume=true               (no chunk reused earlier outputs)
  * every chunk carries the SAME prompt_set_hash      (no silent prompt edit between chunks)
  * no chunk skipped a unit
  * no unit appears in two chunks with different content  (disjoint chunks)
The merged run_meta records `chunk_starts`, and the gate accepts a unit whose `started`
matches any declared chunk start. Nothing is taken on trust: a chunk that fails any check
aborts the collect with a non-zero exit.

Run:
  python -m runner.collect_shards --out results_final results_final_mmmu results_final_mmb ...
"""
from __future__ import annotations
import argparse, json, os, shutil, sys
from pathlib import Path


def _read_meta(d: Path) -> dict:
    p = d / "run_meta.json"
    if not p.exists():
        sys.exit(f"[collect] {d}: run_meta.json missing — not a completed chunk")
    return json.loads(p.read_text())


def _read_manifest(d: Path) -> list[dict]:
    p = d / "manifest.jsonl"
    if not p.exists():
        sys.exit(f"[collect] {d}: manifest.jsonl missing")
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("chunks", nargs="+", help="chunk result directories")
    ap.add_argument("--out", required=True, help="merged output directory (created)")
    a = ap.parse_args()

    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"[collect] {out} exists and is not empty — use a fresh directory")
    out.mkdir(parents=True, exist_ok=True)

    metas, manifest, hashes, starts, seen = [], [], set(), [], {}
    for c in a.chunks:
        d = Path(c)
        meta = _read_meta(d)
        if not meta.get("no_resume", False):
            sys.exit(f"[collect] {d}: chunk ran WITHOUT --no-resume — cannot certify")
        h = meta.get("prompt_set_hash")
        if not h:
            sys.exit(f"[collect] {d}: no prompt_set_hash in run_meta — cannot certify")
        hashes.add(h)
        rows = _read_manifest(d)
        bad = [r for r in rows if r.get("status") != "ok"]
        if bad:
            sys.exit(f"[collect] {d}: {len(bad)} unit(s) not ok "
                     f"(e.g. {bad[0].get('status')}) - chunk incomplete, re-run it")
        for r in rows:
            u = r["unit"]
            if u in seen:
                sys.exit(f"[collect] unit {u} appears in both {seen[u]} and {d} — "
                         f"chunks must be disjoint")
            seen[u] = str(d)
        metas.append(meta); manifest += rows
        starts.append(meta["run_started"])

    if len(hashes) > 1:
        sys.exit(f"[collect] chunks disagree on prompt_set_hash ({len(hashes)} distinct) — "
                 f"the prompt changed between chunks; the pass is NOT clean")

    for c in a.chunks:                       # copy payload
        for f in Path(c).iterdir():
            if f.name in ("run_meta.json", "manifest.jsonl"):
                continue
            if f.is_dir():
                shutil.copytree(f, out / f.name, dirs_exist_ok=True)
            else:
                shutil.copy2(f, out / f.name)

    (out / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in manifest) + "\n")
    merged = dict(metas[0])
    merged.update({"chunked": True, "chunk_starts": sorted(set(starts)),
                   "chunk_dirs": [str(Path(c)) for c in a.chunks],
                   "n_units": len(manifest), "no_resume": True,
                   "prompt_set_hash": list(hashes)[0],
                   "datasets": sorted({r["dataset"] for r in manifest if "dataset" in r})})
    json.dump(merged, open(out / "run_meta.json", "w"), indent=2)
    print(f"[collect] merged {len(a.chunks)} chunks -> {out}: {len(manifest)} units, "
          f"{len(set(starts))} chunk start(s), one prompt hash. Now run the gate.")


if __name__ == "__main__":
    main()
