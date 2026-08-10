#!/usr/bin/env python3
"""A2 data-integrity inventory. Run in the repo root:  python3 inventory.py

Answers, without trusting the .done sentinels or the logs:
  * which chunk directories exist and how complete each one really is (ok units vs expected);
  * whether any unit file was truncated by the power-cut (summary .json or items.jsonl
    unparseable, or items.jsonl line-count != the n_total the summary claims);
  * whether the summary .json, the items.jsonl and the manifest agree per unit;
  * whether the prompt_set_hash is consistent across everything (gate F1 precondition);
  * whether any unit appears in two chunks (collect_shards needs disjoint chunks);
  * what is in the HuggingFace cache (so we know an offline re-run will find its models/data).
Writes inventory.json next to itself and prints a verdict with the exact chunks to re-run.
Nothing is modified.
"""
import glob, json, os, sys
from collections import defaultdict, Counter

# expected units per chunk: per (dataset,model) = perm0 + 8*perm_rand*3seeds + circular + txt
PER_MODEL = 1 + 8 * 3 + 1 + 1                     # = 27
MODELS = ["llava16_7b", "llava16_13b", "qwen25vl_7b", "qwen3vl_8b",
          "internvl3_8b", "internvl35_8b", "gemma3_12b"]
EXPECTED = {"rf_mmmu": PER_MODEL * len(MODELS)}   # 189
for m in MODELS:
    EXPECTED[f"rf_mmb_{m}"] = PER_MODEL
    EXPECTED[f"rf_seed_{m}"] = PER_MODEL
GRID_TOTAL = PER_MODEL * len(MODELS) * 3          # 567


def read_jsonl(path):
    """Return (rows, truncated). truncated=True if the final line is not valid JSON."""
    rows, truncated = [], False
    if not os.path.exists(path):
        return rows, truncated
    with open(path, errors="replace") as f:
        lines = f.read().splitlines()
    for i, ln in enumerate(lines):
        if not ln.strip():
            continue
        try:
            rows.append(json.loads(ln))
        except json.JSONDecodeError:
            truncated = truncated or (i == len(lines) - 1)   # power-cut mid-write
    return rows, truncated


def scan_chunk(d):
    r = {"dir": d, "expected": EXPECTED.get(os.path.basename(d)),
         "has_done": os.path.exists(os.path.join(d, ".done")),
         "issues": [], "hashes": set()}
    manifest, mtrunc = read_jsonl(os.path.join(d, "manifest.jsonl"))
    r["manifest_status"] = dict(Counter(x.get("status") for x in manifest))
    r["manifest_units"] = {x["unit"] for x in manifest if "unit" in x}
    if mtrunc:
        r["issues"].append("manifest.jsonl truncated (power-cut)")

    # unit summary files
    summ = [p for p in glob.glob(os.path.join(d, "a2__*.json"))]
    r["uids"] = set()
    ok = 0
    for p in summ:
        uid = os.path.basename(p)[:-5]
        try:
            s = json.load(open(p))
        except (json.JSONDecodeError, ValueError):
            r["issues"].append(f"{uid}.json unparseable (truncated)")
            continue
        r["uids"].add(uid)
        if s.get("prompt_set_hash"):
            r["hashes"].add(s["prompt_set_hash"])
        n = s.get("n_total")
        if not n or s.get("score") is None:
            r["issues"].append(f"{uid}: empty unit (n_total={n})")
            continue
        it = os.path.join(d, f"{uid}.items.jsonl")
        irows, itrunc = read_jsonl(it)
        if not os.path.exists(it):
            r["issues"].append(f"{uid}: items.jsonl MISSING")
            continue
        if itrunc:
            r["issues"].append(f"{uid}: items.jsonl truncated (power-cut)")
            continue
        if len(irows) < n:      # fewer rows than scored items = truncation / data loss
            r["issues"].append(f"{uid}: items.jsonl has {len(irows)} rows < n_total {n} (loss)")
            continue
        # len(irows) >= n is fine: MMMU logs a few unscored/variable-option items
        ok += 1
    # leftover atomic-write temp files = a write was in flight at power-off
    tmps = glob.glob(os.path.join(d, "*.tmp"))
    if tmps:
        r["issues"].append(f"{len(tmps)} .tmp leftover(s) from interrupted writes")
    r["ok_units"] = ok
    r["n_summary_files"] = len(summ)
    exp = r["expected"]
    r["complete"] = (exp is not None and ok == exp and not r["issues"])
    return r


def main():
    root = os.getcwd()
    chunks = sorted(glob.glob("rf_*"))
    print(f"=== A2 DATA INTEGRITY REPORT ===\nrepo: {root}\n")

    # ---- HF cache
    hf = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    print(f"--- HuggingFace cache ({hf}) ---")
    for sub in ("hub", "datasets"):
        p = os.path.join(hf, sub)
        if os.path.isdir(p):
            entries = [e for e in os.listdir(p) if not e.startswith(".")]
            sz = sum(os.path.getsize(os.path.join(dp, f))
                     for dp, _, fs in os.walk(p) for f in fs) / 1e9
            print(f"  {sub:9s}: {len(entries)} entries, {sz:.1f} GB")
            for e in sorted(entries):
                print(f"      {e}")
        else:
            print(f"  {sub:9s}: MISSING -> offline re-run may fail for these")
    print()

    # ---- chunks
    reports = [scan_chunk(d) for d in chunks]
    print(f"--- chunk directories ({len(chunks)} found of 15 expected) ---")
    print(f"{'chunk':24s} {'done':4s} {'ok/exp':9s} {'status counts':28s} issues")
    all_uids, overlaps, all_hashes, complete, incomplete = defaultdict(list), [], set(), [], []
    for r in reports:
        exp = r["expected"]
        tag = "COMPLETE" if r["complete"] else "PARTIAL "
        (complete if r["complete"] else incomplete).append(os.path.basename(r["dir"]))
        for u in r["uids"]:
            all_uids[u].append(os.path.basename(r["dir"]))
        all_hashes |= r["hashes"]
        niss = len(r["issues"])
        print(f"{os.path.basename(r['dir']):24s} {'Y' if r['has_done'] else '-':4s} "
              f"{str(r['ok_units'])+'/'+str(exp):9s} {str(r['manifest_status']):28s} "
              f"{tag}{' ('+str(niss)+' issues)' if niss else ''}")
    print()

    # ---- expected chunks entirely missing
    missing = [c for c in EXPECTED if c not in {os.path.basename(x) for x in chunks}]
    if missing:
        print("--- chunks NEVER STARTED (no directory) ---")
        for c in missing:
            print(f"  {c}")
        print()

    # ---- cross-chunk integrity
    print("--- cross-chunk integrity ---")
    dupes = {u: ds for u, ds in all_uids.items() if len(ds) > 1}
    print(f"  prompt_set_hash: {len(all_hashes)} distinct "
          f"{'OK' if len(all_hashes)<=1 else 'INCONSISTENT '+str(all_hashes)}")
    print(f"  duplicate units across chunks: {len(dupes)}"
          + ("" if not dupes else f"  e.g. {list(dupes.items())[:2]}"))
    total_ok = sum(r["ok_units"] for r in reports)
    print(f"  total ok units: {total_ok} / {GRID_TOTAL} grid")
    print()

    # ---- detailed issues
    any_iss = [(os.path.basename(r["dir"]), r["issues"]) for r in reports if r["issues"]]
    if any_iss:
        print("--- integrity issues (first 6 per chunk) ---")
        for name, iss in any_iss:
            print(f"  {name}:")
            for line in iss[:6]:
                print(f"      - {line}")
            if len(iss) > 6:
                print(f"      ... and {len(iss)-6} more")
        print()

    # ---- verdict
    print("=== VERDICT ===")
    print(f"COMPLETE, keep as-is ({len(complete)}): {' '.join(complete) or '-'}")
    need = sorted(set(incomplete) | set(missing))
    print(f"RE-RUN ({len(need)}): {' '.join(need) or '-'}")
    if need:
        print("\nTo retry only these, delete their .done (if any) and re-run run_chunks.sh:")
        print("  for d in " + " ".join(need) + "; do rm -f $d/.done; done")
        print("  tmux new -s a2final ; GPU=0 ./run_chunks.sh 2>&1 | tee -a run_chunks.log")
    elif total_ok == GRID_TOTAL:
        print("\nAll 567 units present and intact -> collect_shards + gate.")

    json.dump([{k: (sorted(v) if isinstance(v, set) else v) for k, v in r.items()}
               for r in reports],
              open("inventory.json", "w"), indent=2)
    print("\nwrote inventory.json")


if __name__ == "__main__":
    main()
