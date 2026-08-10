#!/usr/bin/env python3
"""
Review-proofing gate.

Reads a run directory (run_meta.json + manifest.jsonl + per-unit JSONs) plus a gate
config, and asserts the conditions that keep dirty numbers out of figures. Exits
NON-ZERO on any failure so it can block a finalisation step:

    python gate/review_gate.py results_final --config gate/gate_config_a2.yaml \
        && python make_figures.py

Assertions:
  A1  clean final run     every unit came from a --no-resume pass, nothing skipped or
                          failed, and no unit carries a run start the run does not declare
                          (a chunked pass declares each chunk's start; see collect_shards)
  B1  external validity   every comparative claim has >=1 independent-dataset run
  E1  stats present       omnibus + post-hoc artifacts exist
  F1  prompt freeze       every unit shares ONE frozen prompt-set hash
  G1  condition roles     the omnibus was computed over PERMUTATIONS ONLY: no control or
                          reference condition may appear in its `conditions_used`
Optional (enable in config):
  C1  calibration present / D1 optimism gap

G1 exists because of a real incident: the text-only control was declared in the same
`conditions:` block as the permutations, so every routine that iterated conditions counted
it as one. Provenance was perfect and A1/B1/E1/F1 all passed while the reported spread,
Cochran's Q and the rank-stability judges were contaminated. Provenance checks cannot catch
a semantic mix-up, so the analysis now declares which conditions it used and the gate holds
it to that declaration.
"""
import argparse
import json
import sys
from pathlib import Path

try:
    import yaml
except ImportError:
    print("[gate] PyYAML required: pip install pyyaml --break-system-packages")
    sys.exit(2)


def load_manifest(outdir: Path):
    mf = outdir / "manifest.jsonl"
    if not mf.exists():
        return []
    return [json.loads(l) for l in mf.read_text().splitlines() if l.strip()]


def load_units(outdir: Path):
    units = []
    for p in outdir.glob("*__*__*__seed*.json"):
        try:
            units.append(json.loads(p.read_text()))
        except Exception:
            pass
    return units


def check_A1(outdir, manifest, cfg):
    """Final pass had resume DISABLED, nothing skipped or failed, and no carry-over.

    A chunked pass is accepted: on a shared box the pass is cut into per-dataset or
    per-model chunks, each run with --no-resume into its own fresh directory, then merged by
    runner.collect_shards, which has already verified that every chunk was no-resume,
    skipped nothing, was disjoint and shared one prompt hash. The merged run_meta declares
    `chunk_starts`; a unit may carry any DECLARED start, but nothing else, so stale output
    from an older run still fails.
    """
    meta_path = outdir / "run_meta.json"
    if not meta_path.exists():
        return False, "run_meta.json missing - cannot verify the final pass"
    meta = json.loads(meta_path.read_text())
    if not meta.get("no_resume", False):
        return False, "final pass ran WITHOUT --no-resume (resume was enabled)"
    nonok = [r for r in manifest if r.get("status") != "ok"]
    if nonok:
        return False, (f"{len(nonok)} unit(s) not ok in the manifest "
                       f"(e.g. {nonok[0].get('status')}) - the run is incomplete")
    valid_starts = set(meta.get("chunk_starts") or [])
    if meta.get("run_started"):
        valid_starts.add(meta["run_started"])
    stale = [r["unit"] for r in manifest if r.get("started") not in valid_starts]
    if stale:
        return False, (f"{len(stale)} unit(s) carry a run start matching no declared "
                       f"chunk (carry-over): {stale[:3]}...")
    if meta.get("chunked"):
        return True, (f"final pass clean: --no-resume, no skips, "
                      f"{len(valid_starts)} declared chunk(s)")
    return True, "final pass clean: --no-resume, no skips, single run_started"


def check_B1(outdir, units, cfg):
    """Every comparative claim has at least one independent-dataset run."""
    claims = cfg.get("comparative_claims", [])
    if not claims:
        return False, "no comparative_claims declared in config - declare them"
    present = {u.get("dataset") for u in units}
    failures = []
    for c in claims:
        needed = set(c.get("independent_datasets", []))
        if not needed:
            failures.append(f"claim '{c.get('id')}' lists no independent_datasets")
        elif not (needed & present):
            failures.append(f"claim '{c.get('id')}' has no run on any of {sorted(needed)}")
    if failures:
        return False, "; ".join(failures)
    return True, f"{len(claims)} comparative claim(s) each have an independent-dataset run"


def check_metric_present(outdir, units, cfg, key, label):
    have = [u for u in units if (u.get("metrics") or {}).get(key) is not None]
    if not have:
        return False, f"no unit recorded '{key}' ({label})"
    return True, f"'{key}' present in {len(have)} unit(s) ({label})"


def check_E1_stats(outdir, cfg):
    art = cfg.get("stats_artifacts", ["stats/omnibus.json", "stats/posthoc.json"])
    missing = [a for a in art if not (outdir / a).exists() and not Path(a).exists()]
    if missing:
        return False, f"missing stats artifacts: {missing}"
    return True, f"stats artifacts present: {art}"


def check_F1_prompt_freeze(outdir, units, manifest, cfg):
    """All units share one frozen prompt-set hash, so no unit was scored under a silently
    different prompt."""
    hashes = set()
    for u in units:
        h = u.get("prompt_set_hash") or (u.get("meta") or {}).get("prompt_set_hash")
        if h:
            hashes.add(h)
    if not hashes:
        for r in manifest:
            if r.get("prompt_set_hash"):
                hashes.add(r["prompt_set_hash"])
    if not hashes:
        return False, "no prompt_set_hash recorded on any unit - prompt freeze unverifiable"
    if len(hashes) > 1:
        return False, f"prompt set NOT frozen: {len(hashes)} distinct hashes across units"
    return True, f"prompt set frozen (single hash {sorted(hashes)[0][:12]}...)"


def check_G1_condition_roles(outdir, cfg):
    """The omnibus must be computed over PERMUTATIONS ONLY.

    The analysis writes `conditions_used` into stats/omnibus.json. A control condition
    (image withheld) or the order-invariant reference appearing there means the
    order-sensitivity statistics were computed over a set that is not a set of orderings,
    which silently inflates the spread and invalidates the paired omnibus.
    """
    controls = set(cfg.get("control_conditions", ["txt"]))
    references = set(cfg.get("reference_conditions", ["circular"]))
    forbidden = controls | references
    omni = outdir / "stats" / "omnibus.json"
    if not omni.exists():
        return False, "stats/omnibus.json missing - cannot verify condition roles"
    try:
        data = json.loads(omni.read_text())
    except (json.JSONDecodeError, ValueError):
        return False, "stats/omnibus.json is not valid JSON"
    if not isinstance(data, dict) or not data:
        return False, "stats/omnibus.json is empty"
    problems, checked = [], 0
    for ds, rec in data.items():
        if not isinstance(rec, dict):
            continue
        used = rec.get("conditions_used")
        if used is None:
            problems.append(f"{ds}: omnibus does not declare conditions_used")
            continue
        checked += 1
        leaked = sorted(set(used) & forbidden)
        if leaked:
            problems.append(f"{ds}: non-permutation condition(s) {leaked} inside the omnibus")
        if not [c for c in used if c not in forbidden]:
            problems.append(f"{ds}: omnibus used no permutation condition at all")
    if problems:
        return False, "; ".join(problems)
    return True, (f"omnibus used permutations only in {checked} dataset(s); "
                  f"control/reference {sorted(forbidden)} excluded")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outdir")
    ap.add_argument("--config", default="gate_config.yaml")
    a = ap.parse_args()

    outdir = Path(a.outdir)
    cfg_path = Path(a.config)
    if not cfg_path.exists():
        cfg_path = outdir / a.config
    cfg = yaml.safe_load(cfg_path.read_text()) if cfg_path.exists() else {}

    manifest = load_manifest(outdir)
    units = load_units(outdir)

    results = [("A1 clean-final-run", *check_A1(outdir, manifest, cfg)),
               ("B1 external-validity", *check_B1(outdir, units, cfg))]
    if cfg.get("require_calibration"):
        results.append(("C1 calibration", *check_metric_present(
            outdir, units, cfg, "ece", "calibration present")))
    if cfg.get("require_optimism_gap"):
        results.append(("D1 optimism-gap", *check_metric_present(
            outdir, units, cfg, "optimism_gap", "HPO honesty")))
    if cfg.get("require_stats"):
        results.append(("E1 stats", *check_E1_stats(outdir, cfg)))
    if cfg.get("require_prompt_freeze"):
        results.append(("F1 prompt-freeze", *check_F1_prompt_freeze(
            outdir, units, manifest, cfg)))
    if cfg.get("require_condition_roles"):
        results.append(("G1 condition-roles", *check_G1_condition_roles(outdir, cfg)))

    print("=" * 64)
    print(f"REVIEW-PROOFING GATE  | outdir={outdir}")
    print("=" * 64)
    ok = True
    for name, passed, msg in results:
        print(f"[{'PASS' if passed else 'FAIL'}] {name:24s} {msg}")
        ok = ok and passed
    print("=" * 64)
    if not ok:
        print("GATE FAILED - do not freeze these numbers into figures.")
        sys.exit(1)
    print("GATE PASSED - numbers are clean to freeze.")


if __name__ == "__main__":
    main()
