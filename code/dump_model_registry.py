#!/usr/bin/env python3
"""Emit the authoritative model/dataset registry for the ECCV attribution-of-assets section.

Everything is read from the machine that produced the frozen run: `configs/models.yaml` for
the checkpoint identifiers and the HuggingFace cache for the exact revision each checkpoint
was resolved to. Nothing is filled in from memory, and any field that cannot be established
locally is emitted as NEED-VERIFY rather than guessed, because an attribution section with an
invented version or licence is worse than one with a gap.

Outputs, into --out (default analysis/out_a2_final/):
  models_registry.yaml   machine-readable registry
  assets_table.tex       a LaTeX table ready to \\input into the paper

Run in the repo root:  python3 dump_model_registry.py
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path

NEED = "NEED-VERIFY"


def load_yaml(path):
    try:
        import yaml
    except ImportError:
        sys.exit("PyYAML required: pip install pyyaml")
    if not Path(path).exists():
        sys.exit(f"{path}: not found (run this in the repository root)")
    return yaml.safe_load(Path(path).read_text())


def hf_cache_root():
    for env in ("HF_HUB_CACHE", "HF_HOME"):
        v = os.environ.get(env)
        if v:
            p = Path(v)
            return p / "hub" if env == "HF_HOME" else p
    return Path.home() / ".cache" / "huggingface" / "hub"


def cache_info(hf_id: str) -> dict:
    """Resolve the revision actually present in the cache, plus a few facts from the
    snapshot. Returns NEED-VERIFY fields when the repository is not cached locally."""
    root = hf_cache_root()
    d = root / ("models--" + hf_id.replace("/", "--"))
    info = {"cached": d.is_dir(), "revision": NEED, "revision_short": NEED,
            "licence_file": NEED, "model_type": NEED, "architectures": NEED}
    if not d.is_dir():
        return info
    ref = d / "refs" / "main"
    snaps = sorted((d / "snapshots").glob("*")) if (d / "snapshots").is_dir() else []
    rev = ref.read_text().strip() if ref.exists() else (snaps[-1].name if snaps else None)
    if rev:
        info["revision"] = rev
        info["revision_short"] = rev[:10]
    snap = (d / "snapshots" / rev) if rev and (d / "snapshots" / rev).is_dir() else \
           (snaps[-1] if snaps else None)
    if snap:
        cfg = snap / "config.json"
        if cfg.exists():
            try:
                c = json.loads(cfg.read_text())
                info["model_type"] = c.get("model_type", NEED)
                arch = c.get("architectures")
                info["architectures"] = ", ".join(arch) if arch else NEED
            except (json.JSONDecodeError, ValueError):
                pass
        lic = [p.name for p in snap.iterdir()
               if p.name.upper().startswith(("LICENSE", "LICENCE"))]
        info["licence_file"] = lic[0] if lic else "not in snapshot"
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-config", default="configs/models.yaml")
    ap.add_argument("--run-config", default="configs/a2_beam.yaml")
    ap.add_argument("--out", default="analysis/out_a2_final")
    a = ap.parse_args()

    mcfg = load_yaml(a.models_config)
    rcfg = load_yaml(a.run_config)
    specs = mcfg.get("models", mcfg)
    used = list(rcfg.get("models", []))
    if not used:
        sys.exit(f"{a.run_config}: no `models:` list to filter by")

    registry, missing = [], []
    for short in used:
        s = specs.get(short)
        if s is None:
            missing.append(short)
            continue
        hf_id = s.get("hf_id", NEED)
        rec = {"short_name": short, "hf_id": hf_id,
               "adapter": s.get("adapter", NEED), "dtype": s.get("dtype", NEED),
               "generation": s.get("generation", NEED), "lineage": s.get("lineage", NEED),
               "gated": bool(s.get("gated", False)),
               "revision_pinned_in_config": s.get("revision", NEED),
               "licence": NEED}          # never guessed: fill from the model card
        rec.update({f"cache_{k}": v for k, v in cache_info(hf_id).items()})
        registry.append(rec)
    if missing:
        print(f"WARNING: {missing} listed in the run config but absent from "
              f"{a.models_config}")

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    try:
        import yaml
        (out / "models_registry.yaml").write_text(
            yaml.safe_dump({"models": registry,
                            "datasets": DATASETS,
                            "note": "licence fields must be filled from each model/dataset "
                                    "card; NEED-VERIFY means not establishable locally"},
                           sort_keys=False, allow_unicode=True))
    except ImportError:
        pass

    rows = []
    for r in registry:
        # Escaping is done OUTSIDE the f-string: a backslash inside an f-string expression
        # is a syntax error before Python 3.12, and the run machine is on 3.10.
        rev = r["cache_revision_short"]
        hf = r["hf_id"].replace("_", "\\_")
        dtype, lic = r["dtype"], r["licence"]
        rows.append(f"\\texttt{{{hf}}} & \\texttt{{{rev}}} & {dtype} & {lic} " + r"\\")
    tex = ["% GENERATED by dump_model_registry.py. Licences must be filled by hand from the",
           "% model cards; a NEED-VERIFY left here is a submission blocker.",
           "\\begin{table}[t]\\centering\\footnotesize",
           "\\caption{Model checkpoints used, with the revision each run resolved to.}",
           "\\label{tab:assets}",
           "\\begin{tabular}{@{}llll@{}}\\toprule",
           "Checkpoint & Revision & Precision & Licence \\\\ \\midrule", *rows,
           "\\bottomrule\\end{tabular}\\end{table}"]
    (out / "assets_table.tex").write_text("\n".join(tex) + "\n")

    print(f"{'short':16s} {'hf_id':38s} {'revision':12s} {'dtype':9s} cached")
    for r in registry:
        print(f"{r['short_name']:16s} {r['hf_id']:38s} {r['cache_revision_short']:12s} "
              f"{r['dtype']:9s} {r['cache_cached']}")
    nv = [r["short_name"] for r in registry if r["cache_revision"] == NEED]
    if nv:
        print(f"\nNOT RESOLVED FROM CACHE (fill by hand or re-check HF_HOME): {nv}")
    print(f"\nwrote {out}/models_registry.yaml and {out}/assets_table.tex")
    print("Licence fields are deliberately NEED-VERIFY: copy them from each model card.")


DATASETS = [
    {"name": "MMMU", "hf_id": "MMMU/MMMU", "config": "all subject configs",
     "split": "validation", "selection": "all multiple-choice items",
     "licence": NEED},
    {"name": "MMBench", "hf_id": "lmms-lab/MMBench", "config": "en", "split": "dev",
     "selection": "all items", "licence": NEED},
    {"name": "SEED-Bench", "hf_id": "lmms-lab/SEED-Bench", "config": "default",
     "split": "test", "selection": "image items, reservoir subsample of 6000 "
                                   "at SELECTION_SEED=12345",
     "licence": NEED},
]

if __name__ == "__main__":
    main()
