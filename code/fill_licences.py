#!/usr/bin/env python3
"""Fill the licence column of the attribution table from the CACHED model and dataset cards.

The licence of a HuggingFace repository is declared in the YAML front matter of its
`README.md` (`license:`, sometimes with `license_name:` and `license_link:`). That file is
already in the local cache for every asset this study used, so the licence can be read from
the same snapshot the run loaded rather than recalled or looked up in a browser. Anything not
found in the cache stays NEED-VERIFY.

Reads  analysis/out_a2_final/models_registry.yaml   (from dump_model_registry.py)
Writes analysis/out_a2_final/models_registry.yaml   (licence fields filled in place)
       analysis/out_a2_final/assets_table.tex       (models, licence column filled)
       analysis/out_a2_final/assets_datasets.tex    (datasets, same)

Run in the repo root:  python3 fill_licences.py
"""
from __future__ import annotations
import argparse, os, re, sys
from pathlib import Path

SCRIPT_VERSION = "2026-07-28.5"      # BUMP THIS ON EVERY CHANGE: the report prints it,
                                     # and it is the only way to tell which copy ran
NEED = "NEED-VERIFY"
TEX_ESC = str.maketrans({"_": r"\_", "&": r"\&", "%": r"\%", "#": r"\#"})


def hub_root() -> Path:
    for env in ("HF_HUB_CACHE", "HF_HOME"):
        v = os.environ.get(env)
        if v:
            p = Path(v)
            return p / "hub" if env == "HF_HOME" else p
    return Path.home() / ".cache" / "huggingface" / "hub"


def _front_matter(text: str) -> dict:
    """Parse the leading `---` YAML block of a model card, without requiring a YAML parser
    for the nested cases we do not need."""
    m = re.match(r"\s*---\s*\n(.*?)\n---\s*\n", text, re.S)
    if not m:
        return {}
    out = {}
    for line in m.group(1).splitlines():
        km = re.match(r"^([A-Za-z_][\w-]*):\s*(.*)$", line)
        if km:
            out[km.group(1).strip()] = km.group(2).strip().strip("'\"")
    return out


def read_licence_online(repo_id: str, kind: str) -> dict:
    """Ask the Hub for the card metadata when the asset is not in the local cache.

    Two things this has to get right and did not at first. The offline switches are often
    still exported from an earlier run, and with HF_HUB_OFFLINE=1 the request fails before
    it leaves the machine, so they are cleared for the duration of the call and restored
    afterwards. And `card_data` is a CardData object rather than a dict, so it is normalised
    through `to_dict()` before anything is read from it.

    The card is still the authoritative source; this only reaches it over the network.
    Returns NEED-VERIFY on any failure, never a guess.
    """
    res = {"licence": NEED, "licence_name": "", "licence_link": "", "source": "api failed"}
    offline_vars = ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE")
    saved = {k: os.environ.get(k) for k in offline_vars}
    try:
        for k in offline_vars:
            os.environ.pop(k, None)
        import huggingface_hub as _hh
        for mod in ("huggingface_hub.constants", "huggingface_hub.utils._runtime"):
            m = sys.modules.get(mod)
            if m is not None and hasattr(m, "HF_HUB_OFFLINE"):
                m.HF_HUB_OFFLINE = False          # the flag is read at import time
        if hasattr(_hh, "constants"):
            _hh.constants.HF_HUB_OFFLINE = False
        api = _hh.HfApi()
        info = api.dataset_info(repo_id) if kind == "datasets" else api.model_info(repo_id)
        cd = getattr(info, "card_data", None)
        if cd is None:
            res["source"] = "repository has no card metadata"
            return res
        data = cd.to_dict() if hasattr(cd, "to_dict") else dict(cd)
        lic, name = data.get("license"), data.get("license_name")
        if lic:
            shown = name if (str(lic).lower() == "other" and name) else lic
            res.update(licence=str(shown), licence_name=str(name or ""),
                       licence_link=str(data.get("license_link") or ""),
                       source="Hub API card metadata")
        else:
            res["source"] = "card declares no licence field"
    except Exception as e:
        res["source"] = f"api unavailable ({type(e).__name__}: {e})"[:110]
    finally:
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v
    return res


def read_licence(repo_id: str, kind: str = "models") -> dict:
    """-> {licence, licence_name, licence_link, source}. NEED-VERIFY when not in the cache."""
    d = hub_root() / (f"{kind}--" + repo_id.replace("/", "--"))
    res = {"licence": NEED, "licence_name": "", "licence_link": "", "source": "not cached"}
    if not d.is_dir():
        return res
    ref = d / "refs" / "main"
    snaps = sorted((d / "snapshots").glob("*")) if (d / "snapshots").is_dir() else []
    rev = ref.read_text().strip() if ref.exists() else (snaps[-1].name if snaps else None)
    snap = (d / "snapshots" / rev) if rev and (d / "snapshots" / rev).is_dir() else \
           (snaps[-1] if snaps else None)
    if snap is None:
        return res
    readme = snap / "README.md"
    if readme.exists():
        fm = _front_matter(readme.read_text(errors="replace"))
        if fm.get("license"):
            lic = fm["license"]
            # "other" on its own tells a reader nothing; the card names the actual terms in
            # license_name, so surface that instead when it is present.
            if lic.lower() == "other" and fm.get("license_name"):
                lic = fm["license_name"]
            res.update(licence=lic, licence_name=fm.get("license_name", ""),
                       licence_link=fm.get("license_link", ""),
                       source=f"model card front matter ({readme.name})")
            return res
    for name in ("LICENSE", "LICENSE.txt", "LICENSE.md", "LICENCE"):
        f = snap / name
        if f.exists():
            first = next((l.strip() for l in f.read_text(errors="replace").splitlines()
                          if l.strip()), "")
            res.update(licence=first[:60] or NEED, source=f"{name} first line")
            return res
    res["source"] = "snapshot has no README front matter and no LICENSE file"
    return res


DATASETS = [("MMMU/MMMU", "all subject configs", "validation",
             "multiple-choice items; first image when several are supplied"),
            ("lmms-lab/MMBench", "en", "dev", "all items"),
            ("lmms-lab/SEED-Bench", "default", "test",
             "image items; reservoir subsample of 6000 at seed 12345")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="analysis/out_a2_final")
    ap.add_argument("--online", action="store_true",
                    help="query the Hub for assets whose card is not cached locally")
    a = ap.parse_args()
    try:
        import yaml
    except ImportError:
        sys.exit("PyYAML required: pip install pyyaml")

    print(f"fill_licences.py {SCRIPT_VERSION}  online={a.online}")
    if a.online:
        probe = read_licence_online("Qwen/Qwen2.5-VL-7B-Instruct", "models")
        reachable = probe["source"] == "Hub API card metadata"
        print(f"  connectivity probe: {'OK' if reachable else 'FAILED'} ({probe['source']})")
        if not reachable:
            print("  -> the Hub is not reachable from here; anything not already cached will\n"
                  "     stay NEED-VERIFY, and that is a network result, not a card result.")

    reg_path = Path(a.out) / "models_registry.yaml"
    if not reg_path.exists():
        sys.exit(f"{reg_path}: run dump_model_registry.py first")
    reg = yaml.safe_load(reg_path.read_text())

    print(f"{'asset':40s} {'licence':22s} source")
    rows = []
    for r in reg.get("models", []):
        lic = read_licence(r["hf_id"], "models")
        if lic["licence"] == NEED and a.online:
            lic = read_licence_online(r["hf_id"], "models")
        r["licence"] = lic["licence"]
        r["licence_name"] = lic["licence_name"]
        r["licence_link"] = lic["licence_link"]
        r["licence_source"] = lic["source"]
        print(f"{r['hf_id']:40s} {lic['licence']:22s} {lic['source']}")
        rows.append((r["hf_id"], r.get("cache_revision_short", NEED), r["dtype"],
                     lic["licence"]))

    # DATASETS ARE NOT LOOKED UP HERE, BY DESIGN.
    # `load_dataset` never writes a dataset card to disk, so a cache lookup can only ever
    # return NEED-VERIFY for them, and writing that back would destroy a result that took a
    # four-route investigation to establish. That is exactly what happened once. Dataset
    # licences are owned by resolve_dataset_licence.py and set_dataset_licence.py; this
    # script passes the registry's existing entries straight through to the table.
    drows = []
    for hf_id, cfg, split, sel in DATASETS:
        existing = next((d for d in reg.get("datasets", [])
                         if isinstance(d, dict) and d.get("hf_id") == hf_id), {})
        licence = existing.get("licence", NEED)
        src = existing.get("licence_source") or "not set; run resolve_dataset_licence.py"
        print(f"{hf_id:40s} {str(licence):22s} [registry] {src}")
        drows.append((hf_id, existing.get("config", cfg), existing.get("split", split),
                      existing.get("selection", sel), licence, src,
                      existing.get("licence_link", "")))

    reg["datasets"] = [{"hf_id": h, "config": c, "split": s, "selection": sel,
                        "licence": l, "licence_source": src, "licence_link": link}
                       for h, c, s, sel, l, src, link in drows]
    reg_path.write_text(yaml.safe_dump(reg, sort_keys=False, allow_unicode=True))

    def esc(x):
        return x.translate(TEX_ESC)

    tex = ["% GENERATED by fill_licences.py from the cached cards. A NEED-VERIFY left in the",
           "% licence column is a submission blocker: resolve it from the asset's page.",
           "\\begin{table}[t]\\centering\\footnotesize",
           "\\caption{Model checkpoints, with the revision each run resolved to. Licence",
           "  identifiers are those declared on each model card; InternVL3-8B inherits the",
           "  licence of its Qwen backbone, linked from its card.}",
           "\\label{tab:assets-models}",
           "\\begin{tabular}{@{}llll@{}}\\toprule",
           "Checkpoint & Revision & Precision & Licence \\\\ \\midrule"]
    for hf, rev, dt, lic in rows:
        tex.append(f"\\texttt{{{esc(hf)}}} & \\texttt{{{rev}}} & {dt} & {esc(lic)} \\\\")
    tex += ["\\bottomrule\\end{tabular}\\end{table}"]
    (Path(a.out) / "assets_table.tex").write_text("\n".join(tex) + "\n")

    dtex = ["% GENERATED by fill_licences.py.",
            "\\begin{table}[t]\\centering\\footnotesize",
            "\\caption{Benchmarks, with the configuration, split and selection evaluated.}",
            "\\label{tab:assets-data}",
            "\\begin{tabular}{@{}lllp{3.7cm}l@{}}\\toprule",
            "Benchmark & Config & Split & Selection & Licence \\\\ \\midrule"]
    for hf, cfg, split, sel, lic, _src, _link in drows:
        dtex.append(f"\\texttt{{{esc(hf)}}} & {esc(cfg)} & \\texttt{{{esc(split)}}} & "
                    f"{esc(sel)} & {esc(lic)} \\\\")
    dtex += ["\\bottomrule\\end{tabular}\\end{table}"]
    (Path(a.out) / "assets_datasets.tex").write_text("\n".join(dtex) + "\n")

    report = [f"fill_licences.py {SCRIPT_VERSION}", "",
              "asset".ljust(42) + "licence".ljust(24) + "source"]
    for r in reg["models"]:
        report.append(r["hf_id"].ljust(42) + str(r["licence"]).ljust(24)
                      + r.get("licence_source", ""))
    for d in reg["datasets"]:
        report.append(d["hf_id"].ljust(42) + str(d["licence"]).ljust(24)
                      + d.get("licence_source", ""))
    (Path(a.out) / "licence_report.txt").write_text("\n".join(report) + "\n")

    unresolved = [r["hf_id"] for r in reg["models"] if r["licence"] == NEED] + \
                 [d["hf_id"] for d in reg["datasets"] if d["licence"] == NEED]
    print(f"\nwrote {a.out}/assets_table.tex, {a.out}/assets_datasets.tex and "
          f"{a.out}/licence_report.txt")
    if unresolved:
        print(f"STILL NEED-VERIFY ({len(unresolved)}): {unresolved}")
        if not a.online:
            print("Retry with --online to reach the Hub for anything not cached.")
        else:
            print("--online was used, so these were not resolvable over the network either.\n"
                  "For datasets this is expected: load_dataset never writes the card to disk,\n"
                  "so run resolve_dataset_licence.py, which tries the datasets cache and a\n"
                  "plain HTTPS fetch of the card in addition to the Hub API.")
        print("Never fill these from recollection: an invented licence is worse than a gap.")
    else:
        print("every licence resolved from a cached card")


if __name__ == "__main__":
    main()
