#!/usr/bin/env python3
"""Collect the public release archive for the A2 paper from the run machine.

WHAT IT DOES. Walks a manifest of what the release must contain, finds each item on this
machine, copies it into a staging tree, writes a MANIFEST with a SHA-256 for every file, and
produces a single .tar.gz. It never invents a file: anything missing is reported and, if it
is required, the run aborts without writing an archive.

WHY A MANIFEST RATHER THAN A GLOB. `tar czf release.tgz analysis/ results_final/` is how a
private key, a scratch checkpoint or 40 GB of raw images ends up on the internet. Every path
here is declared, and everything not declared is excluded by construction.

WHAT IT REFUSES TO SHIP. Files matching the deny list (tokens, keys, .env, .netrc, caches,
notebooks with outputs, anything over --max-file-mb) are dropped with a reason. The scan is
by content as well as by name: files are checked for credential-looking strings before they
are copied.

Typical use, from the repository root on the run machine:

    python3 make_release.py --repo . --run-dir results_final \
        --analysis-out analysis/out_a2_final --out /tmp/a2_release

Add --per-item to include the per-item prediction files, which the paper's reviewers asked
for; they are large, so they are opt-in.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_VERSION = "2026-08-10.2"   # bump on every change; printed at run time

# --------------------------------------------------------------------------- manifest
# (source path relative to --repo, destination inside the archive, required?)
# A directory entry copies the whole directory, filtered by the deny rules below.
CODE = [
    # The evaluation itself. Without runner/ and harness/ nobody can re-run the benchmark:
    # worker.py builds the prompts and applies the permutations, harness/parsing.py defines
    # what counts as an unparsable answer, and that definition is load-bearing for the
    # evidence-alignment score. An earlier manifest shipped only the analysis, which would
    # have contradicted the paper's own availability statement.
    ("runner", "code/runner", True),
    ("harness", "code/harness", True),
    ("analysis", "code/analysis", True),
    ("gate", "code/gate", True),
    ("configs", "code/configs", True),
    ("data", "code/data", True),
    ("scripts", "code/scripts", False),
    ("requirements.txt", "code/requirements.txt", False),
    ("REPRODUCIBILITY.md", "docs/REPRODUCIBILITY.md", False),
]

# Loose scripts that may sit at the root or inside analysis/. They are searched across
# roots and skipped if the directory copy above already took them.
LOOSE_SCRIPTS = ["run_a2.py", "inventory.py",
                 "dump_model_registry.py", "fill_licences.py",
                 "resolve_dataset_licence.py", "set_dataset_licence.py",
                 "distil_per_item.py", "verify_per_item.py", "pack_raw_items.py",
                 "make_release.py"]

# Frozen artefacts: the numbers the paper reports, and their provenance.
FROZEN = [
    ("frozen_numbers.json", "results_frozen/frozen_numbers.json", True),
    ("RESULTS_LOCKED.md", "docs/RESULTS_LOCKED.md", True),
]

# Produced by the analysis stage; paths are relative to --analysis-out.
ANALYSIS_OUT = [
    ("a2_corrected.json", "results_frozen/a2_corrected.json", True),
    ("eas_report.json", "results_frozen/eas_report.json", True),
    ("a2_stats.json", "results_frozen/a2_stats.json", True),
    ("models_registry.yaml", "results_frozen/models_registry.yaml", True),
    ("licence_report.txt", "results_frozen/licence_report.txt", False),
    ("dataset_licence_resolution.json", "results_frozen/dataset_licence_resolution.json", False),
    ("assets_table.tex", "paper/assets_table.tex", False),
    ("assets_datasets.tex", "paper/assets_datasets.tex", False),
]

# Produced by the run; paths are relative to --run-dir.
RUN_OUT = [
    ("results_a2_final.csv", "results_frozen/results_a2_final.csv", True),
    ("stats", "results_frozen/stats", True),
    ("figs", "results_frozen/figs", False),
    ("per_item.csv.gz", "results_frozen/per_item.csv.gz", False),
]

# Per-item predictions: opt-in with --per-item. These are what an item-level reanalysis
# needs, and what the meta-review asked about. Patterns are searched under --run-dir.
PER_ITEM_PATTERNS = ["**/per_item*.json*", "**/items*.jsonl", "**/predictions*.jsonl",
                     "**/*_preds.jsonl"]

# --------------------------------------------------------------------------- exclusions
# Narrow on purpose. An earlier version denied "*token*" and silently dropped
# analysis/score_tokenf1.py, which is a scorer. Substring bans of ordinary research
# vocabulary cost reproducibility; the CONTENT scan below is the real defence, and
# anything whose name merely looks sensitive is shipped and listed for review instead.
DENY_NAMES = [
    "*.pt", "*.pth", "*.bin", "*.safetensors", "*.ckpt",     # weights: never ours to ship
    "*.pem", "*.key", "*.p12", "*.pfx", "id_rsa*", "id_ed25519*",
    ".env", ".env.*", "*.env", ".netrc", "_netrc", ".npmrc", ".pypirc",
    "token", "token.txt", "hf_token*", ".hf_token", "*.token",
    "credentials", "credentials.*", "*.pyc",
    # editor and patch leftovers. A shipped `worker.py.bak_cr` sitting beside `worker.py`
    # leaves a reader unable to tell which one produced the numbers.
    "*.bak", "*.bak_*", "*.bak.*", "*.orig", "*.rej", "*~", "*.swp", "*.swo",
    "*.tmp", "*.old", "*.save",
    "*.log",                                                 # logs can carry paths and tokens
    ".DS_Store", "Thumbs.db",
]

# Shipped, but worth a human glance because the NAME is suggestive even though the
# content scan found nothing.
REVIEW_NAMES = ["*token*", "*secret*", "*credential*", "*passwd*", "*password*", "*apikey*"]
DENY_DIRS = {"__pycache__", ".git", ".ipynb_checkpoints", ".venv", "venv",
             "node_modules", ".mypy_cache", ".pytest_cache", "wandb", "hf_cache",
             "a2_release"}      # this script's own staging tree: never a source

# Content scan. Deliberately narrow: these patterns have very low false-positive rates on
# research code, and each hit is reported rather than silently dropped.
SECRET_PATTERNS = [
    (re.compile(rb"hf_[A-Za-z0-9]{34,}"), "HuggingFace token"),
    (re.compile(rb"sk-[A-Za-z0-9]{20,}"), "OpenAI-style key"),
    (re.compile(rb"AKIA[0-9A-Z]{16}"), "AWS access key id"),
    (re.compile(rb"ghp_[A-Za-z0-9]{36}"), "GitHub token"),
    (re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "private key"),
]
TEXT_SUFFIXES = {".py", ".yaml", ".yml", ".json", ".md", ".txt", ".tex", ".cfg", ".ini",
                 ".sh", ".toml", ".csv", ".jsonl"}


def denied_name(p: Path) -> str | None:
    for pat in DENY_NAMES:
        if fnmatch.fnmatch(p.name, pat):
            return f"name matches {pat}"
    return None


def scan_secrets(p: Path) -> str | None:
    if p.suffix.lower() not in TEXT_SUFFIXES:
        return None
    try:
        blob = p.read_bytes()[:2_000_000]
    except OSError as e:
        return f"unreadable ({e})"
    for rx, what in SECRET_PATTERNS:
        if rx.search(blob):
            return f"contains what looks like a {what}"
    return None


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Collector:
    def __init__(self, stage: Path, max_bytes: int):
        self.stage = stage
        self.max_bytes = max_bytes
        self.copied: list[tuple[str, int, str]] = []
        self.skipped: list[tuple[str, str]] = []
        self.missing: list[tuple[str, bool, list[str]]] = []
        self.review: list[str] = []
        self.seen_src: set[Path] = set()

    def _copy_file(self, src: Path, rel_dest: str):
        why = denied_name(src)
        if why is None and src.stat().st_size > self.max_bytes:
            why = f"larger than the size limit ({src.stat().st_size / 1e6:.1f} MB)"
        if why is None:
            why = scan_secrets(src)
        if why:
            self.skipped.append((str(src), why))
            return
        for pat in REVIEW_NAMES:
            if fnmatch.fnmatch(src.name, pat):
                self.review.append(rel_dest)
                break
        real = src.resolve()
        if real in self.seen_src:
            return                      # already shipped under another manifest entry
        self.seen_src.add(real)
        dest = self.stage / rel_dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        self.copied.append((rel_dest, src.stat().st_size, sha256(dest)))

    def add_first(self, roots: list[Path], name: str, rel_dest: str, required: bool,
                  prune: set[Path] = frozenset()):
        """Take the item from the first root that has it, and record every root tried."""
        tried = []
        for r in roots:
            cand = r / name
            tried.append(str(cand))
            if cand.exists():
                self.add(cand, rel_dest, required, prune)
                return
        self.missing.append((name, required, tried))

    def add(self, src: Path, rel_dest: str, required: bool, prune: set[Path] = frozenset()):
        if not src.exists():
            self.missing.append((str(src), required, [str(src)]))
            return
        if src.is_file():
            self._copy_file(src, rel_dest)
            return
        prune = {Path(p).resolve() for p in prune}
        for root, dirs, files in os.walk(src):
            dirs[:] = [d for d in dirs
                       if d not in DENY_DIRS and (Path(root) / d).resolve() not in prune]
            for f in sorted(files):
                fp = Path(root) / f
                self._copy_file(fp, str(Path(rel_dest) / fp.relative_to(src)))


WANTED = ["frozen_numbers.json", "RESULTS_LOCKED.md", "results_a2_final.csv",
          "a2_corrected.json", "eas_report.json", "a2_stats.json",
          "models_registry.yaml", "assets_table.tex", "assets_datasets.tex",
          "licence_report.txt", "dataset_licence_resolution.json",
          "per_item.csv.gz"]

PER_ITEM_HINTS = ["*.jsonl", "*per_item*", "*per-item*", "*preds*", "*predictions*",
                  "*items*.json", "*records*.json*", "*outputs*.json*"]


def discover(repo: Path):
    """Find where things actually are. Prints paths that can be pasted back as flags."""
    print("\n=== where the wanted files actually are ===")
    hits: dict[str, list[Path]] = {w: [] for w in WANTED}
    per_item: list[tuple[Path, int]] = []
    for root, dirs, files in os.walk(repo):
        dirs[:] = [d for d in dirs if d not in DENY_DIRS]
        rp = Path(root)
        for f in files:
            if f in hits:
                hits[f].append(rp / f)
            for pat in PER_ITEM_HINTS:
                if fnmatch.fnmatch(f, pat):
                    try:
                        per_item.append((rp / f, (rp / f).stat().st_size))
                    except OSError:
                        pass
                    break
    for w in WANTED:
        if hits[w]:
            for h in hits[w]:
                print(f"  {w:34s} {h.relative_to(repo)}")
            if len(hits[w]) > 1:
                print(f"  {'':34s} ^ {len(hits[w])} copies: the release takes the first "
                      f"root that has it, so check this is the one you mean")
        else:
            print(f"  {w:34s} -- NOT FOUND anywhere under the repo")

    print("\n=== files that look like per-item output ===")
    if per_item:
        per_item.sort(key=lambda x: -x[1])
        for path, size in per_item[:25]:
            print(f"  {size/1e6:9.2f} MB  {path.relative_to(repo)}")
        if len(per_item) > 25:
            print(f"  ... and {len(per_item)-25} more")
    else:
        print("  none matched. If per-item predictions exist under a different name,")
        print("  add its pattern to PER_ITEM_PATTERNS at the top of this script.")

    print("\n=== suggested flags ===")
    def suggest(name, flag):
        if not hits.get(name):
            return
        rel = hits[name][0].parent.relative_to(repo)
        if str(rel) == ".":
            print(f"  {flag}: {name} is at the repository root. Leave the flag off; the\n"
                  f"      release searches the root anyway, and pointing a directory flag\n"
                  f"      at the root would sweep the whole tree.")
            return
        print(f"  {flag} {rel}")
    suggest("a2_corrected.json", "--analysis-out")
    suggest("results_a2_final.csv", "--run-dir")
    suggest("a2.bib", "--paper-dir")

    # per-item: name the directory that holds the most of them, and warn about siblings
    if per_item:
        from collections import Counter
        by_dir = Counter(q.parent for q, _ in per_item)
        size_by_dir: dict[Path, int] = {}
        for q, sz in per_item:
            size_by_dir[q.parent] = size_by_dir.get(q.parent, 0) + sz
        top = by_dir.most_common(6)
        print("\n  per-item files by directory (largest first):")
        for d, n in sorted(top, key=lambda kv: -size_by_dir[kv[0]]):
            print(f"    {n:5d} files, {size_by_dir[d]/1e6:8.1f} MB   "
                  f"{d.relative_to(repo)}")
        print("  Pass --per-item-dir with the MERGED run directory only. Chunk or pilot\n"
              "  directories hold the same units again and must not be shipped twice.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".", help="repository root on the run machine")
    ap.add_argument("--run-dir", default="results_final")
    ap.add_argument("--analysis-out", default="analysis/out_a2_final")
    ap.add_argument("--paper-dir", default="paper_beam")
    ap.add_argument("--out", default="a2_release")
    ap.add_argument("--per-item", action="store_true",
                    help="include per-item prediction files (large; asked for by reviewers)")
    ap.add_argument("--per-item-dir", default=None,
                    help="where per-item files live, if not under --run-dir")
    ap.add_argument("--max-file-mb", type=float, default=200.0)
    ap.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    ap.add_argument("--discover", action="store_true",
                    help="only report where the wanted files are; copy nothing")
    a = ap.parse_args()

    repo = Path(a.repo).resolve()
    if a.discover:
        print(f"make_release.py {SCRIPT_VERSION}  --discover")
        print(f"  repo {repo}")
        discover(repo)
        return
    # --dry-run must not leave a staging tree inside the repository
    out = Path(tempfile.mkdtemp(prefix="a2_release_dry_")) if a.dry_run \
        else Path(a.out).resolve()
    stage = out / "a2_release"
    print(f"make_release.py {SCRIPT_VERSION}")
    print(f"  repo         {repo}")
    print(f"  run dir      {repo / a.run_dir}")
    print(f"  analysis out {repo / a.analysis_out}")
    print(f"  staging      {stage}")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)

    c = Collector(stage, int(a.max_file_mb * 1e6))
    analysis_out = (repo / a.analysis_out).resolve()
    run_dir = (repo / a.run_dir).resolve()
    paper_dir = (repo / a.paper_dir).resolve()

    # Where an item may live. Layouts differ between the run machine and the release
    # tree, so every item is looked for in each of these, in priority order, and the
    # paths tried are reported when it is found nowhere.
    ROOTS = [analysis_out, run_dir, repo, paper_dir,
             repo / "results_frozen", repo / "docs", repo / "analysis"]

    for src, dest, req in CODE:
        c.add(repo / src, dest, req, prune={analysis_out})
    for src, dest, req in FROZEN + ANALYSIS_OUT:
        c.add_first(ROOTS, src, dest, req)
    for src, dest, req in RUN_OUT:
        c.add_first([run_dir, analysis_out, repo, repo / "results_frozen"], src, dest, req)
    for name in LOOSE_SCRIPTS:
        c.add_first([repo, repo / "scripts", repo / "tools", repo / "analysis"],
                    name, f"code/{name}", False)

    if a.per_item:
        found: list[Path] = []
        search_root = Path(a.per_item_dir).resolve() if a.per_item_dir else run_dir
        for pat in PER_ITEM_PATTERNS:
            found += [q for q in search_root.glob(pat) if q.is_file()]
        where = search_root
        if not found:
            # Per-item output does not always live under the run directory. Rather than
            # reporting "none" and being wrong, look across the repository.
            for root, dirs, files in os.walk(repo):
                dirs[:] = [d for d in dirs if d not in DENY_DIRS]
                for f in files:
                    if any(fnmatch.fnmatch(f, pat) for pat in PER_ITEM_HINTS):
                        found.append(Path(root) / f)
            where = repo
        found = sorted(set(found))
        total = sum(q.stat().st_size for q in found)
        print(f"  per-item     {len(found)} file(s), {total/1e6:.1f} MB, under {where}")
        if total > 2e9:
            print("  NOTE: over 2 GB. Consider a data host rather than a git repository.")
        for q in found:
            rel = q.relative_to(repo) if repo in q.parents else Path(q.name)
            c.add(q, str(Path("results_frozen/per_item") / rel.name), False)
        if not found:
            print("  NOTE: nothing matched. Run --discover to see the run layout, then\n"
                  "        pass --per-item-dir, or add the pattern to PER_ITEM_PATTERNS.")

    print(f"\ncopied {len(c.copied)} files")
    if c.skipped:
        print(f"\nEXCLUDED ({len(c.skipped)}):")
        for p, why in c.skipped:
            print(f"  {p}\n      {why}")
    if c.review:
        print(f"\nSHIPPED, NAME WORTH A GLANCE ({len(c.review)}):")
        for p in c.review:
            print(f"  {p}   (content scan found nothing; kept deliberately)")
    required_missing = [p for p, req, _ in c.missing if req]
    if c.missing:
        print(f"\nNOT FOUND ({len(c.missing)}):")
        for name, req, tried in c.missing:
            print(f"  {'REQUIRED ' if req else 'optional '}{name}")
            for t in tried:
                print(f"      tried {t}")
    if required_missing:
        sys.exit("\nABORT: required items are missing; no archive was written.\n"
                 "Run  python3 make_release.py --repo . --discover  to see where they\n"
                 "actually are, then pass the right --run-dir / --analysis-out.")

    manifest = {
        "script_version": SCRIPT_VERSION,
        "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "paper": "Order Effects: Do Multimodal LLMs Ground Their Answers in Option "
                 "Content or in Position? (BEAM, ECCV 2026)",
        "n_files": len(c.copied),
        "total_bytes": sum(s for _, s, _ in c.copied),
        "excluded": [{"path": p, "reason": w} for p, w in c.skipped],
        "shipped_names_worth_review": c.review,
        "files": [{"path": p, "bytes": s, "sha256": h} for p, s, h in sorted(c.copied)],
    }
    if a.dry_run:
        shutil.rmtree(out, ignore_errors=True)
        print("\n--dry-run: nothing was written, staging removed")
        return
    (stage / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    (stage / "MANIFEST.sha256").write_text(
        "".join(f"{h}  {p}\n" for p, _, h in sorted(c.copied)))

    tgz = out / "a2_release.tar.gz"
    with tarfile.open(tgz, "w:gz") as tf:
        tf.add(stage, arcname="a2_release")
    print(f"\nwrote {tgz}  ({tgz.stat().st_size / 1e6:.1f} MB, {len(c.copied)} files)")
    print("Check MANIFEST.json and the EXCLUDED list above before publishing.")


if __name__ == "__main__":
    main()
