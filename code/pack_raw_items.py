#!/usr/bin/env python3
"""Pack the raw `*.items.jsonl` files into archives sized for upload.

The merged run holds roughly 300 MB of raw per-item JSONL across 567 files. Uploading 567
loose files is slow and error-prone, and one archive of everything can exceed what a code
host will accept. This packs them per benchmark, and splits any part that would land above
the size ceiling.

    python3 pack_raw_items.py --run-dir results_final --out raw_items --limit-mb 90

Produces `raw_items/a2_items_<dataset>[_partN].tar.gz`, a `SHA256SUMS` file, and a short
`CONTENTS.txt` naming what is inside each part. Prints the totals so the destination can be
chosen before anything is uploaded.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import tarfile
from collections import defaultdict
from pathlib import Path

SCRIPT_VERSION = "2026-08-09.2"

UID_RX = re.compile(r"^a2__(?P<model>.+?)__(?P<dataset>.+?)__(?P<condition>.+?)__seed(?P<seed>\d+)")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True,
                    help="the MERGED run directory only, never a chunk or pilot directory")
    ap.add_argument("--pattern", default="*.items.jsonl")
    ap.add_argument("--out", default="raw_items")
    ap.add_argument("--limit-mb", type=float, default=90.0,
                    help="ceiling per archive; GitHub refuses single files over 100 MB")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    run = Path(a.run_dir)
    files = sorted(run.glob(a.pattern))
    print(f"pack_raw_items.py {SCRIPT_VERSION}")
    print(f"  run dir {run.resolve()}")
    if not files:
        raise SystemExit(f"no files matched {a.pattern} under {run}")

    groups: dict[str, list[Path]] = defaultdict(list)
    for f in files:
        m = UID_RX.match(f.name)
        groups[m.group("dataset") if m else "other"].append(f)

    print(f"  {len(files)} files, {sum(f.stat().st_size for f in files)/1e6:.1f} MB raw\n")
    print(f"  {'dataset':16s}{'files':>7s}{'raw MB':>10s}")
    for ds, fs in sorted(groups.items()):
        print(f"  {ds:16s}{len(fs):7d}{sum(f.stat().st_size for f in fs)/1e6:10.1f}")

    if a.dry_run:
        print("\n--dry-run: nothing written. Compression usually takes JSONL to a quarter\n"
              "of its raw size, so expect the archives to be well under these figures.")
        return

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for old in sorted(out.glob("a2_items_*.tar.gz")):
        old.unlink()                       # stale parts from a run with another ceiling

    # Measure the compression ratio on one real file rather than assuming one, then fill
    # each part by RAW size against that budget. The first version rebuilt the archive
    # after every file to test the limit, which is quadratic and would have recompressed
    # 300 MB several hundred times.
    probe = out / "_probe.tar.gz"
    with tarfile.open(probe, "w:gz") as tf:
        tf.add(files[0], arcname=files[0].name)
    ratio = probe.stat().st_size / max(files[0].stat().st_size, 1)
    probe.unlink()
    budget = (a.limit_mb * 1e6) / max(ratio, 1e-6)
    print(f"\n  measured compression {ratio:.3f} on {files[0].name}")
    print(f"  raw budget per part {budget/1e6:.0f} MB -> about {a.limit_mb:.0f} MB packed")

    made: list[Path] = []
    contents: list[str] = []
    for ds, fs in sorted(groups.items()):
        parts: list[list[Path]] = [[]]
        acc = 0.0
        for f in fs:
            size = f.stat().st_size
            if parts[-1] and acc + size > budget:
                parts.append([])
                acc = 0.0
            parts[-1].append(f)
            acc += size
        for n, members in enumerate(parts, 1):
            name = f"a2_items_{ds}.tar.gz" if len(parts) == 1 \
                else f"a2_items_{ds}_part{n}of{len(parts)}.tar.gz"
            tgz = out / name
            with tarfile.open(tgz, "w:gz") as tf:
                for m in members:
                    tf.add(m, arcname=f"{ds}/{m.name}")
            made.append(tgz)
            mb = tgz.stat().st_size / 1e6
            over = "  OVER THE CEILING" if mb > a.limit_mb else ""
            contents.append(f"{name}: {len(members)} files, {mb:.1f} MB")
            print(f"  wrote {name:44s}{mb:7.1f} MB  {len(members):4d} files{over}")

    if any(m.stat().st_size > a.limit_mb * 1e6 for m in made):
        print("\n  At least one part came out above the ceiling because compression varied\n"
              "  between files. Re-run with a lower --limit-mb.")

    (out / "SHA256SUMS").write_text(
        "".join(f"{sha256(m)}  {m.name}\n" for m in sorted(made)))
    (out / "CONTENTS.txt").write_text(
        f"pack_raw_items.py {SCRIPT_VERSION}\n"
        f"source: {run.resolve()}\n"
        f"{len(files)} raw files, {sum(f.stat().st_size for f in files)/1e6:.1f} MB\n\n"
        + "\n".join(contents) + "\n")

    total = sum(m.stat().st_size for m in made)
    print(f"\n{len(made)} archive(s), {total/1e6:.1f} MB total, in {out}/")
    print("SHA256SUMS and CONTENTS.txt written beside them.")
    if total > 1e9:
        print("Over 1 GB in total: use a data host such as Zenodo and cite the DOI.")


if __name__ == "__main__":
    main()
