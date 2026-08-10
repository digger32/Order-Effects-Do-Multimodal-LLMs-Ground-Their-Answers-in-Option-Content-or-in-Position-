#!/usr/bin/env python
"""Pre-fetch A2 datasets into the HuggingFace cache so the real run has no network.

  MMMU (val)       : MMMU/MMMU            — accept terms on the HF page once.
  MMBench (dev)    : lmms-lab/MMBench
  SEED-Bench       : lmms-lab/SEED-Bench

These are pulled via `datasets`, so you need:
    hf auth login                 # once; new `hf` CLI (huggingface-cli is deprecated)
Run:  python -m data.download_a2
"""
from __future__ import annotations
import sys


def main():
    from datasets import load_dataset, get_dataset_config_names

    print("MMMU/MMMU (validation) — pulling all subjects ...")
    for subj in get_dataset_config_names("MMMU/MMMU"):
        load_dataset("MMMU/MMMU", subj, split="validation")
        print(f"  cached {subj}")

    print("lmms-lab/MMBench (dev, en) ...")
    load_dataset("lmms-lab/MMBench", "en", split="dev")

    print("lmms-lab/SEED-Bench (test) ...")
    load_dataset("lmms-lab/SEED-Bench", split="test")

    print("done. All three are now in the HF cache for offline runs "
          "(set HF_DATASETS_OFFLINE=1 during the real run).")


if __name__ == "__main__":
    sys.exit(main())
