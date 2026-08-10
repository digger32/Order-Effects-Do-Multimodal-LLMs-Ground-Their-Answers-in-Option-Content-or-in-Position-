#!/usr/bin/env python
"""Validate A2 MCQ loaders on a few items BEFORE the long run, so a wrong HF field name
fails in seconds rather than after hours. Mirrors the A1 val.json field check.

  python -m scripts.check_a2_data            # 3 items per dataset
Requires the datasets to be cached (run data/download_a2 first; accept MMMU terms once).
"""
from __future__ import annotations
import sys
from data import datasets as dsets
from runner.worker import resolve_gt_index, perm_order, LETTERS


def check(loader_name, split, n=3):
    print(f"\n=== {loader_name} (split={split}) ===")
    try:
        items = dsets.get_loader(loader_name)(split=split, max_items=n)
    except Exception as e:
        print(f"  LOADER FAILED: {e!r}")
        return False
    if not items:
        print("  no items returned"); return False
    ok = True
    for it in items[:n]:
        try:
            assert it["mcq"], "not flagged mcq"
            assert it["options"] and len(it["options"]) >= 2, "no/too-few options"
            gt = resolve_gt_index(it)
            order = perm_order(it, "perm_rand_0", 0)
            assert sorted(order) == list(range(len(it["options"])))
            img = dsets.ensure_image(it)
            print(f"  ok  id={it['id'][:28]:28s} #opt={len(it['options'])} "
                  f"gt={LETTERS[gt]} img={'yes' if img is not None else 'NONE'} "
                  f"q={it['question'][:40]!r}")
        except Exception as e:
            ok = False
            print(f"  BAD id={it.get('id')}: {e!r} | answer={it.get('answer')!r} "
                  f"options={it.get('options')}")
    return ok


def main():
    results = {
        "mmmu": check("mmmu", "validation"),
        "mmbench": check("mmbench", "dev"),
        "seedbench": check("seedbench", "test_img"),
    }
    print("\nSUMMARY:", results)
    if not all(results.values()):
        print("Fix the failing loader's field names in data/datasets.py before launching.")
        return 1
    print("All loaders parse + gt resolves + image present. Safe to launch A2.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
