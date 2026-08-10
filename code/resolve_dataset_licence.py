#!/usr/bin/env python3
"""Resolve the licence of the two benchmark datasets, and say exactly how it was resolved.

WHY A SEPARATE TOOL. The models resolve from the local cache because `from_pretrained`
downloads the whole repository, `README.md` included, and the licence lives in that file's
YAML front matter. `load_dataset` downloads only the data files, so the card is never
written to disk. No amount of re-running a cache-based lookup will ever find it. The licence
therefore has to come over the network, and it has to get there without the offline
machinery in `huggingface_hub` blocking the call.

Four independent routes are tried in order, and the one that answered is reported:
  1. hub cache            models--/datasets-- snapshot README (works for models, rarely datasets)
  2. datasets-library cache  ~/.cache/huggingface/datasets/<repo>/... for a stored README
  3. Hub API              huggingface_hub, with the offline switches cleared for the call
  4. plain HTTPS          urllib GET of the raw README, bypassing huggingface_hub entirely

Route 4 exists because it depends on nothing but a socket: if the machine has network, it
answers, whatever HF_HUB_OFFLINE happens to be set to.

Run:  python3 resolve_dataset_licence.py
      python3 resolve_dataset_licence.py --repos lmms-lab/MMBench lmms-lab/SEED-Bench
"""
from __future__ import annotations
import argparse, json, os, re, sys, urllib.error, urllib.request
from pathlib import Path

DEFAULT_REPOS = ["lmms-lab/MMBench", "lmms-lab/SEED-Bench"]
NEED = "NEED-VERIFY"
TIMEOUT = 20


def parse_front_matter(text: str) -> dict:
    m = re.match(r"\s*---\s*\n(.*?)\n---\s*\n", text, re.S)
    if not m:
        return {}
    out = {}
    for line in m.group(1).splitlines():
        km = re.match(r"^([A-Za-z_][\w-]*):\s*(.*)$", line)
        if km:
            out[km.group(1).strip()] = km.group(2).strip().strip("'\"")
    return out


def pick(fm: dict) -> tuple[str, str, str]:
    lic = fm.get("license")
    name = fm.get("license_name", "")
    if not lic:
        return "", name, fm.get("license_link", "")
    shown = name if (str(lic).lower() == "other" and name) else lic
    return str(shown), str(name), str(fm.get("license_link", ""))


# ---------------------------------------------------------------- route 1
def route_hub_cache(repo: str) -> tuple[str, str]:
    root = os.environ.get("HF_HUB_CACHE")
    base = Path(root) if root else Path(os.environ.get("HF_HOME",
                Path.home() / ".cache" / "huggingface")) / "hub"
    d = base / ("datasets--" + repo.replace("/", "--"))
    if not d.is_dir():
        return "", "hub cache: no such directory"
    for readme in d.glob("snapshots/*/README.md"):
        lic, _, _ = pick(parse_front_matter(readme.read_text(errors="replace")))
        if lic:
            return lic, f"hub cache README ({readme})"
    return "", "hub cache: snapshot present but no README with a licence"


# ---------------------------------------------------------------- route 2
def route_datasets_cache(repo: str) -> tuple[str, str]:
    base = Path(os.environ.get("HF_DATASETS_CACHE",
                Path.home() / ".cache" / "huggingface" / "datasets"))
    if not base.is_dir():
        return "", "datasets cache: directory absent"
    slug = repo.replace("/", "___").replace("-", "_").lower()
    cands = [p for p in base.iterdir() if p.name.lower().replace("-", "_") == slug]
    if not cands:
        cands = [p for p in base.iterdir()
                 if repo.split("/")[-1].lower().replace("-", "") in
                 p.name.lower().replace("-", "").replace("_", "")]
    for c in cands:
        for readme in list(c.rglob("README.md"))[:5]:
            lic, _, _ = pick(parse_front_matter(readme.read_text(errors="replace")))
            if lic:
                return lic, f"datasets cache README ({readme})"
    return "", f"datasets cache: {len(cands)} matching dir(s), none with a licence in a README"


# ---------------------------------------------------------------- route 3
def route_hub_api(repo: str) -> tuple[str, str]:
    saved = {k: os.environ.get(k) for k in
             ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE")}
    try:
        for k in saved:
            os.environ.pop(k, None)
        import huggingface_hub as hh
        if hasattr(hh, "constants"):
            hh.constants.HF_HUB_OFFLINE = False
        cd = hh.HfApi().dataset_info(repo).card_data
        data = cd.to_dict() if hasattr(cd, "to_dict") else dict(cd or {})
        lic, _, _ = pick(data)
        if lic:
            return lic, "Hub API card metadata"
        return "", "Hub API: card declares no licence field"
    except Exception as e:
        return "", f"Hub API failed ({type(e).__name__}: {e})"[:140]
    finally:
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v


# ---------------------------------------------------------------- route 4
def route_https(repo: str) -> tuple[str, str]:
    """Fetch the raw card over plain HTTPS. Depends on nothing but a socket, so the
    huggingface_hub offline switches cannot suppress it."""
    url = f"https://huggingface.co/datasets/{repo}/raw/main/README.md"
    req = urllib.request.Request(url, headers={"User-Agent": "a2-asset-attribution/1.0"})
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        req.add_header("Authorization", f"Bearer {tok}")
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            body = r.read().decode("utf-8", "replace")
        lic, _, _ = pick(parse_front_matter(body))
        if lic:
            return lic, f"raw README over HTTPS ({url})"
        return "", "raw README fetched but it declares no licence field"
    except urllib.error.HTTPError as e:
        return "", f"HTTPS {e.code} for {url}"
    except Exception as e:
        return "", f"HTTPS failed ({type(e).__name__}: {e})"[:140]


ROUTES = [("hub cache", route_hub_cache), ("datasets cache", route_datasets_cache),
          ("Hub API", route_hub_api), ("plain HTTPS", route_https)]


def resolve(repo: str) -> dict:
    attempts = []
    for label, fn in ROUTES:
        lic, note = fn(repo)
        attempts.append({"route": label, "licence": lic or None, "note": note})
        if lic:
            return {"repo": repo, "licence": lic, "resolved_by": label,
                    "attempts": attempts}
    return {"repo": repo, "licence": NEED, "resolved_by": None, "attempts": attempts}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", nargs="*", default=DEFAULT_REPOS)
    ap.add_argument("--out", default="analysis/out_a2_final")
    a = ap.parse_args()

    results = []
    for repo in a.repos:
        r = resolve(repo)
        results.append(r)
        print(f"\n=== {repo} ===")
        for at in r["attempts"]:
            mark = "OK  " if at["licence"] else "--  "
            print(f"  {mark}{at['route']:16s} {at['licence'] or ''}  {at['note']}")
        if r["licence"] != NEED:
            print(f"  RESOLVED: {r['licence']}  (via {r['resolved_by']})")
        else:
            print("  UNRESOLVED by every route.")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "dataset_licence_resolution.json").write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out}/dataset_licence_resolution.json")

    done = {r["repo"]: r["licence"] for r in results if r["licence"] != NEED}
    if done:
        print("\nTo write these into the tables, run:")
        for repo, lic in done.items():
            print(f"  python3 set_dataset_licence.py '{repo}' '{lic}'")
    left = [r["repo"] for r in results if r["licence"] == NEED]
    if left:
        print(f"\nStill unresolved: {left}")
        print("If every route reports a network failure the machine simply has no route to")
        print("huggingface.co, and the honest write-up is the fallback paragraph already")
        print("prepared in paper/assets.tex. If instead a route fetched the card and found")
        print("no licence field, that is the answer: the mirror declares none.")


if __name__ == "__main__":
    main()
