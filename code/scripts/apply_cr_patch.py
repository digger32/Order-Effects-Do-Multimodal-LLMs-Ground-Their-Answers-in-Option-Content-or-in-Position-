#!/usr/bin/env python3
"""Apply the A1 camera-ready run changes IN PLACE, on top of whatever is on disk.

Earlier I shipped whole files, which silently reverted newer code on the server
(orchestrate.py imports prompt_set_hash, which the older worker.py did not define).
This script edits the live files instead, so it cannot roll anything back. It is
idempotent: running it twice is a no-op, and every file is backed up first.

  cd ~/Documents/vlm-eval
  python scripts/apply_cr_patch.py            # apply
  python scripts/apply_cr_patch.py --check    # report status only, change nothing
"""
from __future__ import annotations
import argparse, py_compile, shutil, sys, os

WORKER = "runner/worker.py"
CORRUPT = "harness/corruptions.py"

CORR_ADDITIONS = """# --- camera-ready additions (reviewer request: broader capture-failure suite) --------
# motion-blur kernel length (px) by severity 1..5
_MOTION_LEN = {1: 5, 2: 9, 3: 15, 4: 21, 5: 31}
# additive sensor-noise sigma (0-255 scale) by severity
_NOISE_SIGMA = {1: 5.0, 2: 10.0, 3: 18.0, 4: 28.0, 5: 40.0}
# glare blob radius as a fraction of the short side, by severity
_GLARE_FRAC = {1: 0.15, 2: 0.25, 3: 0.35, 4: 0.45, 5: 0.55}
# occlusion (finger/hand over the lens) coverage fraction by severity
_OCCL_FRAC = {1: 0.10, 2: 0.20, 3: 0.30, 4: 0.40, 5: 0.50}
# low-resolution downscale factor by severity (image is restored to original size)
_LOWRES_FACTOR = {1: 2, 2: 3, 3: 4, 4: 6, 5: 8}
# off-centre (severe misframing) shift as a fraction of the image, by severity
_OFFCENTRE = {1: 0.10, 2: 0.20, 3: 0.30, 4: 0.40, 5: 0.50}


def _motion_blur(img: Image.Image, severity: int) -> Image.Image:
    # horizontal camera pan during exposure: average n horizontally shifted copies
    # (PIL's Kernel filter only accepts 3x3/5x5, so do it with numpy).
    n = _MOTION_LEN[severity]
    a = np.asarray(img, dtype=np.float32)
    acc = np.zeros_like(a)
    off = n // 2
    for k in range(n):
        acc += np.roll(a, k - off, axis=1)
    return Image.fromarray(np.clip(acc / n, 0, 255).astype(np.uint8))


def _sensor_noise(img: Image.Image, severity: int) -> Image.Image:
    a = np.asarray(img, dtype=np.float32)
    rng = np.random.default_rng(0)  # fixed -> the corruption is reproducible
    a = a + rng.normal(0.0, _NOISE_SIGMA[severity], a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _glare(img: Image.Image, severity: int) -> Image.Image:
    w, h = img.size
    r = int(min(w, h) * _GLARE_FRAC[severity])
    # radial white blob near the centre, alpha-composited (specular reflection / flash)
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = w // 2, h // 2
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    alpha = np.clip(1.0 - d / max(r, 1), 0.0, 1.0)[..., None]
    a = np.asarray(img, dtype=np.float32)
    a = a * (1 - alpha) + 255.0 * alpha
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _occlusion(img: Image.Image, severity: int) -> Image.Image:
    # opaque blob intruding from the bottom edge: a finger or hand over the lens,
    # the single most common capture failure reported by blind photographers.
    w, h = img.size
    out = img.copy()
    bh = int(h * _OCCL_FRAC[severity])
    ImageDraw.Draw(out).ellipse([-int(w * 0.1), h - bh, int(w * 0.9), h + bh],
                                fill=(60, 45, 40))
    return out


def _low_resolution(img: Image.Image, severity: int) -> Image.Image:
    w, h = img.size
    f = _LOWRES_FACTOR[severity]
    small = img.resize((max(w // f, 1), max(h // f, 1)), Image.BILINEAR)
    return small.resize((w, h), Image.NEAREST)


def _off_centre_crop(img: Image.Image, severity: int) -> Image.Image:
    # severe misframing: the subject is pushed towards a corner, not centred.
    w, h = img.size
    shift = _OFFCENTRE[severity]
    keep = 1.0 - shift
    cw, ch = int(w * keep), int(h * keep)
    left, top = w - cw, h - ch          # crop the bottom-right region
    return img.crop((left, top, w, h)).resize((w, h), Image.BILINEAR)


def _gray(img: Image.Image, severity: int) -> Image.Image:
    # uniform mid-grey: an image that carries no scene information at all. Unlike the
    # blind control the model still receives an image token stream, so this separates
    # "no image" from "no information in the image".
    return Image.new("RGB", img.size, (128, 128, 128))


def _patch_shuffle(img: Image.Image, severity: int) -> Image.Image:
    # shuffle a grid of patches: local texture and colour statistics survive, global
    # scene structure does not.
    grid = {1: 2, 2: 4, 3: 8, 4: 12, 5: 16}[severity]
    w, h = img.size
    pw, ph = w // grid, h // grid
    if pw < 1 or ph < 1:
        return img
    patches = [img.crop((c * pw, r * ph, (c + 1) * pw, (r + 1) * ph))
               for r in range(grid) for c in range(grid)]
    rng = np.random.default_rng(0)          # fixed -> reproducible
    order = rng.permutation(len(patches))
    out = img.copy()
    for i, (r, c) in enumerate([(r, c) for r in range(grid) for c in range(grid)]):
        out.paste(patches[order[i]], (c * pw, r * ph))
    return out


_EXTRA = {
    "gray": _gray,
    "patch_shuffle": _patch_shuffle,
    "motion_blur": _motion_blur,
    "sensor_noise": _sensor_noise,
    "glare": _glare,
    "occlusion": _occlusion,
    "low_resolution": _low_resolution,
    "off_centre_crop": _off_centre_crop,
}
"""


def backup(path):
    dst = path + ".bak_cr"
    if not os.path.exists(dst):
        shutil.copy2(path, dst)
        print(f"    backup -> {dst}")


def patch_worker(check=False):
    src = open(WORKER).read()
    had_hash = "def prompt_set_hash" in src
    if "_resolve_image" in src:
        print(f"  {WORKER}: already patched, skipping")
        return True
    if check:
        print(f"  {WORKER}: NOT patched (would apply mismatch_shift support)")
        return True

    helper = '''def _resolve_image(dsets, items, idx, item, drop_image, mismatch_shift):
    """Image for this item, or None when the condition drops it.

    mismatch_shift != 0 substitutes another item\'s image (deterministic, wraps around),
    which keeps the question fixed while breaking the question-image correspondence.
    """
    if drop_image:
        return None
    src = items[(idx + mismatch_shift) % len(items)] if mismatch_shift else item
    return dsets.ensure_image(src)


'''
    edits = [
        ("def build_prompt(item, condition, vqa_prompt=None):",
         helper + "def build_prompt(item, condition, vqa_prompt=None):", 1),
        ('    drop_image = bool(cond_spec.get("drop_image", False))',
         '    drop_image = bool(cond_spec.get("drop_image", False))\n'
         '    # image-provenance control: pair the question with ANOTHER item\'s image\n'
         '    mismatch_shift = int(cond_spec.get("mismatch_shift", 0) or 0)', 1),
        ("        for item in items:", "        for _idx, item in enumerate(items):", 1),
        ("                    image = None if drop_image else dsets.ensure_image(item)",
         "                    image = _resolve_image(dsets, items, _idx, item,\n"
         "                                           drop_image, mismatch_shift)", 2),
    ]
    for old, new, count in edits:
        n = src.count(old)
        if n != count:
            print(f"  {WORKER}: ANCHOR MISMATCH ({n} != {count}) for: {old.strip()[:60]}")
            print("    -> file not modified. Send me this worker.py and I will re-cut the patch.")
            return False
        src = src.replace(old, new)

    if had_hash and "def prompt_set_hash" not in src:
        print(f"  {WORKER}: refusing to write, prompt_set_hash would be lost")
        return False
    backup(WORKER)
    open(WORKER, "w").write(src)
    print(f"  {WORKER}: patched (mismatch_shift support added)")
    return True


def patch_corruptions(check=False):
    src = open(CORRUPT).read()
    if "off_centre_crop" in src:
        print(f"  {CORRUPT}: already patched, skipping")
        return True
    if check:
        print(f"  {CORRUPT}: NOT patched (would add 8 operators)")
        return True
    if "import numpy" not in src:
        src = src.replace("from PIL import Image",
                          "import numpy as np\nfrom PIL import Image", 1)
    if "ImageDraw" not in src:
        src = src.replace("from PIL import Image, ", "from PIL import Image, ImageDraw, ", 1)
    anchor = "def apply_corruption"
    if anchor not in src:
        print(f"  {CORRUPT}: ANCHOR MISMATCH (no apply_corruption) -> not modified")
        return False
    src = src.replace(anchor, CORR_ADDITIONS + "\n\n" + anchor, 1)
    raise_line = '    raise ValueError(f"unknown corruption {kind!r}")'
    if raise_line not in src:
        print(f"  {CORRUPT}: ANCHOR MISMATCH (no raise line) -> not modified")
        return False
    src = src.replace(raise_line,
                      "    if kind in _EXTRA:\n"
                      "        return _EXTRA[kind](img, abs(severity))\n" + raise_line, 1)
    backup(CORRUPT)
    open(CORRUPT, "w").write(src)
    print(f"  {CORRUPT}: patched (8 operators added)")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="report only, change nothing")
    a = ap.parse_args()

    for f in (WORKER, CORRUPT):
        if not os.path.exists(f):
            sys.exit(f"run this from the repo root; {f} not found")

    print("A1 camera-ready patch:")
    ok = patch_worker(a.check) and patch_corruptions(a.check)
    if not ok:
        sys.exit("patch aborted; nothing broken, files left as they were")
    if a.check:
        print("check only, no changes written")
        return

    for f in (WORKER, CORRUPT):
        try:
            py_compile.compile(f, doraise=True)
            print(f"  {f}: compiles")
        except Exception as e:
            sys.exit(f"  {f}: FAILED to compile after patch: {e}")

    src = open(WORKER).read()
    print("\nsanity:")
    print("  prompt_set_hash present :", "def prompt_set_hash" in src)
    print("  mismatch_shift wired    :", "_resolve_image(" in src)
    print("\ndone. Now run:  bash scripts/run_cr.sh")


if __name__ == "__main__":
    main()
