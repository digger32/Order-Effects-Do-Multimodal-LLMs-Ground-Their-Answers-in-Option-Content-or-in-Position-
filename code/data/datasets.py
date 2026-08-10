"""Unified dataset loaders. Every loader yields item dicts with a common schema:

    {
      "id":       str,                # stable unique id within the dataset/split
      "image":    PIL.Image | None,   # None for text-only / blind condition handled later
      "image_path": str | None,
      "question": str,
      "options":  list[str] | None,   # MCQ options (None for open-ended VQA)
      "answer":   str | list[str],    # gt letter (MCQ) or list of human answers (VQA)
      "mcq":      bool,
    }

Paths assume `download_a1.py` / `download_a2.py` have populated ./datasets/.
Fill any TODO marked with the exact field names once you have peeked at the real files
(every public release names columns slightly differently).
"""
from __future__ import annotations
import glob
import ast
import json
import io
import os
import random
from PIL import Image, ImageFile

DATA_ROOT = os.environ.get("VLM_DATA_ROOT", "datasets")

# --- image-memory safety -----------------------------------------------------
# Some public benchmarks ship the occasional enormous source photo (SEED-Bench has
# images >90 Mpx). Decoding one at full resolution can exhaust RAM on a small box and
# get the process OOM-killed, and PIL otherwise raises a DecompressionBomb error. We
# bound our own memory instead: disable the bomb guard (we cap size ourselves) and
# tolerate slightly truncated files, then downscale every image to a sane long edge
# before it reaches the model.
Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True
MAX_IMAGE_SIDE = int(os.environ.get("VLM_MAX_IMAGE_SIDE", "1536"))


def safe_image(img):
    """Return an RGB PIL image whose long edge is <= MAX_IMAGE_SIDE, decoding at reduced
    resolution where the codec allows (JPEG draft mode) so a pathologically large image
    cannot exhaust memory. A no-op in size terms for already-small images."""
    if img is None:
        return None
    try:                       # JPEG: ask the decoder to produce a reduced-size image,
        img.draft("RGB", (MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))   # avoiding a full decode
    except Exception:
        pass
    img = img.convert("RGB")
    if max(img.size) > MAX_IMAGE_SIDE:
        img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.LANCZOS)
    return img


def _no_decode(ds):
    """Disable HuggingFace `datasets` auto-decoding of image columns, so iterating the
    dataset yields the raw {bytes, path} dict instead of a PIL image. This fixes a hard hang:
    `datasets` decodes every image while formatting a row, and one corrupt SEED-Bench image
    sends PIL.ImageFile.load into an unbounded stall during the reservoir pass (before our
    safe_image runs). With decode off, iteration is pure metadata; we decode each image
    ourselves, per item, in ensure_image (bounded and downscaled by safe_image).

    The `decode` flag is flipped IN PLACE on the feature objects, not via cast_column: a cast
    rewrites the whole Arrow table and `combine_chunks()` overflows the 32-bit offset on
    SEED-Bench's multi-GB image column (ArrowInvalid: offset overflow). Mutating the feature
    changes only how rows are formatted on access, touching no data."""
    import datasets as _H
    for feat in ds._info.features.values():
        if isinstance(feat, _H.Image):
            feat.decode = False
        elif isinstance(feat, _H.Sequence) and isinstance(getattr(feat, "feature", None), _H.Image):
            feat.feature.decode = False
        elif isinstance(feat, list) and feat and isinstance(feat[0], _H.Image):
            feat[0].decode = False
    return ds


def _decode_field(field):
    """Turn a raw HF image field (a {'bytes','path'} dict, a list of them, raw bytes, or an
    already-decoded PIL image from a loader that still auto-decodes) into a PIL image.
    Decoding happens HERE, per item, not during dataset iteration, so a slow or corrupt image
    cannot hang the reservoir; LOAD_TRUNCATED_IMAGES (set above) lets a slightly damaged file
    load instead of stalling. Returns None on a genuinely undecodable image, so that one bad
    picture makes a single item answered-without-image rather than crashing the whole unit."""
    if field is None:
        return None
    if isinstance(field, list):
        field = field[0] if field else None
        if field is None:
            return None
    if isinstance(field, Image.Image):
        return field
    try:
        if isinstance(field, dict):
            if field.get("bytes"):
                return Image.open(io.BytesIO(field["bytes"]))
            if field.get("path"):
                return Image.open(field["path"])
            return None
        if isinstance(field, (bytes, bytearray)):
            return Image.open(io.BytesIO(bytes(field)))
    except Exception as e:
        print(f"  [image] undecodable, answering without it: {type(e).__name__}: {e}")
        return None
    return None


# ----------------------------------------------------------------- A1 loaders
def _resolve_vizwiz_paths(root, split):
    """VizWiz zips extract differently across mirrors. Find the annotations json and
    the image directory among the likely candidates."""
    ann_cands = [os.path.join(root, "Annotations", f"{split}.json"),
                 os.path.join(root, f"{split}.json"),
                 os.path.join(root, "annotations", f"{split}.json")]
    ann_path = next((p for p in ann_cands if os.path.exists(p)), None)
    if ann_path is None:
        hits = glob.glob(os.path.join(root, "**", f"{split}.json"), recursive=True)
        ann_path = hits[0] if hits else ann_cands[0]
    # probe image dir using the first annotation's filename
    first_img = json.load(open(ann_path))[0]["image"]
    img_cands = [os.path.join(root, split), root,
                 os.path.join(root, split, split), os.path.join(root, "images", split)]
    img_dir = next((d for d in img_cands
                    if os.path.exists(os.path.join(d, first_img))), None)
    if img_dir is None:
        hits = glob.glob(os.path.join(root, "**", first_img), recursive=True)
        img_dir = os.path.dirname(hits[0]) if hits else os.path.join(root, split)
    return ann_path, img_dir


def load_vizwiz(split="val", max_items=None, seed=0):
    """VizWiz-VQA. val split has public answers; test answers are hidden.
    Record fields: image (filename), question, answers[].answer, answer_type, answerable."""
    root = os.path.join(DATA_ROOT, "vizwiz")
    ann_path, img_dir = _resolve_vizwiz_paths(root, split)
    ann = json.load(open(ann_path))
    items = []
    for q in ann:
        items.append({
            "id": f"vizwiz_{split}_{q['image']}",
            "image": None,
            "image_path": os.path.join(img_dir, q["image"]),
            "question": q["question"],
            "options": None,
            "answer": [a["answer"] for a in q.get("answers", [])],
            "mcq": False,
        })
    return _subsample(items, max_items, seed)


def load_vqav2(split="val", max_items=None, seed=0):
    """VQA v2. Images = COCO val2014. Open-ended."""
    root = os.path.join(DATA_ROOT, "vqav2")
    ques = json.load(open(os.path.join(
        root, f"v2_OpenEnded_mscoco_{split}2014_questions.json")))["questions"]
    anns = json.load(open(os.path.join(
        root, f"v2_mscoco_{split}2014_annotations.json")))["annotations"]
    ans_by_q = {a["question_id"]: a for a in anns}
    img_dir = os.path.join(root, f"{split}2014")
    items = []
    for q in ques:
        a = ans_by_q.get(q["question_id"])
        if a is None:
            continue
        fname = f"COCO_{split}2014_{q['image_id']:012d}.jpg"
        items.append({
            "id": f"vqav2_{split}_{q['question_id']}",
            "image": None,
            "image_path": os.path.join(img_dir, fname),
            "question": q["question"],
            "options": None,
            "answer": [x["answer"] for x in a["answers"]],
            "mcq": False,
        })
    return _subsample(items, max_items, seed)


# ----------------------------------------------------------------- A2 loaders
def load_mmmu(split="validation", max_items=None, seed=0):
    """MMMU via HF `datasets`. Mixed MCQ/open; we keep MCQ items for permutation work.
    Robust to the single-quote option repr and to a single malformed subject. Fails LOUDLY
    if it would yield zero items, so a broken HF access can never masquerade as a completed
    unit with n_total=0 (the failure mode that wiped the first MMMU run)."""
    from datasets import load_dataset, get_dataset_config_names
    split = {"val": "validation", "valid": "validation"}.get(split, split)
    subjects = get_dataset_config_names("MMMU/MMMU")
    if not subjects:
        raise RuntimeError("[mmmu] get_dataset_config_names('MMMU/MMMU') returned no "
                           "subjects — check HF network access / auth for MMMU/MMMU")
    counters = {"subj_ok": 0, "seen": 0, "mcq": 0}

    def gen():
        for subj in subjects:
            try:
                ds = load_dataset("MMMU/MMMU", subj, split=split)
            except Exception as e:            # a corrupt cached shard must not kill all
                print(f"  [mmmu] skipping subject {subj}: {e!r}")
                continue
            counters["subj_ok"] += 1
            for i, ex in enumerate(ds):
                counters["seen"] += 1
                opts = _parse_option_list(ex.get("options"))
                if not opts:                  # open-ended -> not for the permutation driver
                    continue
                counters["mcq"] += 1
                yield {
                    "id": f"mmmu_{subj}_{split}_{i}",
                    "image": ex.get("image_1"),
                    "image_path": None,
                    "question": ex["question"],
                    "options": list(opts),
                    "answer": ex["answer"],   # letter
                    "mcq": True,
                }

    items = _reservoir(gen(), max_items, seed)
    if not items:
        raise RuntimeError(
            f"[mmmu] loaded 0 MCQ items (subjects={len(subjects)}, "
            f"subjects_loaded={counters['subj_ok']}, examples_seen={counters['seen']}, "
            f"mcq_parsed={counters['mcq']}, split={split!r}). Likely causes: HF access "
            f"failed for every subject, or the 'options' field format changed.")
    return items


def load_mmbench(split="dev", max_items=None, seed=0):
    """MMBench dev has public answers (test is server-side)."""
    from datasets import load_dataset
    ds = load_dataset("lmms-lab/MMBench", "en", split=split)

    def gen():
        for i, ex in enumerate(ds):
            opts = [ex[k] for k in ("A", "B", "C", "D") if ex.get(k) not in (None, "")]
            yield {
                "id": f"mmbench_{split}_{ex.get('index', i)}",
                "image": ex["image"],
                "image_path": None,
                "question": ex["question"] + (("\n" + ex["hint"]) if ex.get("hint") else ""),
                "options": opts,
                "answer": ex["answer"],
                "mcq": True,
            }

    return _reservoir(gen(), max_items, seed)


def load_seedbench(split="test_img", max_items=None, seed=0):
    """SEED-Bench image part. MCQ with 4 options. Streamed + reservoir-sampled so the
    full ~14k-image split is never held in memory at once."""
    from datasets import load_dataset
    ds = load_dataset("lmms-lab/SEED-Bench", split="test")
    ds = _no_decode(ds)          # decode images ourselves (see _no_decode): fixes the PIL hang

    def gen():
        for i, ex in enumerate(ds):
            if ex.get("data_type") not in (None, "image"):
                continue
            opts = [ex.get("choice_a"), ex.get("choice_b"),
                    ex.get("choice_c"), ex.get("choice_d")]
            opts = [o for o in opts if o is not None]
            yield {
                "id": f"seed_{ex.get('question_id', i)}",
                "image": ex["image"],          # raw (decode disabled); decoded in ensure_image
                "image_path": None,
                "question": ex["question"],
                "options": opts,
                "answer": ex["answer"],     # letter
                "mcq": True,
            }

    # Item SELECTION must be identical across every unit of the dataset, so that the same
    # items are compared under all permutation seeds; only the option ORDER varies by the
    # permutation seed (applied later in the worker). Using the permutation seed here would
    # subsample a DIFFERENT 6000 items per seed and break per-item consistency metrics.
    return _reservoir(gen(), max_items, SELECTION_SEED)


# ----------------------------------------------------------------- helpers
SELECTION_SEED = 12345          # fixed, decoupled from the per-unit permutation seed
_LOADERS = {
    "vizwiz": load_vizwiz, "vqav2": load_vqav2,
    "mmmu": load_mmmu, "mmbench": load_mmbench, "seedbench": load_seedbench,
}


def get_loader(name):
    return _LOADERS[name]


def _subsample(items, max_items, seed):
    if max_items is not None and len(items) > max_items:
        rng = random.Random(seed)
        items = rng.sample(items, max_items)
    return items


def _reservoir(gen, max_items, seed):
    """Memory-light random subsample of a stream: keep at most `max_items` items without
    ever holding the whole dataset in RAM. This is what stops a big benchmark (SEED-Bench
    materialises ~14k encoded images) from OOM-killing the process on a small box: only
    the kept sample is retained, the rest is streamed past and freed. Deterministic in
    `seed`, so the subset is reproducible."""
    if max_items is None:
        return list(gen)
    rng = random.Random(seed)
    keep = []
    for i, x in enumerate(gen):
        if i < max_items:
            keep.append(x)
        else:
            j = rng.randint(0, i)
            if j < max_items:
                keep[j] = x
    return keep


def _parse_option_list(opts):
    """MMMU stores options as a Python-list repr with single quotes ("['a', 'b']"),
    which is NOT valid JSON. Parse robustly: literal_eval first (handles the repr), then
    JSON as a fallback, else treat as unparseable (open-ended item -> skipped upstream)."""
    if not isinstance(opts, str):
        return opts
    for parse in (ast.literal_eval, json.loads):
        try:
            val = parse(opts)
            if isinstance(val, (list, tuple)):
                return list(val)
        except (ValueError, SyntaxError, json.JSONDecodeError):
            continue
    return None


def ensure_image(item):
    """Load and size-bound the image. Downscales large images so a single enormous photo
    cannot exhaust memory (see safe_image)."""
    if item["image"] is not None:
        return safe_image(_decode_field(item["image"]))
    if item["image_path"]:
        return safe_image(Image.open(item["image_path"]))
    return None
