"""Download COCO val2017 & WeDetect checkpoints and build leak-free evaluation/training splits.

All split decisions are deterministic (seed=42) and written to `data/splits/`
so every baseline and improved experiment evaluates on identical images and ground truth.
"""

from __future__ import annotations

import json
import os
import random
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import yaml
from huggingface_hub import hf_hub_download

from src.baseline.wedetect_model import COCO_CLASSES_EN, COCO_CLASSES_ZH, COCO_ID_MAP


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"[download] Cached: {dest}")
        return dest
    print(f"[download] Fetching {url} -> {dest} ...")
    urllib.request.urlretrieve(url, str(dest))
    return dest


def ensure_coco_val2017(data_root: Path, cfg: dict) -> Tuple[Path, Path]:
    """Ensure COCO val2017 images and instances_val2017.json exist."""
    img_dir = data_root / "val2017"
    ann_file = data_root / "annotations" / "instances_val2017.json"

    if not img_dir.exists() or len(list(img_dir.glob("*.jpg"))) < 4900:
        zip_path = data_root / "val2017.zip"
        download_file(cfg["dataset"]["coco_val_url"], zip_path)
        print(f"[extract] Extracting {zip_path} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_root)
        zip_path.unlink(missing_ok=True)

    if not ann_file.exists():
        zip_path = data_root / "annotations_trainval2017.zip"
        download_file(cfg["dataset"]["coco_ann_url"], zip_path)
        print(f"[extract] Extracting instances_val2017.json ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                if member.endswith("instances_val2017.json"):
                    zf.extract(member, data_root)
        zip_path.unlink(missing_ok=True)

    return img_dir, ann_file


def ensure_wedetect_checkpoint(checkpoints_dir: Path, cfg: dict) -> Path:
    """Download official WeDetect pretrained weights from Hugging Face."""
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    ckpt_name = cfg["baseline"]["checkpoint_name"]
    local_path = checkpoints_dir / ckpt_name
    if local_path.exists() and local_path.stat().st_size > 10_000_000:
        print(f"[checkpoint] Cached: {local_path}")
        return local_path
    print(f"[checkpoint] Downloading {ckpt_name} from {cfg['baseline']['hf_repo']} ...")
    downloaded = hf_hub_download(
        repo_id=cfg["baseline"]["hf_repo"],
        filename=ckpt_name,
        local_dir=str(checkpoints_dir),
    )
    return Path(downloaded)


def _write_coco_subset(raw_coco: dict, selected_img_ids: Set[int], out_path: Path, allowed_cat_ids: Set[int] | None = None):
    images = [img for img in raw_coco["images"] if img["id"] in selected_img_ids]
    anns = [
        ann
        for ann in raw_coco["annotations"]
        if ann["image_id"] in selected_img_ids and (allowed_cat_ids is None or ann["category_id"] in allowed_cat_ids)
    ]
    cats = raw_coco["categories"] if allowed_cat_ids is None else [c for c in raw_coco["categories"] if c["id"] in allowed_cat_ids]
    subset = {
        "info": raw_coco.get("info", {}),
        "licenses": raw_coco.get("licenses", []),
        "images": images,
        "annotations": anns,
        "categories": cats,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(subset, f)
    print(f"[splits] Wrote {out_path} ({len(images)} images, {len(anns)} annotations, {len(cats)} categories)")


def build_disjoint_splits(ann_file: Path, splits_dir: Path, cfg: dict) -> dict:
    """Create strictly disjoint train_adapt, eval_clean, eval_small_crowd, and unseen20 splits."""
    rng = random.Random(cfg["project"]["seed"])
    with open(ann_file, "r", encoding="utf-8") as f:
        raw_coco = json.load(f)

    # Map image -> annotations & categories
    img_to_anns: Dict[int, List[dict]] = defaultdict(list)
    cat_to_imgs: Dict[int, List[int]] = defaultdict(list)
    for ann in raw_coco["annotations"]:
        if ann.get("iscrowd", 0) == 0:
            img_to_anns[ann["image_id"]].append(ann)
    for img_id, anns in img_to_anns.items():
        for cid in {a["category_id"] for a in anns}:
            cat_to_imgs[cid].append(img_id)

    valid_img_ids = sorted(img_to_anns.keys())
    rng.shuffle(valid_img_ids)

    # 1. Strictly disjoint adapter training pool (800 images)
    n_train = cfg["dataset"]["num_train_adapt"]
    train_ids = sorted(valid_img_ids[:n_train])
    train_set = set(train_ids)
    eval_pool = [iid for iid in valid_img_ids if iid not in train_set]
    eval_pool_set = set(eval_pool)

    # 2. Stratified eval_clean (500 images) covering all 80 COCO classes
    n_eval_clean = cfg["dataset"]["num_eval_clean"]
    eval_clean_set: Set[int] = set()
    # First ensure at least 4 images per category (rarest categories first)
    cats_by_freq = sorted(cat_to_imgs.keys(), key=lambda c: len(cat_to_imgs[c]))
    for cid in cats_by_freq:
        candidates = [iid for iid in cat_to_imgs[cid] if iid in eval_pool_set and iid not in eval_clean_set]
        rng.shuffle(candidates)
        for iid in candidates[:4]:
            if len(eval_clean_set) < n_eval_clean:
                eval_clean_set.add(iid)
    # Fill remaining slots uniformly from eval_pool
    remaining = [iid for iid in eval_pool if iid not in eval_clean_set]
    rng.shuffle(remaining)
    for iid in remaining:
        if len(eval_clean_set) >= n_eval_clean:
            break
        eval_clean_set.add(iid)
    eval_clean_ids = sorted(eval_clean_set)

    # 3. Hard Small-Object & Dense-Crowd subset (250 images from non-train pool)
    n_small_crowd = cfg["dataset"]["num_eval_small_crowd"]
    hard_candidates = []
    for iid in eval_pool:
        anns = img_to_anns[iid]
        n_small = sum(1 for a in anns if a["area"] < 32.0 * 32.0)
        n_total = len(anns)
        if n_small >= 3 or n_total >= 10:
            hard_candidates.append((n_small * 2 + n_total, iid))
    hard_candidates.sort(key=lambda x: (-x[0], x[1]))
    eval_small_crowd_ids = sorted([iid for _, iid in hard_candidates[:n_small_crowd]])

    # 4. Zero-shot unseen 20 COCO classes subset on eval_clean
    unseen_indices = list(cfg["dataset"]["unseen_coco_indices"])
    unseen_cat_ids = {COCO_ID_MAP[i] for i in unseen_indices}
    seen_indices = [i for i in range(80) if i not in set(unseen_indices)]

    # Verify zero train/eval overlap
    assert len(train_set.intersection(eval_clean_set)) == 0, "Train/eval_clean leakage detected!"
    assert len(train_set.intersection(set(eval_small_crowd_ids))) == 0, "Train/eval_small_crowd leakage detected!"

    splits_dir.mkdir(parents=True, exist_ok=True)
    _write_coco_subset(raw_coco, eval_clean_set, splits_dir / "coco_eval_clean.json")
    _write_coco_subset(raw_coco, set(eval_small_crowd_ids), splits_dir / "coco_eval_small_crowd.json")
    _write_coco_subset(raw_coco, eval_clean_set, splits_dir / "coco_eval_unseen20.json", allowed_cat_ids=unseen_cat_ids)

    manifest = {
        "seed": cfg["project"]["seed"],
        "train_adapt_ids": train_ids,
        "eval_clean_ids": eval_clean_ids,
        "eval_small_crowd_ids": eval_small_crowd_ids,
        "seen_coco_indices": seen_indices,
        "unseen_coco_indices": unseen_indices,
        "unseen_coco_names_en": [COCO_CLASSES_EN[i] for i in unseen_indices],
        "unseen_coco_names_zh": [COCO_CLASSES_ZH[i] for i in unseen_indices],
        "stats": {
            "num_train_adapt": len(train_ids),
            "num_eval_clean": len(eval_clean_ids),
            "num_eval_small_crowd": len(eval_small_crowd_ids),
            "num_seen_classes": len(seen_indices),
            "num_unseen_classes": len(unseen_indices),
        },
    }
    manifest_path = splits_dir / "splits_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"[splits] Saved manifest to {manifest_path}")
    return manifest


def build_leakfree_bilingual_pairs(texts_dir: Path, unseen_coco_indices: List[int]) -> Tuple[List[Tuple[str, str]], dict]:
    """Build (English, Chinese) concept pairs from LVIS-1203 + 60 seen COCO classes.

    Strictly removes any LVIS concept whose English or Chinese string matches or overlaps
    with the 20 held-out zero-shot COCO evaluation classes to guarantee zero leakage.
    """
    with open(texts_dir / "lvis_v1_class_texts.json", "r", encoding="utf-8") as f:
        lvis_en = json.load(f)
    with open(texts_dir / "lvis_v1_zh_class_texts.json", "r", encoding="utf-8") as f:
        lvis_zh = json.load(f)

    unseen_set = set(unseen_coco_indices)
    banned_en = {COCO_CLASSES_EN[i].lower().strip() for i in unseen_set}
    banned_zh = {COCO_CLASSES_ZH[i].strip() for i in unseen_set}
    # Add singular/root tokens of banned classes for strict substring filtering
    banned_tokens = set()
    for name in banned_en:
        banned_tokens.add(name)
        for tok in name.replace("_", " ").split():
            if len(tok) >= 3:
                banned_tokens.add(tok)

    def _is_banned(en_str: str, zh_str: str) -> bool:
        en_norm = en_str.lower().replace("_", " ").strip()
        zh_norm = zh_str.strip()
        if en_norm in banned_en or zh_norm in banned_zh:
            return True
        for b in banned_en:
            if b in en_norm or en_norm in b:
                return True
        for b_zh in banned_zh:
            if len(b_zh) >= 2 and (b_zh in zh_norm or zh_norm in b_zh):
                return True
        en_words = set(en_norm.split())
        if en_words.intersection(banned_tokens):
            return True
        return False

    pairs: List[Tuple[str, str]] = []
    seen_en: Set[str] = set()
    excluded_lvis = 0

    # Add 60 seen COCO pairs first
    for idx in range(80):
        if idx in unseen_set:
            continue
        en = COCO_CLASSES_EN[idx].strip()
        zh = COCO_CLASSES_ZH[idx].strip()
        pairs.append((en, zh))
        seen_en.add(en.lower())

    # Add leak-free LVIS bilingual pairs
    for en_list, zh_list in zip(lvis_en, lvis_zh):
        en = en_list[0].replace("_", " ").strip()
        zh = zh_list[0].strip()
        if not en or not zh:
            continue
        if _is_banned(en, zh):
            excluded_lvis += 1
            continue
        if en.lower() not in seen_en:
            pairs.append((en, zh))
            seen_en.add(en.lower())

    meta = {
        "total_training_pairs": len(pairs),
        "coco_seen_pairs": 60,
        "lvis_retained_pairs": len(pairs) - 60,
        "lvis_excluded_for_zero_shot_hygiene": excluded_lvis,
        "unseen_heldout_classes": sorted(banned_en),
    }
    return pairs, meta


def main():
    with open("configs/experiment_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    data_root = Path(cfg["dataset"]["data_root"])
    _, ann_file = ensure_coco_val2017(data_root, cfg)
    ensure_wedetect_checkpoint(Path("checkpoints"), cfg)
    manifest = build_disjoint_splits(ann_file, Path("data/splits"), cfg)
    pairs, pair_meta = build_leakfree_bilingual_pairs(Path("data/texts"), manifest["unseen_coco_indices"])
    print("[bilingual]", json.dumps(pair_meta, indent=2))


if __name__ == "__main__":
    main()
