"""Public PPE & Industrial Safety Dataset Acquisition and Stress-Test Curation.

Primary Dataset (RF100 Construction Safety — CC BY 4.0):
  - `Francesco/construction-safety-gsnvb` (1,206 images: 997 train, 209 held-out val+test)
  - 5 core PPE compliance classes: helmet, no-helmet, no-vest, person, vest

Cross-Domain Zero-Shot Heavy Machinery Evaluation Dataset (CC BY 4.0):
  - `keremberke/construction-safety-object-detection` (valid.zip + test.zip, 91 images, NEVER seen in training)
  - Used strictly to verify Zero-Shot Open-Vocabulary Heavy Machinery retention (excavators,
    dump truck, truck, wheel loader) alongside industrial PPE after domain adaptation!
"""

from __future__ import annotations

import json
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from datasets import load_dataset
from huggingface_hub import hf_hub_download
from PIL import Image

PPE_CLASS_NAMES = ["helmet", "no-helmet", "no-vest", "person", "vest"]
PPE_NAME_TO_ID = {name: idx for idx, name in enumerate(PPE_CLASS_NAMES)}


def _normalize_bbox_xywh(box: List[float], w: int, h: int) -> Tuple[float, float, float, float]:
    """Ensure COCO [x, y, bw, bh] format clipped cleanly inside image bounds."""
    x, y, bw, bh = [float(v) for v in box]
    x = max(0.0, min(x, w - 1.0))
    y = max(0.0, min(y, h - 1.0))
    bw = max(1.0, min(bw, w - x))
    bh = max(1.0, min(bh, h - y))
    return x, y, bw, bh


def prepare_rf100_ppe_dataset(data_root: Path, hf_repo: str = "Francesco/construction-safety-gsnvb") -> Dict[str, Path]:
    """Download RF100 Construction Safety PPE dataset from HuggingFace Parquet and export COCO JSONs."""
    train_dir = data_root / "rf100_ppe" / "train"
    eval_dir = data_root / "rf100_ppe" / "eval"
    ann_train = data_root / "rf100_ppe" / "annotations_train.json"
    ann_eval = data_root / "rf100_ppe" / "annotations_eval.json"
    ann_eval_small = data_root / "rf100_ppe" / "annotations_eval_small.json"
    summary_path = data_root / "rf100_ppe" / "dataset_stats.json"

    if ann_train.exists() and ann_eval.exists() and ann_eval_small.exists() and summary_path.exists():
        print(f"[PPE-Data] Cached RF100 PPE dataset found in {data_root / 'rf100_ppe'}")
        return {
            "train_dir": train_dir,
            "eval_dir": eval_dir,
            "ann_train": ann_train,
            "ann_eval": ann_eval,
            "ann_eval_small": ann_eval_small,
            "stats": summary_path,
        }

    print(f"[PPE-Data] Loading {hf_repo} from HuggingFace Hub...")
    ds = load_dataset(hf_repo)
    objs_feat = ds["train"].features["objects"]
    cat_feat = objs_feat["category"] if isinstance(objs_feat, dict) else objs_feat.feature["category"]
    if hasattr(cat_feat, "feature"):
        cat_feat = cat_feat.feature
    raw_names: List[str] = list(cat_feat.names)
    print(f"[PPE-Data] Raw dataset classes: {raw_names}")

    # Map raw class indices -> clean contiguous PPE IDs (0..4), skipping empty parent label
    raw_to_ppe: Dict[int, int] = {}
    for raw_idx, rname in enumerate(raw_names):
        key = rname.lower().strip()
        if key in PPE_NAME_TO_ID:
            raw_to_ppe[raw_idx] = PPE_NAME_TO_ID[key]

    categories = [{"id": idx, "name": name, "supercategory": "ppe"} for idx, name in enumerate(PPE_CLASS_NAMES)]

    def _export_split(hf_splits: List[str], out_img_dir: Path, out_ann: Path) -> Tuple[dict, Dict[int, int]]:
        out_img_dir.mkdir(parents=True, exist_ok=True)
        images_meta = []
        annotations = []
        class_counts: Dict[int, int] = defaultdict(int)
        ann_id = 1
        img_id = 1

        for split_name in hf_splits:
            if split_name not in ds:
                continue
            for sample in ds[split_name]:
                pil_img: Image.Image = sample["image"].convert("RGB")
                w, h = pil_img.size
                fname = f"{split_name}_{img_id:05d}.jpg"
                pil_img.save(out_img_dir / fname, quality=95)

                objs = sample["objects"]
                valid_anns = []
                for bbox, cat_raw in zip(objs["bbox"], objs["category"]):
                    if int(cat_raw) not in raw_to_ppe:
                        continue
                    cid = raw_to_ppe[int(cat_raw)]
                    x, y, bw, bh = _normalize_bbox_xywh(bbox, w, h)
                    if bw < 2.0 or bh < 2.0:
                        continue
                    valid_anns.append(
                        {
                            "id": ann_id,
                            "image_id": img_id,
                            "category_id": cid,
                            "bbox": [round(x, 2), round(y, 2), round(bw, 2), round(bh, 2)],
                            "area": round(bw * bh, 2),
                            "iscrowd": 0,
                        }
                    )
                    class_counts[cid] += 1
                    ann_id += 1

                images_meta.append({"id": img_id, "file_name": fname, "width": w, "height": h})
                annotations.extend(valid_anns)
                img_id += 1

        coco_dict = {"images": images_meta, "annotations": annotations, "categories": categories}
        with open(out_ann, "w", encoding="utf-8") as f:
            json.dump(coco_dict, f)
        return coco_dict, dict(class_counts)

    train_coco, train_counts = _export_split(["train"], train_dir, ann_train)
    eval_coco, eval_counts = _export_split(["validation", "test"], eval_dir, ann_eval)

    # Build hard Small/Distant PPE & Dense Site subset from eval (strictly disjoint from train!)
    img_anns: Dict[int, List[dict]] = defaultdict(list)
    for a in eval_coco["annotations"]:
        img_anns[a["image_id"]].append(a)

    small_ids = set()
    for img in eval_coco["images"]:
        anns = img_anns[img["id"]]
        n_small = sum(1 for a in anns if a["area"] < 32.0 * 32.0)
        if n_small >= 2 or len(anns) >= 8:
            small_ids.add(img["id"])
    # Fallback: ensure at least 80 hardest images sorted by small-object density
    if len(small_ids) < 80:
        ranked = sorted(
            eval_coco["images"],
            key=lambda im: -(
                sum(1 for a in img_anns[im["id"]] if a["area"] < 36.0 * 36.0) * 3 + len(img_anns[im["id"]])
            ),
        )
        small_ids = {im["id"] for im in ranked[: min(100, len(ranked))]}

    small_coco = {
        "images": [im for im in eval_coco["images"] if im["id"] in small_ids],
        "annotations": [a for a in eval_coco["annotations"] if a["image_id"] in small_ids],
        "categories": categories,
    }
    with open(ann_eval_small, "w", encoding="utf-8") as f:
        json.dump(small_coco, f)

    stats = {
        "dataset": hf_repo,
        "license": "CC BY 4.0",
        "classes": PPE_CLASS_NAMES,
        "train_images": len(train_coco["images"]),
        "train_annotations": len(train_coco["annotations"]),
        "train_class_counts": {PPE_CLASS_NAMES[k]: v for k, v in sorted(train_counts.items())},
        "eval_images": len(eval_coco["images"]),
        "eval_annotations": len(eval_coco["annotations"]),
        "eval_class_counts": {PPE_CLASS_NAMES[k]: v for k, v in sorted(eval_counts.items())},
        "eval_small_images": len(small_coco["images"]),
        "eval_small_annotations": len(small_coco["annotations"]),
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"[PPE-Data] Exported RF100 PPE dataset: {json.dumps(stats, indent=2)}")
    return {
        "train_dir": train_dir,
        "eval_dir": eval_dir,
        "ann_train": ann_train,
        "ann_eval": ann_eval,
        "ann_eval_small": ann_eval_small,
        "stats": summary_path,
    }


def prepare_zero_shot_machinery_benchmark(
    data_root: Path,
    hf_repo: str = "keremberke/construction-safety-object-detection",
) -> Dict[str, Path]:
    """Download keremberke valid+test zips (91 images) for cross-domain Zero-Shot Heavy Machinery retention eval."""
    out_dir = data_root / "machinery_zs"
    img_dir = out_dir / "images"
    ann_path = out_dir / "annotations_machinery_zs.json"
    stats_path = out_dir / "machinery_stats.json"

    if ann_path.exists() and stats_path.exists() and img_dir.exists():
        print(f"[Machinery-ZS] Cached benchmark found in {out_dir}")
        return {"img_dir": img_dir, "ann_file": ann_path, "stats": stats_path}

    img_dir.mkdir(parents=True, exist_ok=True)
    # Target heavy machinery classes (NEVER seen in RF100 PPE training!)
    machinery_map = {
        "excavators": 0,
        "excavator": 0,
        "dump truck": 1,
        "truck": 2,
        "wheel loader": 3,
    }
    machinery_names = ["excavator", "dump truck", "truck", "wheel loader"]
    categories = [{"id": i, "name": n, "supercategory": "machinery"} for i, n in enumerate(machinery_names)]

    images_meta = []
    annotations = []
    class_counts: Dict[int, int] = defaultdict(int)
    next_img_id = 1
    next_ann_id = 1

    for split_zip in ("data/valid.zip", "data/test.zip"):
        local_zip = Path(hf_hub_download(repo_id=hf_repo, filename=split_zip, repo_type="dataset"))
        tmp_extract = out_dir / f"_tmp_{Path(split_zip).stem}"
        tmp_extract.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(local_zip, "r") as zf:
            zf.extractall(tmp_extract)

        # Locate COCO annotation JSON inside extracted folder
        ann_candidates = list(tmp_extract.rglob("*.json"))
        if not ann_candidates:
            continue
        with open(ann_candidates[0], "r", encoding="utf-8") as f:
            raw = json.load(f)

        raw_cat_id_to_target = {}
        for c in raw.get("categories", []):
            cname = c["name"].lower().strip()
            if cname in machinery_map:
                raw_cat_id_to_target[c["id"]] = machinery_map[cname]

        img_id_to_raw = {im["id"]: im for im in raw.get("images", [])}
        img_to_anns: Dict[int, List[dict]] = defaultdict(list)
        for a in raw.get("annotations", []):
            if a["category_id"] in raw_cat_id_to_target:
                img_to_anns[a["image_id"]].append(a)

        # Keep images that contain at least one labeled heavy machinery instance (plus full set for hazard visuals)
        for old_id, im in img_id_to_raw.items():
            anns = img_to_anns.get(old_id, [])
            if not anns:
                continue
            src_img = ann_candidates[0].parent / im["file_name"]
            if not src_img.exists():
                matches = list(tmp_extract.rglob(Path(im["file_name"]).name))
                if not matches:
                    continue
                src_img = matches[0]

            new_fname = f"{Path(split_zip).stem}_{next_img_id:04d}.jpg"
            pil_im = Image.open(src_img).convert("RGB")
            w, h = pil_im.size
            pil_im.save(img_dir / new_fname, quality=95)

            images_meta.append({"id": next_img_id, "file_name": new_fname, "width": w, "height": h})
            for a in anns:
                cid = raw_cat_id_to_target[a["category_id"]]
                x, y, bw, bh = _normalize_bbox_xywh(a["bbox"], w, h)
                annotations.append(
                    {
                        "id": next_ann_id,
                        "image_id": next_img_id,
                        "category_id": cid,
                        "bbox": [round(x, 2), round(y, 2), round(bw, 2), round(bh, 2)],
                        "area": round(bw * bh, 2),
                        "iscrowd": 0,
                    }
                )
                class_counts[cid] += 1
                next_ann_id += 1
            next_img_id += 1

    coco_out = {"images": images_meta, "annotations": annotations, "categories": categories}
    with open(ann_path, "w", encoding="utf-8") as f:
        json.dump(coco_out, f)

    stats = {
        "dataset": hf_repo,
        "classes": machinery_names,
        "num_images": len(images_meta),
        "num_annotations": len(annotations),
        "class_counts": {machinery_names[k]: v for k, v in sorted(class_counts.items())},
    }
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"[Machinery-ZS] Exported Zero-Shot Heavy Machinery benchmark: {json.dumps(stats, indent=2)}")
    return {"img_dir": img_dir, "ann_file": ann_path, "stats": stats_path}
