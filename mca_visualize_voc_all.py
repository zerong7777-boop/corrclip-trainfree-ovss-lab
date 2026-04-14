import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from mca_visualize_voc import (
    CLASS_NAMES,
    JPEG_ROOT,
    SEG_ROOT,
    VAL_LIST,
    build_model,
    predict_mask,
    save_mechanism,
    save_qualitative,
)


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_OUT_ROOT = REPO_ROOT / "docs" / "ai" / "visuals" / "mca_residual_focus_selfcal_all"


def primary_label_name(gt: np.ndarray) -> str:
    valid = gt[(gt != 255) & (gt != 0)]
    if valid.size == 0:
        return "background"
    class_id = int(np.bincount(valid.astype(np.int64), minlength=len(CLASS_NAMES)).argmax())
    return CLASS_NAMES[class_id]


def load_image_ids(limit: int | None):
    image_ids = [line.strip() for line in VAL_LIST.read_text().splitlines() if line.strip()]
    if limit is not None:
        image_ids = image_ids[:limit]
    return image_ids


def run_prediction_pass(mode: str, image_ids, cache_dir: Path):
    cache_dir.mkdir(parents=True, exist_ok=True)
    model = build_model(mode)
    for idx, image_id in enumerate(image_ids, start=1):
        image_path = JPEG_ROOT / f"{image_id}.jpg"
        _, pred, _ = predict_mask(model, image_path)
        np.save(cache_dir / f"{image_id}.npy", pred)
        if idx % 50 == 0 or idx == len(image_ids):
            print(f"VIS_PASS {mode} [{idx}/{len(image_ids)}]", flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def generate_outputs(image_ids, out_root: Path, cache_root: Path):
    qualitative_dir = out_root / "qualitative"
    mechanism_dir = out_root / "mechanism"
    qualitative_dir.mkdir(parents=True, exist_ok=True)
    mechanism_dir.mkdir(parents=True, exist_ok=True)

    selfcal = build_model("mca_residual_focus_selfcal")
    for idx, image_id in enumerate(image_ids, start=1):
        image_path = JPEG_ROOT / f"{image_id}.jpg"
        gt = np.array(Image.open(SEG_ROOT / f"{image_id}.png")).astype(np.uint8)
        label_name = primary_label_name(gt)
        image, selfcal_pred, debug = predict_mask(selfcal, image_path, return_debug=True)
        base_pred = np.load(cache_root / "corrclip" / f"{image_id}.npy")
        focus_pred = np.load(cache_root / "mca_residual_focus" / f"{image_id}.npy")
        save_qualitative(
            qualitative_dir,
            image_id,
            label_name,
            image,
            gt,
            base_pred,
            focus_pred,
            selfcal_pred,
        )
        save_mechanism(
            mechanism_dir,
            image_id,
            label_name,
            image,
            selfcal_pred,
            debug,
        )
        if idx % 25 == 0 or idx == len(image_ids):
            print(f"VIS_WRITE [{idx}/{len(image_ids)}]", flush=True)
    del selfcal
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_OUT_ROOT / "_pred_cache")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--keep-cache", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    image_ids = load_image_ids(args.limit)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "image_ids.txt").write_text("\n".join(image_ids) + "\n", encoding="utf-8")

    run_prediction_pass("corrclip", image_ids, args.cache_dir / "corrclip")
    run_prediction_pass("mca_residual_focus", image_ids, args.cache_dir / "mca_residual_focus")
    generate_outputs(image_ids, args.out_dir, args.cache_dir)

    if not args.keep_cache:
        for npy in args.cache_dir.rglob("*.npy"):
            npy.unlink()
        for child in sorted(args.cache_dir.glob("*"), reverse=True):
            if child.is_dir():
                child.rmdir()
        args.cache_dir.rmdir()

    print("VIS_ALL_QUAL_OK", args.out_dir / "qualitative")
    print("VIS_ALL_MECH_OK", args.out_dir / "mechanism")


if __name__ == "__main__":
    main()
