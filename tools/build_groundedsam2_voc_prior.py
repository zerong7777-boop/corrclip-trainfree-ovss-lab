import argparse
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


VOC_CLASSES = [
    "background",
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]

PROMPT_VARIANTS = {
    1: ["airplane", "aeroplane"],
    2: ["bicycle"],
    3: ["bird"],
    4: ["boat"],
    5: ["bottle"],
    6: ["bus"],
    7: ["car"],
    8: ["cat"],
    9: ["chair"],
    10: ["cow"],
    11: ["dining table", "table"],
    12: ["dog"],
    13: ["horse"],
    14: ["motorcycle", "motorbike"],
    15: ["person", "human"],
    16: ["potted plant", "plant"],
    17: ["sheep"],
    18: ["sofa", "couch"],
    19: ["train"],
    20: ["tv monitor", "television", "monitor"],
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--ann-file", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--gdino-model-id", default="IDEA-Research/grounding-dino-large")
    parser.add_argument("--box-threshold", type=float, default=0.30)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--sam2-model-cfg", default="sam2_hiera_l.yaml")
    parser.add_argument("--sam2-checkpoint", default="sam2_hiera_large.pt")
    parser.add_argument("--min-mask-area", type=int, default=32)
    parser.add_argument("--min-visible-ratio", type=float, default=0.35)
    return parser.parse_args()


def load_image_ids(ann_file, limit):
    with open(ann_file, "r", encoding="utf-8") as f:
        image_ids = [line.strip() for line in f if line.strip()]
    if limit > 0:
        image_ids = image_ids[:limit]
    return image_ids


def detect_class(processor, detector, image, class_id, device, box_threshold, text_threshold):
    rows = []
    for prompt in PROMPT_VARIANTS[class_id]:
        text = prompt + "."
        inputs = processor(images=image, text=text, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            outputs = detector(**inputs)
        results = processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[image.size[::-1]],
        )[0]
        boxes = results["boxes"].detach().cpu().numpy()
        scores = results["scores"].detach().cpu().numpy()
        for box, score in zip(boxes, scores):
            rows.append((float(score), int(class_id), box.astype(np.float32)))
    return rows


def build_region_prior(image_path, processor, detector, predictor, args):
    image = Image.open(image_path).convert("RGB")
    image_np = np.array(image)
    height, width = image_np.shape[:2]
    predictor.set_image(image_np)

    detections = []
    for class_id in range(1, len(VOC_CLASSES)):
        detections.extend(
            detect_class(
                processor,
                detector,
                image,
                class_id,
                args.device,
                args.box_threshold,
                args.text_threshold,
            )
        )
    detections.sort(key=lambda row: row[0], reverse=True)

    instance_mask = np.zeros((height, width), dtype=np.int32)
    region_class_ids = []
    region_scores = []
    region_boxes = []
    region_id = 1

    for score, class_id, box in detections:
        masks, scores_mask, _ = predictor.predict(
            point_coords=None,
            point_labels=None,
            box=box[None, :],
            multimask_output=False,
        )
        if masks is None or len(masks) == 0:
            continue
        mask = masks[0].astype(bool)
        if int(mask.sum()) < args.min_mask_area:
            continue
        visible = np.logical_and(mask, instance_mask == 0)
        visible_pixels = int(visible.sum())
        if visible_pixels < args.min_mask_area:
            continue
        if visible_pixels / float(mask.sum()) < args.min_visible_ratio:
            continue

        instance_mask[visible] = region_id
        region_class_ids.append(class_id)
        region_scores.append(float(score))
        region_boxes.append(box.astype(np.int32))
        region_id += 1

    return {
        "instance_mask": instance_mask,
        "region_class_ids": np.asarray(region_class_ids, dtype=np.int64),
        "region_scores": np.asarray(region_scores, dtype=np.float32),
        "region_boxes": np.asarray(region_boxes, dtype=np.int32),
        "class_names": np.asarray(VOC_CLASSES, dtype=object),
    }


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    ann_file = Path(args.data_root) / args.ann_file
    image_root = Path(args.data_root) / "JPEGImages"
    image_ids = load_image_ids(ann_file, args.limit)

    processor = AutoProcessor.from_pretrained(args.gdino_model_id)
    detector = AutoModelForZeroShotObjectDetection.from_pretrained(args.gdino_model_id).to(args.device).eval()

    sam2 = build_sam2(args.sam2_model_cfg, args.sam2_checkpoint, device=args.device, apply_postprocessing=False)
    predictor = SAM2ImagePredictor(sam2)

    for image_id in image_ids:
        out_path = Path(args.out_dir) / f"{image_id}.npz"
        if out_path.exists() and not args.overwrite:
            continue
        image_path = image_root / f"{image_id}.jpg"
        prior = build_region_prior(str(image_path), processor, detector, predictor, args)
        np.savez_compressed(out_path, **prior)
        print(f"[ok] {image_id} -> {out_path}")


if __name__ == "__main__":
    main()
