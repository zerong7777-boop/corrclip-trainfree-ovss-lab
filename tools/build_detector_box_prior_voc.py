import argparse
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.ops import nms
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor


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
    parser.add_argument("--gdino-model-id", default="IDEA-Research/grounding-dino-tiny")
    parser.add_argument("--box-threshold", type=float, default=0.30)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--nms-threshold", type=float, default=0.50)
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
        boxes = results["boxes"].detach().cpu()
        scores = results["scores"].detach().cpu()
        for box, score in zip(boxes, scores):
            rows.append((box.float(), float(score.item())))
    return rows


def deduplicate_boxes(rows, nms_threshold):
    if not rows:
        return [], []
    boxes = torch.stack([row[0] for row in rows], dim=0)
    scores = torch.tensor([row[1] for row in rows], dtype=torch.float32)
    keep = nms(boxes, scores, nms_threshold).tolist()
    kept_boxes = [boxes[idx].numpy().astype(np.float32) for idx in keep]
    kept_scores = [float(scores[idx].item()) for idx in keep]
    return kept_boxes, kept_scores


def resolve_ann_path(data_root, ann_file):
    ann_path = Path(ann_file)
    if ann_path.exists():
        return ann_path
    return Path(data_root) / ann_file


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    ann_path = resolve_ann_path(args.data_root, args.ann_file)
    image_root = Path(args.data_root) / "JPEGImages"
    image_ids = load_image_ids(ann_path, args.limit)

    processor = AutoProcessor.from_pretrained(args.gdino_model_id)
    detector = AutoModelForZeroShotObjectDetection.from_pretrained(args.gdino_model_id).to(args.device).eval()

    for image_id in image_ids:
        out_path = Path(args.out_dir) / f"{image_id}.npz"
        if out_path.exists() and not args.overwrite:
            continue

        image = Image.open(image_root / f"{image_id}.jpg").convert("RGB")
        boxes_all = []
        class_ids_all = []
        scores_all = []

        for class_id in range(1, len(VOC_CLASSES)):
            rows = detect_class(
                processor=processor,
                detector=detector,
                image=image,
                class_id=class_id,
                device=args.device,
                box_threshold=args.box_threshold,
                text_threshold=args.text_threshold,
            )
            kept_boxes, kept_scores = deduplicate_boxes(rows, args.nms_threshold)
            boxes_all.extend(kept_boxes)
            scores_all.extend(kept_scores)
            class_ids_all.extend([class_id] * len(kept_boxes))

        np.savez_compressed(
            out_path,
            boxes=np.asarray(boxes_all, dtype=np.float32),
            class_ids=np.asarray(class_ids_all, dtype=np.int64),
            scores=np.asarray(scores_all, dtype=np.float32),
            class_names=np.asarray(VOC_CLASSES, dtype=object),
        )
        print(f"[ok] {image_id} -> {out_path}")


if __name__ == "__main__":
    main()
