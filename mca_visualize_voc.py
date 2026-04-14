import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms

from corrclip_segmentor import CorrCLIPSegmentation


REPO_ROOT = Path(__file__).resolve().parent
VOC_ROOT = REPO_ROOT / "data" / "VOC2012"
VAL_LIST = VOC_ROOT / "ImageSets" / "Segmentation" / "val.txt"
JPEG_ROOT = VOC_ROOT / "JPEGImages"
SEG_ROOT = VOC_ROOT / "SegmentationClass"
LEGACY_SELECTION = REPO_ROOT / "docs" / "ai" / "visuals" / "mca_residual_focus" / "selection.txt"
DEFAULT_OUT_ROOT = REPO_ROOT / "docs" / "ai" / "visuals" / "mca_residual_focus_selfcal"

CLASS_NAMES = [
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
CLASS_NAME_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}
DEFAULT_TARGET_CLASSES = {
    15: "person",
    9: "chair",
    11: "diningtable",
    20: "tvmonitor",
}


def make_palette(num_classes: int):
    colors = []
    for idx in range(num_classes):
        hue = idx / max(1, num_classes)
        rgb = tuple(int(v * 255) for v in hsv_to_rgb(np.array([hue, 0.75, 0.95])))
        colors.append(rgb)
    return np.array(colors, dtype=np.uint8)


def hsv_to_rgb(hsv):
    h, s, v = hsv
    i = int(h * 6.0)
    f = h * 6.0 - i
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    i = i % 6
    if i == 0:
        r, g, b = v, t, p
    elif i == 1:
        r, g, b = q, v, p
    elif i == 2:
        r, g, b = p, v, t
    elif i == 3:
        r, g, b = p, q, v
    elif i == 4:
        r, g, b = t, p, v
    else:
        r, g, b = v, p, q
    return r, g, b


PALETTE = make_palette(len(CLASS_NAMES))
TO_TENSOR = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize(
            [0.48145466, 0.4578275, 0.40821073],
            [0.26862954, 0.26130258, 0.27577711],
        ),
    ]
)


def overlay_mask(image: np.ndarray, mask: np.ndarray, alpha: float = 0.55):
    color_mask = PALETTE[mask]
    return (image * (1.0 - alpha) + color_mask * alpha).astype(np.uint8)


def add_label(im: Image.Image, label: str):
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default()
    draw.rectangle((0, 0, im.size[0], 24), fill=(0, 0, 0))
    draw.text((8, 5), label, fill=(255, 255, 255), font=font)
    return im


def normalize_map(values: np.ndarray):
    values = values.astype(np.float32)
    v_min = float(values.min())
    v_max = float(values.max())
    if v_max - v_min < 1e-6:
        return np.zeros_like(values, dtype=np.float32)
    return (values - v_min) / (v_max - v_min)


def resize_scalar_map(values: np.ndarray, size):
    norm = normalize_map(values)
    resized = Image.fromarray((norm * 255).astype(np.uint8)).resize(size, Image.BILINEAR)
    return np.array(resized).astype(np.float32) / 255.0


def colorize_heatmap(norm_map: np.ndarray):
    norm_map = np.clip(norm_map, 0.0, 1.0)
    red = norm_map
    blue = 1.0 - norm_map
    green = 1.0 - np.abs(norm_map - 0.5) * 2.0
    rgb = np.stack([red, green, blue], axis=-1)
    return (rgb * 255).astype(np.uint8)


def overlay_heatmap(image: np.ndarray, values: np.ndarray, alpha: float = 0.50):
    heatmap = colorize_heatmap(values)
    return (image * (1.0 - alpha) + heatmap * alpha).astype(np.uint8)


def overlay_binary_mask(image: np.ndarray, mask: np.ndarray, color=(255, 48, 48), alpha: float = 0.60):
    overlay = image.copy().astype(np.float32)
    mask = mask.astype(bool)
    color_arr = np.array(color, dtype=np.float32)
    overlay[mask] = overlay[mask] * (1.0 - alpha) + color_arr * alpha
    return overlay.astype(np.uint8)


def build_model(mca_mode: str):
    return CorrCLIPSegmentation(
        clip_type="metaclip_fullcc",
        model_type="ViT-B-16-quickgelu",
        dino_type="dino_vitb8",
        name_path="./configs/cls_voc21.txt",
        mask_generator=None,
        instance_mask_path="data/region_masks/voc",
        mca_mode=mca_mode,
    )


def predict_mask(model: CorrCLIPSegmentation, image_path: Path, return_debug: bool = False):
    image = Image.open(image_path).convert("RGB")
    tensor = TO_TENSOR(image).unsqueeze(0).to(model.device)
    output = model.predict([tensor, str(image_path)], data_samples=None, return_debug=return_debug)
    if return_debug:
        pred, debug = output
    else:
        pred, debug = output, None
    pred = pred.data.cpu().numpy().squeeze().astype(np.uint8)
    return np.array(image), pred, debug


def pick_examples():
    selected = {}
    image_ids = [line.strip() for line in VAL_LIST.read_text().splitlines() if line.strip()]
    for image_id in image_ids:
        gt = np.array(Image.open(SEG_ROOT / f"{image_id}.png"))
        for class_id, class_name in DEFAULT_TARGET_CLASSES.items():
            if class_name in selected:
                continue
            if (gt == class_id).any():
                selected[class_name] = image_id
        if len(selected) == len(DEFAULT_TARGET_CLASSES):
            break
    return selected


def load_selection(selection_path: Path):
    if not selection_path.exists():
        return pick_examples()
    selections = {}
    for line in selection_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        class_name, image_id = [part.strip() for part in line.split(":", 1)]
        if class_name in CLASS_NAME_TO_ID:
            selections[class_name] = image_id
    return selections or pick_examples()


def make_row(panels):
    width, height = panels[0].size
    canvas = Image.new("RGB", (width * len(panels), height), color=(255, 255, 255))
    for idx, panel in enumerate(panels):
        canvas.paste(panel, (idx * width, 0))
    return canvas


def save_qualitative(out_dir: Path, image_id: str, label_name: str, image: np.ndarray, gt: np.ndarray, base_pred: np.ndarray, focus_pred: np.ndarray, selfcal_pred: np.ndarray):
    gt_overlay = overlay_mask(image, np.where(gt == 255, 0, gt))
    panels = [
        add_label(Image.fromarray(image.copy()), f"{image_id} input"),
        add_label(Image.fromarray(gt_overlay), f"{label_name} gt"),
        add_label(Image.fromarray(overlay_mask(image, base_pred)), "corrclip"),
        add_label(Image.fromarray(overlay_mask(image, focus_pred)), "mca_residual_focus"),
        add_label(Image.fromarray(overlay_mask(image, selfcal_pred)), "mca_residual_focus_selfcal"),
    ]
    make_row(panels).save(out_dir / f"{image_id}_{label_name}_qualitative.png")


def save_mechanism(out_dir: Path, image_id: str, label_name: str, image: np.ndarray, selfcal_pred: np.ndarray, debug: dict):
    if debug is None:
        return
    anomaly_map = debug.get("anomaly_mask")
    affinity_before = debug.get("prototype_affinity_before")
    affinity_after = debug.get("prototype_affinity_after")
    blend_map = debug.get("residual_blend_map")
    if anomaly_map is None or affinity_before is None or affinity_after is None or blend_map is None:
        return

    anomaly_map = anomaly_map[0].numpy()
    affinity_before = resize_scalar_map(affinity_before[0].numpy(), (image.shape[1], image.shape[0]))
    affinity_after = resize_scalar_map(affinity_after[0].numpy(), (image.shape[1], image.shape[0]))
    blend_map = resize_scalar_map(blend_map[0].numpy(), (image.shape[1], image.shape[0]))
    anomaly_map = np.array(
        Image.fromarray((anomaly_map * 255).astype(np.uint8)).resize((image.shape[1], image.shape[0]), Image.NEAREST)
    ) > 0

    panels = [
        add_label(Image.fromarray(image.copy()), f"{image_id} input"),
        add_label(Image.fromarray(overlay_binary_mask(image, anomaly_map)), "anomaly tokens"),
        add_label(Image.fromarray(overlay_heatmap(image, affinity_before)), "affinity before"),
        add_label(Image.fromarray(overlay_heatmap(image, affinity_after)), "affinity after"),
        add_label(Image.fromarray(overlay_heatmap(image, blend_map)), "residual blend"),
        add_label(Image.fromarray(overlay_mask(image, selfcal_pred)), f"{label_name} selfcal pred"),
    ]
    make_row(panels).save(out_dir / f"{image_id}_{label_name}_mechanism.png")


def class_iou(pred: np.ndarray, gt: np.ndarray, class_id: int):
    valid = gt != 255
    pred_mask = (pred == class_id) & valid
    gt_mask = (gt == class_id) & valid
    union = np.logical_or(pred_mask, gt_mask).sum()
    if union == 0:
        return 0.0
    inter = np.logical_and(pred_mask, gt_mask).sum()
    return float(inter / union)


def save_caseboard(out_dir: Path, cases):
    if not cases:
        return
    panel_width = cases[0]["image"].shape[1]
    panel_height = cases[0]["image"].shape[0]
    header_h = 30
    row_h = panel_height + header_h
    canvas = Image.new("RGB", (panel_width * 4, row_h * len(cases)), color=(255, 255, 255))

    for row_idx, case in enumerate(sorted(cases, key=lambda item: item["delta"], reverse=True)):
        y0 = row_idx * row_h
        delta = case["delta"]
        if delta > 1e-6:
            tag = "improved"
        elif delta < -1e-6:
            tag = "worse"
        else:
            tag = "flat"
        title = f"{case['image_id']} {case['label_name']} | base {case['base_iou']:.3f} -> selfcal {case['self_iou']:.3f} | delta {delta:+.3f} | {tag}"
        title_im = Image.new("RGB", (panel_width * 4, header_h), color=(30, 30, 30))
        draw = ImageDraw.Draw(title_im)
        draw.text((8, 8), title, fill=(255, 255, 255), font=ImageFont.load_default())
        canvas.paste(title_im, (0, y0))

        panels = [
            add_label(Image.fromarray(case["image"].copy()), "input"),
            add_label(Image.fromarray(overlay_mask(case["image"], case["gt_overlay"])), "gt"),
            add_label(Image.fromarray(overlay_mask(case["image"], case["base_pred"])), "corrclip"),
            add_label(Image.fromarray(overlay_mask(case["image"], case["selfcal_pred"])), "focus_selfcal"),
        ]
        row_canvas = make_row(panels)
        canvas.paste(row_canvas, (0, y0 + header_h))

    canvas.save(out_dir / "caseboard.png")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, default=LEGACY_SELECTION)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_ROOT)
    return parser.parse_args()


def main():
    args = parse_args()
    out_root = args.out_dir
    qualitative_dir = out_root / "qualitative"
    mechanism_dir = out_root / "mechanism"
    caseboard_dir = out_root / "caseboard"
    qualitative_dir.mkdir(parents=True, exist_ok=True)
    mechanism_dir.mkdir(parents=True, exist_ok=True)
    caseboard_dir.mkdir(parents=True, exist_ok=True)

    selections = load_selection(args.selection)
    (out_root / "selection.txt").write_text(
        "\n".join(f"{class_name}: {image_id}" for class_name, image_id in selections.items()),
        encoding="utf-8",
    )

    baseline = build_model("corrclip")
    cached = {}
    for label_name, image_id in selections.items():
        image_path = JPEG_ROOT / f"{image_id}.jpg"
        gt = np.array(Image.open(SEG_ROOT / f"{image_id}.png")).astype(np.uint8)
        image, base_pred, _ = predict_mask(baseline, image_path)
        cached[image_id] = {
            "label_name": label_name,
            "class_id": CLASS_NAME_TO_ID[label_name],
            "image": image,
            "gt": gt,
            "base_pred": base_pred,
        }
    del baseline
    torch.cuda.empty_cache()

    focus = build_model("mca_residual_focus")
    for label_name, image_id in selections.items():
        image_path = JPEG_ROOT / f"{image_id}.jpg"
        _, focus_pred, _ = predict_mask(focus, image_path)
        cached[image_id]["focus_pred"] = focus_pred
    del focus
    torch.cuda.empty_cache()

    selfcal = build_model("mca_residual_focus_selfcal")
    cases = []
    for label_name, image_id in selections.items():
        image_path = JPEG_ROOT / f"{image_id}.jpg"
        _, selfcal_pred, debug = predict_mask(selfcal, image_path, return_debug=True)
        record = cached[image_id]
        record["selfcal_pred"] = selfcal_pred
        save_qualitative(
            qualitative_dir,
            image_id,
            label_name,
            record["image"],
            record["gt"],
            record["base_pred"],
            record["focus_pred"],
            selfcal_pred,
        )
        save_mechanism(
            mechanism_dir,
            image_id,
            label_name,
            record["image"],
            selfcal_pred,
            debug,
        )
        base_iou = class_iou(record["base_pred"], record["gt"], record["class_id"])
        self_iou = class_iou(selfcal_pred, record["gt"], record["class_id"])
        cases.append(
            {
                "image_id": image_id,
                "label_name": label_name,
                "image": record["image"],
                "gt_overlay": np.where(record["gt"] == 255, 0, record["gt"]).astype(np.uint8),
                "base_pred": record["base_pred"],
                "selfcal_pred": selfcal_pred,
                "base_iou": base_iou,
                "self_iou": self_iou,
                "delta": self_iou - base_iou,
            }
        )
    save_caseboard(caseboard_dir, cases)

    print("VIS_QUAL_OK", qualitative_dir)
    print("VIS_MECH_OK", mechanism_dir)
    print("VIS_CASE_OK", caseboard_dir / "caseboard.png")


if __name__ == "__main__":
    main()
