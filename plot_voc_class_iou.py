import argparse
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


CLASS_ORDER = [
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
KEY_CLASSES = ["person", "chair", "diningtable", "tvmonitor", "pottedplant"]
ROW_RE = re.compile(r"^\|\s*(?P<class>[A-Za-z0-9_]+)\s*\|\s*(?P<iou>[0-9.]+)\s*\|\s*(?P<acc>[0-9.]+)\s*\|$")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-log", type=Path, required=True)
    parser.add_argument("--target-log", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def parse_class_iou(log_path: Path):
    per_class = {}
    in_table = False
    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "per class results:" in line:
            in_table = True
            continue
        if not in_table:
            continue
        if "Iter(test)" in line:
            break
        match = ROW_RE.match(line.strip())
        if match:
            per_class[match.group("class")] = float(match.group("iou"))
    return per_class


def draw_delta_chart(out_path: Path, title: str, baseline: dict, target: dict, classes, highlight_classes=None):
    highlight_classes = set(highlight_classes or [])
    entries = []
    for class_name in classes:
        if class_name not in baseline or class_name not in target:
            continue
        delta = target[class_name] - baseline[class_name]
        entries.append((class_name, baseline[class_name], target[class_name], delta))

    if not entries:
        return

    if highlight_classes:
        entries = [entry for entry in entries if entry[0] in highlight_classes]
    else:
        entries = sorted(entries, key=lambda item: item[3], reverse=True)

    font = ImageFont.load_default()
    width = 1400
    left = 240
    right = 170
    top = 70
    row_h = 28
    bottom = 40
    bar_w = width - left - right
    zero_x = left + bar_w // 2
    max_abs = max(max(abs(entry[3]) for entry in entries), 0.5)
    height = top + len(entries) * row_h + bottom
    canvas = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    draw.text((20, 20), title, fill=(20, 20, 20), font=font)
    draw.line((zero_x, top - 10, zero_x, height - bottom + 5), fill=(100, 100, 100), width=1)

    for idx, (class_name, base_iou, target_iou, delta) in enumerate(entries):
        y = top + idx * row_h
        bar_len = int((abs(delta) / max_abs) * (bar_w / 2 - 12))
        if delta >= 0:
            x0, x1 = zero_x, zero_x + bar_len
            fill = (54, 162, 93)
        else:
            x0, x1 = zero_x - bar_len, zero_x
            fill = (202, 69, 69)
        draw.text((12, y + 5), class_name, fill=(30, 30, 30), font=font)
        draw.rectangle((x0, y + 6, x1, y + row_h - 8), fill=fill)
        value_text = f"{base_iou:.2f}->{target_iou:.2f} ({delta:+.2f})"
        draw.text((width - right + 10, y + 5), value_text, fill=(30, 30, 30), font=font)

    canvas.save(out_path)


def write_delta_table(out_path: Path, baseline: dict, target: dict):
    lines = ["class\tbaseline_iou\ttarget_iou\tdelta"]
    for class_name in CLASS_ORDER:
        if class_name not in baseline or class_name not in target:
            continue
        delta = target[class_name] - baseline[class_name]
        lines.append(f"{class_name}\t{baseline[class_name]:.2f}\t{target[class_name]:.2f}\t{delta:+.2f}")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    baseline = parse_class_iou(args.baseline_log)
    target = parse_class_iou(args.target_log)

    write_delta_table(args.out_dir / "class_iou_delta.tsv", baseline, target)
    draw_delta_chart(
        args.out_dir / "class_iou_delta_all.png",
        "VOC21 per-class IoU delta: CorrCLIP vs Focused Residual Self-Calibration",
        baseline,
        target,
        CLASS_ORDER,
    )
    draw_delta_chart(
        args.out_dir / "class_iou_delta_key.png",
        "VOC21 key classes IoU delta",
        baseline,
        target,
        KEY_CLASSES,
        highlight_classes=KEY_CLASSES,
    )
    print("CLASS_IOU_OK", args.out_dir)


if __name__ == "__main__":
    main()
