import argparse
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("TORCH_HOME", str(PROJECT_ROOT / ".cache" / "torch"))
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" / "huggingface"))
os.environ.setdefault(
    "HUGGINGFACE_HUB_CACHE",
    str(PROJECT_ROOT / ".cache" / "huggingface" / "hub"),
)

import gradio as gr
import numpy as np
import torch
from mmengine.config import Config
from mmseg.registry import MODELS
from PIL import Image
from torchvision import transforms

import corrclip_segmentor  # noqa: F401 - registers CorrCLIPSegmentation
import custom_datasets  # noqa: F401 - registers dataset metadata used by configs


CONFIG_PATH = PROJECT_ROOT / "configs" / "cfg_voc21.py"
DEFAULT_EXAMPLES = [
    PROJECT_ROOT / "data" / "VOC2012" / "JPEGImages" / "2007_000033.jpg",
    PROJECT_ROOT / "data" / "VOC2012" / "JPEGImages" / "2007_000129.jpg",
    PROJECT_ROOT / "data" / "VOC2012" / "JPEGImages" / "2007_000323.jpg",
]

VOC21_PALETTE = np.array(
    [
        [0, 0, 0],
        [128, 0, 0],
        [0, 128, 0],
        [128, 128, 0],
        [0, 0, 128],
        [128, 0, 128],
        [0, 128, 128],
        [128, 128, 128],
        [64, 0, 0],
        [192, 0, 0],
        [64, 128, 0],
        [192, 128, 0],
        [64, 0, 128],
        [192, 0, 128],
        [64, 128, 128],
        [192, 128, 128],
        [0, 64, 0],
        [128, 64, 0],
        [0, 192, 0],
        [128, 192, 0],
        [0, 64, 128],
    ],
    dtype=np.uint8,
)

CLIP_NORMALIZE = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize(
            [0.48145466, 0.4578275, 0.40821073],
            [0.26862954, 0.26130258, 0.27577711],
        ),
    ]
)

MODEL = None


def configure_local_caches() -> None:
    # Kept for explicitness; the variables are already set before model imports.
    return None


def build_model():
    configure_local_caches()
    cfg = Config.fromfile(str(CONFIG_PATH))
    cfg.merge_from_dict({"model.mask_generator": "eomt", "model.prob_thd": 0.15})
    model = MODELS.build(cfg.model)
    model.eval()
    return model


def get_model():
    global MODEL
    if MODEL is None:
        MODEL = build_model()
    return MODEL


def colorize_prediction(pred: np.ndarray) -> Image.Image:
    palette = VOC21_PALETTE
    if pred.max(initial=0) >= len(palette):
        extra = np.zeros((int(pred.max()) + 1 - len(palette), 3), dtype=np.uint8)
        palette = np.concatenate([palette, extra], axis=0)
    return Image.fromarray(palette[pred.astype(np.int64)])


def make_overlay(image: Image.Image, mask: Image.Image, alpha: float) -> Image.Image:
    alpha = float(np.clip(alpha, 0.0, 1.0))
    image_arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    mask_arr = np.asarray(mask.convert("RGB"), dtype=np.float32)
    overlay = image_arr * (1.0 - alpha) + mask_arr * alpha
    return Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))


def present_classes(pred: np.ndarray, class_names: list[str]) -> str:
    ids = [int(i) for i in np.unique(pred) if int(i) < len(class_names)]
    if not ids:
        return "未预测到有效类别。"
    return ", ".join(f"{idx}: {class_names[idx]}" for idx in ids)


def predict_image(image_path: str, overlay_alpha: float = 0.55):
    if image_path is None:
        raise gr.Error("请先上传一张图片。")

    model = get_model()
    image = Image.open(image_path).convert("RGB")
    img_tensor = CLIP_NORMALIZE(image).unsqueeze(0).to(model.device)

    with torch.inference_mode():
        pred = model.predict([img_tensor, image_path], data_samples=None)

    pred_np = pred.detach().cpu().numpy().squeeze().astype(np.int64)
    mask = colorize_prediction(pred_np)
    overlay = make_overlay(image, mask, overlay_alpha)
    classes = present_classes(pred_np, model.class_names)
    return image, mask, overlay, classes


def build_demo():
    get_model()
    examples = [[str(path), 0.55] for path in DEFAULT_EXAMPLES if path.exists()]

    with gr.Blocks(title="开放词汇语义分割系统") as demo:
        gr.Markdown("# 开放词汇语义分割系统")
        gr.Markdown("上传一张图片即可生成语义分割结果。")

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(type="filepath", label="输入图片")
                alpha_input = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.55,
                    step=0.05,
                    label="叠加透明度",
                )
                run_button = gr.Button("开始分割", variant="primary")
            with gr.Column(scale=2):
                original_output = gr.Image(type="pil", label="原图")
                mask_output = gr.Image(type="pil", label="语义分割掩码")
                overlay_output = gr.Image(type="pil", label="分割结果")
                classes_output = gr.Textbox(label="预测类别", lines=3)

        run_button.click(
            fn=predict_image,
            inputs=[image_input, alpha_input],
            outputs=[original_output, mask_output, overlay_output, classes_output],
        )

        if examples:
            gr.Examples(
                examples=examples,
                inputs=[image_input, alpha_input],
                outputs=[original_output, mask_output, overlay_output, classes_output],
                fn=predict_image,
                cache_examples=False,
            )

    return demo


def parse_args():
    parser = argparse.ArgumentParser(description="CorrCLIP EoMT Gradio demo")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    demo = build_demo()
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
