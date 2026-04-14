import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from open_clip import create_model
from myutils import UnNormalize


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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--ann-file", required=True)
    parser.add_argument("--out-path", required=True)
    parser.add_argument("--feature-mode", choices=["clip", "clip_dino"], default="clip")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--clip-type", default="metaclip_fullcc")
    parser.add_argument("--model-type", default="ViT-B-16-quickgelu")
    parser.add_argument("--dino-type", default="dino_vitb8")
    parser.add_argument("--context-px", type=int, default=12)
    return parser.parse_args()


def load_image_ids(ann_file, limit):
    with open(ann_file, "r", encoding="utf-8") as f:
        image_ids = [line.strip() for line in f if line.strip()]
    if limit > 0:
        image_ids = image_ids[:limit]
    return image_ids


def compute_padsize(height, width, patch_size):
    left = right = top = bottom = 0
    if width % patch_size:
        lr = patch_size - (width % patch_size)
        left = lr // 2
        right = lr - left
    if height % patch_size:
        tb = patch_size - (height % patch_size)
        top = tb // 2
        bottom = tb - top
    return left, right, top, bottom


def compute_region_bbox(region_mask, height, width, context_px):
    ys, xs = torch.where(region_mask)
    if ys.numel() == 0:
        return None
    y1 = max(int(ys.min().item()) - context_px, 0)
    y2 = min(int(ys.max().item()) + context_px + 1, height)
    x1 = max(int(xs.min().item()) - context_px, 0)
    x2 = min(int(xs.max().item()) + context_px + 1, width)
    return y1, y2, x1, x2


class PrototypeFeatureExtractor:
    def __init__(self, clip_type, model_type, dino_type, device):
        self.device = torch.device(device)
        self.use_half = self.device.type == "cuda"
        precision = "fp16" if self.use_half else "fp32"
        self.clip = create_model(model_type, pretrained=clip_type, precision=precision, mca_mode="corrclip")
        self.clip.eval().to(self.device)
        for p in self.clip.parameters():
            p.requires_grad = False

        self.dino = torch.hub.load("facebookresearch/dino:main", dino_type)
        self.dino.eval().to(self.device)
        for p in self.dino.parameters():
            p.requires_grad = False
        if self.use_half:
            self.dino = self.dino.half()
        else:
            self.dino = self.dino.float()

        self.dino_qkv_output = None
        self.dino.blocks[-1].attn.qkv.register_forward_hook(self._hook_fn_forward_qkv)
        self.unnorm = UnNormalize([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])
        self.norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    def _hook_fn_forward_qkv(self, module, input, output):
        self.dino_qkv_output = output

    def preprocess_rgb_image(self, image):
        image_np = np.array(image.convert("RGB"), dtype=np.float32)
        image_tensor = torch.from_numpy(image_np).permute(2, 0, 1)
        mean = torch.tensor([122.771, 116.746, 104.094], dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor([68.501, 66.632, 70.323], dtype=torch.float32).view(3, 1, 1)
        return ((image_tensor - mean) / std).to(self.device)

    @torch.inference_mode()
    def extract_region_feature(self, input_img, region_mask, feature_mode, context_px):
        height, width = region_mask.shape
        bbox = compute_region_bbox(region_mask, height, width, context_px)
        if bbox is None:
            return None
        y1, y2, x1, x2 = bbox
        crop_img = input_img[:, y1:y2, x1:x2].unsqueeze(0)
        if crop_img.shape[-2] == 0 or crop_img.shape[-1] == 0:
            return None
        crop_mask = region_mask[y1:y2, x1:x2].to(crop_img.dtype).unsqueeze(0).unsqueeze(0)
        pad = compute_padsize(crop_img.shape[2], crop_img.shape[3], 56)
        if any(pad):
            crop_img = F.pad(crop_img, pad)
            crop_mask = F.pad(crop_mask, pad)

        imgs_norm = [self.norm(self.unnorm(crop_img[i])) for i in range(len(crop_img))]
        imgs_norm = torch.stack(imgs_norm, dim=0)
        imgs_norm = imgs_norm.half() if self.use_half else imgs_norm.float()
        clip_img = crop_img.half() if self.use_half else crop_img.float()

        self.dino_qkv_output = None
        _ = self.dino.get_intermediate_layers(imgs_norm, n=1)[-1]
        patch_size = self.dino.patch_embed.patch_size
        feat_shape = (imgs_norm[0].shape[-2] // patch_size, imgs_norm[0].shape[-1] // patch_size)
        nb_im = imgs_norm.shape[0]
        nb_tokens = self.dino_qkv_output.shape[1]
        qkv = self.dino_qkv_output.reshape(nb_im, nb_tokens, 3, -1).permute(2, 0, 1, 3)
        dino_feats = qkv[0] + qkv[1]
        dino_feats = dino_feats[:, 1:, ]
        dino_feats = F.normalize(dino_feats, dim=-1)

        image_features = self.clip.encode_image(
            clip_img, dino_feats=dino_feats, feat_shape=feat_shape, instance_masks=crop_mask)
        image_features = F.normalize(image_features, dim=-1)
        clip_feat = F.normalize(image_features.mean(dim=1), dim=-1)[0].float()
        dino_feat = F.normalize(dino_feats.mean(dim=1), dim=-1)[0].float()
        if feature_mode == "clip_dino":
            return F.normalize(torch.cat([clip_feat, dino_feat], dim=0), dim=0)
        return clip_feat


def main():
    args = parse_args()
    image_ids = load_image_ids(args.ann_file, args.limit)
    extractor = PrototypeFeatureExtractor(args.clip_type, args.model_type, args.dino_type, args.device)

    jpeg_root = Path(args.data_root) / "JPEGImages"
    seg_root = Path(args.data_root) / "SegmentationClass"
    class_ids = []
    embeddings = []
    counts = np.zeros(len(VOC_CLASSES), dtype=np.int64)

    for idx, image_id in enumerate(image_ids, start=1):
        image_path = jpeg_root / f"{image_id}.jpg"
        seg_path = seg_root / f"{image_id}.png"
        image = Image.open(image_path).convert("RGB")
        seg = np.array(Image.open(seg_path))
        input_img = extractor.preprocess_rgb_image(image)

        present_classes = sorted(int(c) for c in np.unique(seg) if c not in (0, 255))
        for class_id in present_classes:
            region_mask = torch.from_numpy(seg == class_id).to(extractor.device)
            feature = extractor.extract_region_feature(
                input_img=input_img,
                region_mask=region_mask,
                feature_mode=args.feature_mode,
                context_px=args.context_px,
            )
            if feature is None:
                continue
            class_ids.append(class_id)
            embeddings.append(feature.detach().cpu().numpy().astype(np.float32))
            counts[class_id] += 1

        if idx % 50 == 0:
            print(f"[{idx}/{len(image_ids)}] processed")

    if not embeddings:
        raise RuntimeError("No prototype embeddings were extracted.")

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        class_ids=np.array(class_ids, dtype=np.int64),
        embeddings=np.stack(embeddings).astype(np.float32),
        counts=counts,
        feature_mode=np.array(args.feature_mode),
        class_names=np.asarray(VOC_CLASSES, dtype=object),
    )
    print(f"saved {len(embeddings)} embeddings to {out_path}")


if __name__ == "__main__":
    main()
