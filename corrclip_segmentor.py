import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import sys
sys.path.append("..")
import json
from contextlib import nullcontext

import numpy as np
from PIL import Image
from pathlib import Path

from mmseg.models.segmentors import BaseSegmentor
from mmseg.models.data_preprocessor import SegDataPreProcessor
from mmseg.registry import MODELS
from mmengine.structures import PixelData

from torchvision import transforms, tv_tensors
import torch.nn.functional as F
import torch
import torch.nn as nn

from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

from open_clip import create_model, tokenizer
from myutils import UnNormalize
from prompts.imagenet_template import openai_imagenet_template

try:
    from eomt.infer import get_eomt
except:
    print("EoMT is not installed")
try:
    from CropFormer.demo_mask2former.demo import get_entityseg
    from detectron2.data.detection_utils import read_image
except:
    print("EntitySeg is not installed")
try:
    from sam2.build_sam import build_sam2
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
except:
    print("SAM2 is not installed")

import logging


@MODELS.register_module()
class CorrCLIPSegmentation(BaseSegmentor):
    def __init__(self, clip_type, model_type, dino_type, name_path, device=torch.device('cuda'),
                 prob_thd=0.0, logit_scale=40, slide_stride=112, slide_crop=336, instance_mask_path=None, mask_generator=None,
                 mca_mode='corrclip', query_template_mode='openai_full', tta_scales=None, tta_flip=False,
                 region_consensus_mode='none', enable_text_prior_expansion=False, region_consensus_ratio=0.6,
                 region_top1_ratio_thd=0.70, region_margin_thd=0.08, small_region_area_thd=0.02,
                 background_override_margin=0.10, post_fusion_mode='none',
                 fusion_aux_prob_thd=0.20, fusion_region_area_thd=0.03,
                 fusion_main_ratio_thd=0.70, fusion_main_margin_thd=0.10,
                 fusion_aux_prob_gain_thd=0.02, fusion_fallback_classes=None,
                 fusion_protected_classes=None, fusion_crop_score_margin_thd=0.02,
                 fusion_crop_context_px=8, external_prior_mode='none',
                 external_prior_score_thd=0.35, external_prior_area_thd=0.03,
                 external_prior_margin_thd=0.10, external_prior_target_classes=None,
                 external_prior_protected_classes=None, prototype_bank_path=None,
                 prototype_bank_mode='none', prototype_feature_mode='clip',
                 prototype_target_classes=None, prototype_protected_classes=None,
                 prototype_margin_thd=0.10, prototype_area_thd=0.03,
                 prototype_gain_thd=0.02, prototype_topk=8,
                 prototype_context_px=12, detector_box_path=None,
                 detector_box_mode='none', detector_target_classes=None,
                 detector_protected_classes=None, detector_score_thd=0.35,
                 detector_area_thd=0.03, detector_margin_thd=0.10,
                 detector_iou_thd=0.20, detector_gain_thd=0.02):

        data_preprocessor = SegDataPreProcessor(
            mean=[122.771, 116.746, 104.094],
            std=[68.501, 66.632, 70.323],
            bgr_to_rgb=True
        )
        super().__init__(data_preprocessor=data_preprocessor)

        self.device = device
        self.use_half = self._should_use_half(device)
        clip_precision = 'fp16' if self.use_half else 'fp32'

        self.clip = create_model(model_type, pretrained=clip_type, precision=clip_precision, mca_mode=mca_mode)
        self.clip.eval().to(device)
        for p in self.clip.parameters():
            p.requires_grad = False
        self.tokenizer = tokenizer.tokenize

        self.dino = torch.hub.load('facebookresearch/dino:main', dino_type)
        self.dino.eval().to(device)
        for p in self.dino.parameters():
            p.requires_grad = False
        if self.use_half:
            self.dino = self.dino.half()
        else:
            self.dino = self.dino.float()

        self.dino_qkv_output = None
        self.dino.blocks[-1].attn.qkv.register_forward_hook(self._hook_fn_forward_qkv)

        self.dummy = nn.Linear(1, 1)

        self.unnorm = UnNormalize([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])
        self.norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        self.query_template_mode = query_template_mode
        self.region_consensus_mode = region_consensus_mode
        self.enable_text_prior_expansion = enable_text_prior_expansion
        self.region_consensus_ratio = region_consensus_ratio
        self.region_top1_ratio_thd = region_top1_ratio_thd
        self.region_margin_thd = region_margin_thd
        self.small_region_area_thd = small_region_area_thd
        self.background_override_margin = background_override_margin
        self.post_fusion_mode = post_fusion_mode
        self.fusion_aux_prob_thd = fusion_aux_prob_thd
        self.fusion_region_area_thd = fusion_region_area_thd
        self.fusion_main_ratio_thd = fusion_main_ratio_thd
        self.fusion_main_margin_thd = fusion_main_margin_thd
        self.fusion_aux_prob_gain_thd = fusion_aux_prob_gain_thd
        self.fusion_fallback_classes = fusion_fallback_classes or []
        self.fusion_protected_classes = fusion_protected_classes or []
        self.fusion_crop_score_margin_thd = fusion_crop_score_margin_thd
        self.fusion_crop_context_px = fusion_crop_context_px
        self.external_prior_mode = external_prior_mode
        self.external_prior_score_thd = external_prior_score_thd
        self.external_prior_area_thd = external_prior_area_thd
        self.external_prior_margin_thd = external_prior_margin_thd
        self.external_prior_target_classes = external_prior_target_classes or []
        self.external_prior_protected_classes = external_prior_protected_classes or []
        self.external_priors = None
        self.prototype_bank_path = prototype_bank_path
        self.prototype_bank_mode = prototype_bank_mode
        self.prototype_feature_mode = prototype_feature_mode
        self.prototype_target_classes = prototype_target_classes or []
        self.prototype_protected_classes = prototype_protected_classes or []
        self.prototype_margin_thd = prototype_margin_thd
        self.prototype_area_thd = prototype_area_thd
        self.prototype_gain_thd = prototype_gain_thd
        self.prototype_topk = prototype_topk
        self.prototype_context_px = prototype_context_px
        self.prototype_bank = None
        self.detector_box_path = detector_box_path
        self.detector_box_mode = detector_box_mode
        self.detector_target_classes = detector_target_classes or []
        self.detector_protected_classes = detector_protected_classes or []
        self.detector_score_thd = detector_score_thd
        self.detector_area_thd = detector_area_thd
        self.detector_margin_thd = detector_margin_thd
        self.detector_iou_thd = detector_iou_thd
        self.detector_gain_thd = detector_gain_thd
        self.detector_boxes = None

        self.generate_category_embeddings(name_path, device)
        self._load_prototype_bank()

        self.dtype = self.query_features.dtype
        self.logit_scale = logit_scale
        self.prob_thd = prob_thd
        self.slide_stride = slide_stride
        self.slide_crop = slide_crop
        self.instance_mask_path = instance_mask_path
        self.mca_mode = mca_mode
        self.tta_scales = tuple(tta_scales) if tta_scales else tuple()
        self.tta_flip = tta_flip

        self.set_mask_generator(mask_generator)

    @staticmethod
    def _resolve_device_type(device):
        if isinstance(device, torch.device):
            return device.type
        return torch.device(device).type

    def _should_use_half(self, device):
        return self._resolve_device_type(device) == 'cuda'

    def _hook_fn_forward_qkv(self, module, input, output):
        self.dino_qkv_output = output

    @torch.inference_mode()
    def forward_feature(self, img, masks):
        if type(img) == list:
            img = img[0]

        imgs_norm = [self.norm(self.unnorm(img[i])) for i in range(len(img))]
        imgs_norm = torch.stack(imgs_norm, dim=0)
        imgs_norm = imgs_norm.half() if self.use_half else imgs_norm.float()

        # Forward pass in the model
        self.dino_qkv_output = None
        feat = self.dino.get_intermediate_layers(imgs_norm, n=1)[-1]

        patch_size = self.dino.patch_embed.patch_size
        feat_shape = (imgs_norm[0].shape[-2] // patch_size, imgs_norm[0].shape[-1] // patch_size)
        nb_im = feat.shape[0]  # Batch size
        nb_tokens = feat.shape[1]  # Number of tokens

        qkv = self.dino_qkv_output.reshape(nb_im, nb_tokens, 3, -1).permute(2, 0, 1, 3)
        dino_feats = qkv[0] + qkv[1]  #B, L, C
        dino_feats = dino_feats[:, 1:, ]
        dino_feats = F.normalize(dino_feats, dim=-1)

        clip_img = img.half() if self.use_half else img.float()
        image_features = self.clip.encode_image(clip_img, dino_feats=dino_feats, feat_shape=feat_shape, instance_masks=masks)

        image_features = F.normalize(image_features, dim=-1)
        logits = image_features @ self.query_features.T
        logits = logits.permute(0, 2, 1).reshape(-1, logits.shape[-1], *feat_shape)
        logits = nn.functional.interpolate(logits, size=img.shape[-2:], mode='bilinear')

        return logits

    def forward_slide(self, img, instance_masks, img_metas, stride=112, crop_size=224):
        """Inference by sliding-window with overlap.
        If h_crop > h_img or w_crop > w_img, the small patch will be used to
        decode without padding.
        """
        if type(img) == list:
            img = img[0].unsqueeze(0)
        if type(stride) == int:
            stride = (stride, stride)
        if type(crop_size) == int:
            crop_size = (crop_size, crop_size)

        h_stride, w_stride = stride
        h_crop, w_crop = crop_size
        batch_size, _, h_img, w_img = img.shape
        out_channels = self.num_queries
        h_grids = max(h_img - h_crop + h_stride - 1, 0) // h_stride + 1
        w_grids = max(w_img - w_crop + w_stride - 1, 0) // w_stride + 1
        preds = img.new_zeros((batch_size, out_channels, h_img, w_img))
        count_mat = img.new_zeros((batch_size, 1, h_img, w_img))
        for h_idx in range(h_grids):
            for w_idx in range(w_grids):
                y1 = h_idx * h_stride
                x1 = w_idx * w_stride
                y2 = min(y1 + h_crop, h_img)
                x2 = min(x1 + w_crop, w_img)
                y1 = max(y2 - h_crop, 0)
                x1 = max(x2 - w_crop, 0)
                crop_img = img[:, :, y1:y2, x1:x2]
                crop_instance_masks = instance_masks[:, :, y1:y2, x1:x2]

                # pad image when (image_size % patch_size != 0)
                H, W = crop_img.shape[2:]  # original image shape
                pad = self.compute_padsize(H, W, 56)

                if any(pad):
                    crop_img = nn.functional.pad(crop_img, pad)  # zero padding
                    crop_instance_masks = nn.functional.pad(crop_instance_masks, pad, value=10000)
                crop_seg_logit = self.forward_feature(crop_img, crop_instance_masks).detach()

                # mask cutting for padded image
                if any(pad):
                    l, t = pad[0], pad[2]
                    crop_seg_logit = crop_seg_logit[:, :, t:t + H, l:l + W]

                preds += nn.functional.pad(crop_seg_logit,
                                           (int(x1), int(preds.shape[3] - x2), int(y1),
                                            int(preds.shape[2] - y2)))

                count_mat[:, :, y1:y2, x1:x2] += 1
        assert (count_mat == 0).sum() == 0

        preds = preds / count_mat
        img_size = img_metas[0]['ori_shape'][:2]
        logits = nn.functional.interpolate(preds, size=img_size, mode='bilinear')

        if self._resolve_device_type(self.device) == 'cuda':
            torch.cuda.empty_cache()

        return logits

    def _build_inference_context(self, inputs, data_samples):
        if data_samples is None:    # demo_gradio
            inputs, img_path = inputs
            batch_img_metas = [dict(ori_shape=inputs.shape[2:])] * inputs.shape[0]
            instance_mask, external_prior = self._load_instance_mask_and_prior(img_path)
            instance_masks = instance_mask.unsqueeze(0)
            self.external_priors = [external_prior]
            self.detector_boxes = [self._load_detector_box_record(img_path)]
        else:   # evaluation
            batch_img_metas = [data_sample.metainfo for data_sample in data_samples]
            instance_masks = []
            external_priors = []
            detector_boxes = []
            for data_sample in data_samples:
                instance_mask, external_prior = self._load_instance_mask_and_prior(data_sample.img_path)
                instance_masks.append(instance_mask)
                external_priors.append(external_prior)
                detector_boxes.append(self._load_detector_box_record(data_sample.img_path))
            instance_masks = torch.stack(instance_masks, dim=0)
            self.external_priors = external_priors
            self.detector_boxes = detector_boxes
        return inputs, batch_img_metas, instance_masks.int()

    def _predict_logits_from_context(self, inputs, batch_img_metas, instance_masks):
        self.instance_masks = instance_masks.int()
        resized_masks = F.interpolate(instance_masks.unsqueeze(1).float(), size=inputs.shape[2:], mode='nearest').int()
        return self.forward_slide(inputs, resized_masks, batch_img_metas, self.slide_stride, self.slide_crop)

    def _resize_inputs_for_short_side(self, inputs, short_side):
        height, width = inputs.shape[-2:]
        current_short = min(height, width)
        if int(current_short) == int(short_side):
            return inputs
        scale = float(short_side) / float(current_short)
        resized_height = max(1, int(round(height * scale)))
        resized_width = max(1, int(round(width * scale)))
        return F.interpolate(inputs, size=(resized_height, resized_width), mode='bilinear', align_corners=False)

    def predict_logits(self, inputs, data_samples=None, batch_img_metas=None, instance_masks=None):
        if batch_img_metas is None or instance_masks is None:
            inputs, batch_img_metas, instance_masks = self._build_inference_context(inputs, data_samples)

        if not self.tta_scales and not self.tta_flip:
            return self._predict_logits_from_context(inputs, batch_img_metas, instance_masks)

        short_side = min(inputs.shape[-2:])
        scales = self.tta_scales if self.tta_scales else (int(short_side),)
        logits_sum = None
        num_views = 0

        for scale in scales:
            scaled_inputs = self._resize_inputs_for_short_side(inputs, scale)
            flip_flags = (False, True) if self.tta_flip else (False,)
            for flipped in flip_flags:
                view_inputs = torch.flip(scaled_inputs, dims=[-1]) if flipped else scaled_inputs
                view_logits = self._predict_logits_from_context(view_inputs, batch_img_metas, instance_masks)
                if flipped:
                    view_logits = torch.flip(view_logits, dims=[-1])
                logits_sum = view_logits if logits_sum is None else logits_sum + view_logits
                num_views += 1

        return logits_sum / max(num_views, 1)

    def predict(self, inputs, data_samples, return_debug=False):
        visual = getattr(self.clip, 'visual', None)
        if hasattr(visual, 'set_debug_capture'):
            visual.set_debug_capture(return_debug)
        try:
            inputs, batch_img_metas, instance_masks = self._build_inference_context(inputs, data_samples)
            seg_logits = self.predict_logits(inputs, data_samples=None, batch_img_metas=batch_img_metas, instance_masks=instance_masks)
            result = self.postprocess_result(seg_logits, data_samples, inputs=inputs)

            if return_debug and data_samples is None:
                return result, getattr(visual, 'last_debug', None)
            return result
        finally:
            if hasattr(visual, 'set_debug_capture'):
                visual.set_debug_capture(False)

    def postprocess_result(self, seg_logits, data_samples, inputs=None):
        batch_size = seg_logits.shape[0]
        for i in range(batch_size):
            seg_logit = self._collapse_query_logits(seg_logits[i])

            if self.post_fusion_mode == 'slice_region_fallback':
                seg_pred = self._apply_slice_region_fallback(seg_logit, self.instance_masks[i])
            elif self.post_fusion_mode == 'slice_region_cropclip':
                seg_pred = self._apply_slice_region_cropclip(seg_logit, self.instance_masks[i], inputs[i])
            else:
                seg_pred = self._predict_with_region_strategy(
                    seg_logit,
                    self.instance_masks[i],
                    prob_thd=self.prob_thd,
                    use_region_consensus=(self.region_consensus_mode == 'rtcb'))
            external_prior = None if self.external_priors is None else self.external_priors[i]
            if self.external_prior_mode == 'groundedsam2_region' and external_prior is not None:
                self._apply_external_region_prior(seg_pred, seg_logit, self.instance_masks[i], external_prior)
            detector_record = None if self.detector_boxes is None else self.detector_boxes[i]
            if self.detector_box_mode == 'box_prior' and detector_record is not None:
                self._apply_detector_box_rerank(seg_pred, seg_logit, self.instance_masks[i], detector_record)
            if self.prototype_bank_mode == 'region_proto' and inputs is not None:
                self._apply_prototype_bank_rerank(seg_pred, seg_logit, self.instance_masks[i], inputs[i])

            if data_samples is None:    # demo_gradio
                return seg_pred
            else:   # evaluation
                data_samples[i].set_data({
                    'seg_logit':
                        PixelData(**{'data': seg_logit}),
                    'pred_sem_seg':
                        PixelData(**{'data': seg_pred})
                })
        return data_samples

    def _collapse_query_logits(self, seg_logit):
        seg_logit = seg_logit * self.logit_scale
        seg_logit = seg_logit.softmax(0)

        num_cls, num_queries = max(self.query_idx) + 1, len(self.query_idx)
        if num_cls != num_queries:
            seg_logits_background = seg_logit[:num_queries - num_cls + 1]
            seg_logits_background = seg_logits_background.max(0, keepdim=True)[0]
            seg_logits_stuff = seg_logit[num_queries - num_cls + 1:]
            seg_logit = torch.cat([seg_logits_background, seg_logits_stuff])
        return seg_logit

    def _compute_seed_prediction(self, seg_logit, prob_thd):
        seg_pred = seg_logit.argmax(0, keepdim=True)
        seg_pred[seg_logit.max(0, keepdim=True)[0] < prob_thd] = 0
        return seg_pred

    def _iter_region_masks(self, instance_mask):
        mask_values = torch.unique(instance_mask)
        mask_values = mask_values[mask_values != 0]
        for mask_value in mask_values.tolist():
            yield (instance_mask == mask_value)

    def _apply_majority_correction(self, seg_pred, region_mask):
        seg_pred[0][region_mask] = torch.mode(seg_pred[0][region_mask])[0]

    def _predict_with_region_strategy(self, seg_logit, instance_mask, prob_thd, use_region_consensus):
        seg_pred = self._compute_seed_prediction(seg_logit, prob_thd)
        for region_mask in self._iter_region_masks(instance_mask):
            if use_region_consensus:
                self._apply_region_consensus(seg_pred, seg_logit, region_mask)
            else:
                self._apply_majority_correction(seg_pred, region_mask)
        return seg_pred

    def generate_category_embeddings(self, name_path, device=torch.device('cuda')):
        query_words, query_idx = get_cls_idx(name_path)
        self.num_queries = len(query_words)
        self.num_classes = max(query_idx) + 1
        self.class_names = self._get_class_names(query_words, query_idx)
        self.class_query_indices = self._build_class_query_indices(query_idx, self.num_classes)
        self.query_idx = torch.Tensor(query_idx).to(torch.int64).to(device)

        self.query_features_aux = None
        self.class_proto_group_sizes = None
        self.class_query_features = None

        templates = self._select_query_templates()
        query_features = []
        with torch.inference_mode():
            for qw in query_words:
                query = self.tokenizer([temp(qw) for temp in templates]).to(device)
                feature = self.clip.encode_text(query)
                feature /= feature.norm(dim=-1, keepdim=True)
                feature = feature.mean(dim=0)
                feature /= feature.norm()
                query_features.append(feature.unsqueeze(0))
        self.query_features = torch.cat(query_features, dim=0).detach()
        self.class_query_features = self._aggregate_class_query_features(self.query_features, self.query_idx, self.num_classes)

        if self.query_template_mode == 'rtcb_voc' and self.enable_text_prior_expansion:
            template_path = self._resolve_rtcb_template_path()
            template_bank = self._load_rtcb_templates(template_path)
            aux_feature_rows = []
            group_sizes = []

            with torch.inference_mode():
                for class_idx in range(self.num_classes):
                    class_name = self.class_names[class_idx]
                    fallback_words = [query_words[q_idx] for q_idx in self.class_query_indices[class_idx]]
                    phrases = self._flatten_rtcb_templates(class_name, template_bank.get(class_name, {}), fallback_words)
                    query = self.tokenizer(phrases).to(device)
                    feature = self.clip.encode_text(query)
                    feature /= feature.norm(dim=-1, keepdim=True)
                    aux_feature_rows.append(feature.detach())
                    group_sizes.append(feature.shape[0])
            self.query_features_aux = nn.utils.rnn.pad_sequence(aux_feature_rows, batch_first=True).detach()
            self.class_proto_group_sizes = torch.tensor(group_sizes, dtype=torch.int64, device=device)
            return

    def _select_query_templates(self):
        if self.query_template_mode == 'openai_photo_core':
            selected_indices = [12, 20, 26, 32, 33, 36, 38, 39]
            return [openai_imagenet_template[idx] for idx in selected_indices]
        return openai_imagenet_template

    def _resolve_rtcb_template_path(self):
        return os.path.join(os.path.dirname(__file__), 'data', 'text', 'rtcb_voc_templates.json')

    def _load_rtcb_templates(self, path):
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _build_class_query_indices(self, query_idx, num_classes):
        grouped = [[] for _ in range(num_classes)]
        for q_idx, cls_idx in enumerate(query_idx):
            grouped[cls_idx].append(q_idx)
        return grouped

    def _get_class_names(self, query_words, query_idx):
        class_names = []
        grouped = self._build_class_query_indices(query_idx, max(query_idx) + 1)
        for cls_idx, q_indices in enumerate(grouped):
            if cls_idx == 0:
                class_names.append('background')
            else:
                class_names.append(query_words[q_indices[0]])
        return class_names

    def _flatten_rtcb_templates(self, class_name, class_entry, fallback_words):
        phrases = []
        for key in ('name', 'alias', 'attribute', 'scene'):
            phrases.extend(class_entry.get(key, []))
        if not phrases:
            phrases = list(fallback_words)
        deduped = []
        seen = set()
        for phrase in phrases:
            normalized = phrase.strip()
            if normalized and normalized not in seen:
                seen.add(normalized)
                deduped.append(normalized)
        if not deduped:
            deduped = [class_name]
        return deduped

    def _aggregate_class_query_features(self, query_features, query_idx, num_classes):
        class_rows = []
        for cls_idx in range(num_classes):
            cls_features = query_features[query_idx == cls_idx]
            pooled = cls_features.mean(dim=0)
            pooled /= pooled.norm()
            class_rows.append(pooled.unsqueeze(0))
        return torch.cat(class_rows, dim=0).detach()

    def _build_region_embed(self, region_mean_logits):
        topk = min(5, self.num_classes)
        top_scores, top_indices = torch.topk(region_mean_logits, k=topk, dim=0)
        weights = torch.softmax(top_scores, dim=0)
        region_embed = (weights.unsqueeze(1) * self.class_query_features[top_indices]).sum(dim=0)
        region_embed = region_embed / region_embed.norm().clamp(min=1e-6)
        region_embed = region_embed.to(self.class_query_features.dtype)
        return region_embed

    def _region_text_prior_scores(self, region_embed):
        if self.query_features_aux is None or self.class_proto_group_sizes is None:
            scores = self.class_query_features @ region_embed
        else:
            score_rows = []
            for cls_idx in range(self.num_classes):
                proto_count = int(self.class_proto_group_sizes[cls_idx].item())
                proto_feats = self.query_features_aux[cls_idx, :proto_count]
                cls_score = torch.max(proto_feats @ region_embed)
                score_rows.append(cls_score)
            scores = torch.stack(score_rows, dim=0)
        return ((scores + 1.0) * 0.5).clamp(0.0, 1.0)

    def _resolve_class_alias(self, class_name):
        alias_map = {
            'boat': 'ship',
            'diningtable': 'table',
            'person': 'people',
        }
        return alias_map.get(class_name, class_name)

    def _resolve_class_ids(self, class_names):
        resolved = set()
        for class_name in class_names:
            canonical = self._resolve_class_alias(class_name)
            if canonical in self.class_names:
                resolved.add(self.class_names.index(canonical))
        return resolved

    def _region_main_seed_ratio(self, seed_pred, region_mask):
        region_pixels = seed_pred[0][region_mask]
        top_class = torch.mode(region_pixels)[0]
        top_ratio = float((region_pixels == top_class).sum().item()) / float(region_pixels.numel())
        return int(top_class.item()), top_ratio

    def _region_main_margin(self, seg_logit, region_mask, class_idx):
        region_probs = seg_logit[:, region_mask].mean(dim=1)
        class_score = float(region_probs[class_idx].item())
        other_scores = torch.cat([region_probs[:class_idx], region_probs[class_idx + 1:]], dim=0)
        best_other = float(other_scores.max().item()) if other_scores.numel() > 0 else 0.0
        return class_score - best_other, region_probs

    def _apply_slice_region_fallback(self, seg_logit, instance_mask):
        main_seed = self._compute_seed_prediction(seg_logit, self.prob_thd)
        main_pred = self._predict_with_region_strategy(
            seg_logit,
            instance_mask,
            prob_thd=self.prob_thd,
            use_region_consensus=False)
        aux_pred = self._predict_with_region_strategy(
            seg_logit,
            instance_mask,
            prob_thd=self.fusion_aux_prob_thd,
            use_region_consensus=True)

        fused_pred = main_pred.clone()
        fallback_ids = self._resolve_class_ids(self.fusion_fallback_classes)
        protected_ids = self._resolve_class_ids(self.fusion_protected_classes)

        for region_mask in self._iter_region_masks(instance_mask):
            area_ratio = float(region_mask.float().mean().item())
            if area_ratio >= self.fusion_region_area_thd:
                continue

            main_cls = int(torch.mode(main_pred[0][region_mask])[0].item())
            aux_cls = int(torch.mode(aux_pred[0][region_mask])[0].item())
            if main_cls == aux_cls:
                continue
            if main_cls in protected_ids:
                continue
            if aux_cls not in fallback_ids:
                continue

            _, main_seed_ratio = self._region_main_seed_ratio(main_seed, region_mask)
            if main_seed_ratio >= self.fusion_main_ratio_thd:
                continue

            main_margin, region_probs = self._region_main_margin(seg_logit, region_mask, main_cls)
            if main_margin >= self.fusion_main_margin_thd:
                continue

            aux_prob_gain = float(region_probs[aux_cls].item() - region_probs[main_cls].item())
            if aux_prob_gain <= self.fusion_aux_prob_gain_thd:
                continue

            fused_pred[0][region_mask] = aux_cls

        return fused_pred

    def _compute_region_bbox(self, region_mask, height, width):
        ys, xs = torch.where(region_mask)
        if ys.numel() == 0:
            return None
        context = self.fusion_crop_context_px
        y1 = max(int(ys.min().item()) - context, 0)
        y2 = min(int(ys.max().item()) + context + 1, height)
        x1 = max(int(xs.min().item()) - context, 0)
        x2 = min(int(xs.max().item()) + context + 1, width)
        return y1, y2, x1, x2

    def _compute_region_bbox_with_context(self, region_mask, height, width, context_px):
        ys, xs = torch.where(region_mask)
        if ys.numel() == 0:
            return None
        y1 = max(int(ys.min().item()) - context_px, 0)
        y2 = min(int(ys.max().item()) + context_px + 1, height)
        x1 = max(int(xs.min().item()) - context_px, 0)
        x2 = min(int(xs.max().item()) + context_px + 1, width)
        return y1, y2, x1, x2

    def _load_prototype_bank(self):
        if self.prototype_bank_mode == 'none' or self.prototype_bank_path is None:
            self.prototype_bank = None
            return

        record = np.load(self.prototype_bank_path, allow_pickle=True)
        embeddings = torch.from_numpy(record['embeddings']).to(self.device).float()
        embeddings = F.normalize(embeddings, dim=-1)
        self.prototype_bank = dict(
            class_ids=torch.from_numpy(record['class_ids']).to(self.device).long(),
            embeddings=embeddings,
            counts=torch.from_numpy(record['counts']).to(self.device).long() if 'counts' in record else None,
            feature_mode=str(record['feature_mode'].item()) if hasattr(record['feature_mode'], 'item') else str(record['feature_mode']),
        )

    def _extract_region_crop_features(self, img, region_mask):
        resized_region_mask = F.interpolate(
            region_mask.float().unsqueeze(0).unsqueeze(0),
            size=img.shape[-2:],
            mode='nearest')[0, 0] > 0.5
        height, width = resized_region_mask.shape
        bbox = self._compute_region_bbox_with_context(
            resized_region_mask, height, width, self.prototype_context_px)
        if bbox is None:
            return None, None
        y1, y2, x1, x2 = bbox

        crop_img = img[:, y1:y2, x1:x2].unsqueeze(0)
        if crop_img.shape[-2] == 0 or crop_img.shape[-1] == 0:
            return None, None
        crop_mask = resized_region_mask[y1:y2, x1:x2].to(crop_img.dtype).unsqueeze(0).unsqueeze(0)
        pad = self.compute_padsize(crop_img.shape[2], crop_img.shape[3], 56)
        if any(pad):
            crop_img = nn.functional.pad(crop_img, pad)
            crop_mask = nn.functional.pad(crop_mask, pad)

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
        return clip_feat, dino_feat

    def _compute_prototype_region_feature(self, img, region_mask):
        clip_feat, dino_feat = self._extract_region_crop_features(img, region_mask)
        if clip_feat is None:
            return None
        if self.prototype_feature_mode == 'clip_dino':
            region_feat = torch.cat([clip_feat, dino_feat], dim=0)
            return F.normalize(region_feat, dim=0)
        return clip_feat

    def _prototype_scores(self, region_feat, candidate_ids):
        scores = {}
        class_ids = self.prototype_bank['class_ids']
        bank_embeddings = self.prototype_bank['embeddings']
        for cls_idx in candidate_ids:
            cls_mask = class_ids == int(cls_idx)
            if cls_mask.sum() == 0:
                continue
            cls_scores = bank_embeddings[cls_mask] @ region_feat
            topk = min(int(self.prototype_topk), int(cls_scores.numel()))
            top_scores = torch.topk(cls_scores, k=topk).values
            scores[int(cls_idx)] = float(top_scores.mean().item())
        return scores

    def _apply_prototype_bank_rerank(self, seg_pred, seg_logit, instance_mask, input_img):
        if self.prototype_bank is None:
            return

        target_ids = self._resolve_class_ids(self.prototype_target_classes)
        protected_ids = self._resolve_class_ids(self.prototype_protected_classes)

        for region_mask in self._iter_region_masks(instance_mask):
            area_ratio = float(region_mask.float().mean().item())
            current_cls = int(torch.mode(seg_pred[0][region_mask])[0].item())
            if current_cls in protected_ids:
                continue

            margin, region_probs = self._region_main_margin(seg_logit, region_mask, current_cls)
            topk_logits = torch.topk(region_probs, k=min(4, self.num_classes), dim=0).indices.tolist()
            target_candidates = {cls_idx for cls_idx in topk_logits if cls_idx in target_ids}
            if current_cls in target_ids:
                target_candidates.add(current_cls)
            candidate_ids = sorted(({current_cls} | target_candidates) - protected_ids)

            if not target_candidates:
                continue
            if area_ratio >= self.prototype_area_thd:
                continue
            if margin >= self.prototype_margin_thd:
                continue

            region_feat = self._compute_prototype_region_feature(input_img, region_mask)
            if region_feat is None:
                continue

            proto_scores = self._prototype_scores(region_feat, candidate_ids)
            if not proto_scores:
                continue

            best_cls = max(proto_scores, key=proto_scores.get)
            if best_cls == current_cls:
                continue
            if best_cls not in target_ids:
                continue

            current_score = proto_scores.get(current_cls, -1.0)
            if proto_scores[best_cls] - current_score <= self.prototype_gain_thd:
                continue

            seg_pred[0][region_mask] = int(best_cls)

    def _compute_region_crop_scores(self, img, region_mask):
        resized_region_mask = F.interpolate(
            region_mask.float().unsqueeze(0).unsqueeze(0),
            size=img.shape[-2:],
            mode='nearest')[0, 0] > 0.5
        height, width = resized_region_mask.shape
        bbox = self._compute_region_bbox(resized_region_mask, height, width)
        if bbox is None:
            return None
        y1, y2, x1, x2 = bbox

        crop_img = img[:, y1:y2, x1:x2].unsqueeze(0)
        if crop_img.shape[-2] == 0 or crop_img.shape[-1] == 0:
            return None
        crop_mask = resized_region_mask[y1:y2, x1:x2].to(crop_img.dtype).unsqueeze(0).unsqueeze(0)
        pad = self.compute_padsize(crop_img.shape[2], crop_img.shape[3], 56)
        if any(pad):
            crop_img = nn.functional.pad(crop_img, pad)
            crop_mask = nn.functional.pad(crop_mask, pad)

        crop_logits = self.forward_feature(crop_img, crop_mask)[0]
        if any(pad):
            l, t = pad[0], pad[2]
            crop_logits = crop_logits[:, t:t + (y2 - y1), l:l + (x2 - x1)]
        else:
            l = t = 0

        crop_region_mask = crop_mask[0, 0]
        if any(pad):
            crop_region_mask = crop_region_mask[t:t + (y2 - y1), l:l + (x2 - x1)]
        crop_region_mask = crop_region_mask > 0.5
        if crop_region_mask.sum() == 0:
            return None

        crop_query_scores = crop_logits[:, crop_region_mask].mean(dim=1)
        crop_class_scores = self._collapse_query_logits(crop_query_scores[:, None, None])[:, 0, 0]
        return crop_class_scores

    def _apply_slice_region_cropclip(self, seg_logit, instance_mask, img):
        main_seed = self._compute_seed_prediction(seg_logit, self.prob_thd)
        main_pred = self._predict_with_region_strategy(
            seg_logit,
            instance_mask,
            prob_thd=self.prob_thd,
            use_region_consensus=False)
        aux_pred = self._predict_with_region_strategy(
            seg_logit,
            instance_mask,
            prob_thd=self.fusion_aux_prob_thd,
            use_region_consensus=True)

        fused_pred = main_pred.clone()
        fallback_ids = self._resolve_class_ids(self.fusion_fallback_classes)
        protected_ids = self._resolve_class_ids(self.fusion_protected_classes)

        for region_mask in self._iter_region_masks(instance_mask):
            area_ratio = float(region_mask.float().mean().item())
            if area_ratio >= self.fusion_region_area_thd:
                continue

            main_cls = int(torch.mode(main_pred[0][region_mask])[0].item())
            aux_cls = int(torch.mode(aux_pred[0][region_mask])[0].item())
            if main_cls == aux_cls:
                continue
            if main_cls in protected_ids:
                continue
            if aux_cls not in fallback_ids:
                continue

            _, main_seed_ratio = self._region_main_seed_ratio(main_seed, region_mask)
            if main_seed_ratio >= self.fusion_main_ratio_thd:
                continue

            main_margin, _ = self._region_main_margin(seg_logit, region_mask, main_cls)
            if main_margin >= self.fusion_main_margin_thd:
                continue

            crop_scores = self._compute_region_crop_scores(img, region_mask)
            if crop_scores is None:
                continue

            candidate_classes = sorted(set([main_cls, aux_cls]) | fallback_ids)
            best_cls = main_cls
            best_score = float(crop_scores[main_cls].item())
            for cls_idx in candidate_classes:
                cls_score = float(crop_scores[cls_idx].item())
                if cls_score > best_score:
                    best_score = cls_score
                    best_cls = int(cls_idx)

            if best_cls == main_cls:
                continue
            if best_cls in protected_ids:
                continue
            if best_cls not in fallback_ids:
                continue

            main_crop_score = float(crop_scores[main_cls].item())
            if best_score - main_crop_score <= self.fusion_crop_score_margin_thd:
                continue

            fused_pred[0][region_mask] = best_cls

        return fused_pred

    def _apply_region_consensus(self, seg_pred, seg_logit, region_mask):
        if region_mask.sum() == 0:
            return

        region_pixels = seg_pred[0][region_mask]
        pixel_top1 = torch.mode(region_pixels)[0]
        pixel_top1_ratio = float((region_pixels == pixel_top1).sum().item()) / float(region_pixels.numel())
        region_mean_logits = seg_logit[:, region_mask].mean(dim=1)
        top2_scores, top2_indices = torch.topk(region_mean_logits, k=min(2, self.num_classes), dim=0)
        region_margin = float((top2_scores[0] - top2_scores[-1]).item()) if len(top2_scores) > 1 else 1.0
        region_area_ratio = float(region_mask.float().mean().item())

        region_embed = self._build_region_embed(region_mean_logits)
        text_scores = self._region_text_prior_scores(region_embed)
        text_top2_indices = torch.topk(text_scores, k=min(2, self.num_classes), dim=0).indices
        text_top1 = int(text_top2_indices[0].item())
        background_override = (
            int(pixel_top1.item()) == 0 and
            text_top1 != 0 and
            float(text_scores[text_top1].item() - text_scores[0].item()) > self.background_override_margin
        )

        unstable = background_override or (
            region_area_ratio < self.small_region_area_thd and
            text_top1 != int(pixel_top1.item()) and
            (
                pixel_top1_ratio < self.region_top1_ratio_thd or
                region_margin < self.region_margin_thd
            )
        )

        if not unstable:
            seg_pred[0][region_mask] = pixel_top1
            return

        candidate_classes = torch.unique(torch.cat([
            pixel_top1.view(1),
            top2_indices.view(-1),
            text_top2_indices.view(-1),
        ]))
        best_class = None
        best_score = None
        for cls_idx in candidate_classes.tolist():
            fused_score = (
                self.region_consensus_ratio * float(region_mean_logits[cls_idx].item()) +
                (1.0 - self.region_consensus_ratio) * float(text_scores[cls_idx].item())
            )
            if best_score is None or fused_score > best_score:
                best_score = fused_score
                best_class = int(cls_idx)
        seg_pred[0][region_mask] = best_class

    def _load_precomputed_mask_record(self, img_path):
        if self.instance_mask_path is None:
            return None
        record_path = os.path.join(self.instance_mask_path, Path(img_path).stem + '.npz')
        if not os.path.exists(record_path):
            raise FileNotFoundError(record_path)
        with np.load(record_path, allow_pickle=True) as record:
            return {key: record[key] for key in record.files}

    def _load_detector_box_record(self, img_path):
        if self.detector_box_mode == 'none' or self.detector_box_path is None:
            return None
        record_path = os.path.join(self.detector_box_path, Path(img_path).stem + '.npz')
        if not os.path.exists(record_path):
            return None
        with np.load(record_path, allow_pickle=True) as record:
            return dict(
                boxes=torch.from_numpy(record['boxes']).to(self.device).float(),
                class_ids=torch.from_numpy(record['class_ids']).to(self.device).long(),
                scores=torch.from_numpy(record['scores']).to(self.device).float(),
            )

    def _load_instance_mask_and_prior(self, img_path):
        if self.mask_generator_type is not None:
            return self.generate_mask(img_path), None

        record = self._load_precomputed_mask_record(img_path)
        instance_mask = torch.from_numpy(record['instance_mask']).to(self.device)
        external_prior = None
        if (
            self.external_prior_mode == 'groundedsam2_region' and
            'region_class_ids' in record and
            'region_scores' in record
        ):
            external_prior = dict(
                region_class_ids=torch.from_numpy(record['region_class_ids']).to(self.device).long(),
                region_scores=torch.from_numpy(record['region_scores']).to(self.device).float(),
            )
            if 'region_boxes' in record:
                external_prior['region_boxes'] = torch.from_numpy(record['region_boxes']).to(self.device).long()
        return instance_mask, external_prior

    def _apply_external_region_prior(self, seg_pred, seg_logit, instance_mask, external_prior):
        target_ids = self._resolve_class_ids(self.external_prior_target_classes)
        protected_ids = self._resolve_class_ids(self.external_prior_protected_classes)
        region_class_ids = external_prior['region_class_ids']
        region_scores = external_prior['region_scores']
        region_ids = torch.unique(instance_mask)
        region_ids = region_ids[region_ids > 0]

        for region_id in region_ids.tolist():
            prior_index = int(region_id) - 1
            if prior_index < 0 or prior_index >= region_class_ids.numel():
                continue

            ext_cls = int(region_class_ids[prior_index].item())
            ext_score = float(region_scores[prior_index].item())
            if ext_cls not in target_ids:
                continue
            if ext_cls in protected_ids:
                continue
            if ext_score < self.external_prior_score_thd:
                continue

            region_mask = instance_mask == int(region_id)
            area_ratio = float(region_mask.float().mean().item())
            if area_ratio >= self.external_prior_area_thd:
                continue

            current_cls = int(torch.mode(seg_pred[0][region_mask])[0].item())
            if current_cls in protected_ids:
                continue
            if current_cls == ext_cls:
                continue

            margin, _ = self._region_main_margin(seg_logit, region_mask, current_cls)
            if margin >= self.external_prior_margin_thd:
                continue

            seg_pred[0][region_mask] = ext_cls

    def _region_box_overlap(self, region_mask, box):
        x1, y1, x2, y2 = [int(round(v)) for v in box.tolist()]
        height, width = region_mask.shape
        x1 = min(max(x1, 0), width)
        x2 = min(max(x2, 0), width)
        y1 = min(max(y1, 0), height)
        y2 = min(max(y2, 0), height)
        if x2 <= x1 or y2 <= y1:
            return 0.0
        box_mask = torch.zeros_like(region_mask, dtype=torch.bool)
        box_mask[y1:y2, x1:x2] = True
        intersection = torch.logical_and(region_mask, box_mask).sum().item()
        region_area = max(int(region_mask.sum().item()), 1)
        return float(intersection) / float(region_area)

    def _apply_detector_box_rerank(self, seg_pred, seg_logit, instance_mask, detector_record):
        target_ids = self._resolve_class_ids(self.detector_target_classes)
        protected_ids = self._resolve_class_ids(self.detector_protected_classes)
        boxes = detector_record['boxes']
        class_ids = detector_record['class_ids']
        scores = detector_record['scores']

        for region_mask in self._iter_region_masks(instance_mask):
            area_ratio = float(region_mask.float().mean().item())
            if area_ratio >= self.detector_area_thd:
                continue

            current_cls = int(torch.mode(seg_pred[0][region_mask])[0].item())
            if current_cls in protected_ids:
                continue

            margin, region_probs = self._region_main_margin(seg_logit, region_mask, current_cls)
            if margin >= self.detector_margin_thd:
                continue

            target_support = {}
            for box, cls_id, score in zip(boxes, class_ids, scores):
                cls_id = int(cls_id.item())
                score = float(score.item())
                if cls_id not in target_ids:
                    continue
                if score < self.detector_score_thd:
                    continue
                overlap = self._region_box_overlap(region_mask, box)
                if overlap < self.detector_iou_thd:
                    continue
                target_support[cls_id] = max(target_support.get(cls_id, 0.0), score * overlap)

            if not target_support:
                continue

            best_cls = max(target_support, key=target_support.get)
            if best_cls == current_cls:
                continue

            current_prob = float(region_probs[current_cls].item())
            if target_support[best_cls] - current_prob <= self.detector_gain_thd:
                continue

            seg_pred[0][region_mask] = int(best_cls)

    def set_mask_generator(self, generator_type):
        self.mask_generator_type = generator_type
        if generator_type == 'eomt':
            self.mask_generator = get_eomt(
                cfg_file="eomt_large_640.yaml",
                use_compile=self._resolve_device_type(self.device) == 'cuda',
                device=self.device,
            )
        elif generator_type == 'mask2former':
            self.processor = AutoImageProcessor.from_pretrained("facebook/mask2former-swin-large-coco-panoptic")
            self.mask_generator = Mask2FormerForUniversalSegmentation.from_pretrained("facebook/mask2former-swin-large-coco-panoptic", device_map=self.device)
            logging.disable(logging.WARNING)
        elif generator_type == 'entityseg':
            self.confidence_threshold = 0.5
            self.mask_generator = get_entityseg(cfg_file="mask2former_hornet_3x.yaml", ckpt_path="Mask2Former_hornet_3x_576d0b.pth")
        elif generator_type in {'sam2', 'sam2_large', 'sam2_small', 'sam2_tiny', 'sam2_base_plus'}:
            sam2_variants = {
                'sam2': ("sam2_hiera_l.yaml", "sam2_hiera_large.pt"),
                'sam2_large': ("sam2_hiera_l.yaml", "sam2_hiera_large.pt"),
                'sam2_small': ("sam2_hiera_s.yaml", "sam2_hiera_small.pt"),
                'sam2_tiny': ("sam2_hiera_t.yaml", "sam2_hiera_tiny.pt"),
                'sam2_base_plus': ("sam2_hiera_b+.yaml", "sam2_hiera_base_plus.pt"),
            }
            model_cfg, checkpoint_path = sam2_variants[generator_type]
            sam2 = build_sam2(model_cfg, checkpoint_path, device=self.device, apply_postprocessing=False)
            if self.use_half:
                sam2 = sam2.half()
            self.mask_generator = SAM2AutomaticMaskGenerator(
                model=sam2,
                points_per_side=8,
                pred_iou_thresh=0.4,
                stability_score_thresh=0.4,
                multimask_output=False,
            )

    def generate_mask(self, img_path):
        # output shape: [H, W];
        # type is int and the minimum denotes the union of unsegmented regions

        if self.mask_generator_type is None:
            record = self._load_precomputed_mask_record(img_path)
            instance_mask = torch.from_numpy(record['instance_mask']).to(self.device)
        elif self.mask_generator_type == 'eomt':
            img = tv_tensors.Image(Image.open(img_path).convert("RGB"))
            if self.use_half:
                autocast_ctx = torch.autocast(dtype=torch.float16, device_type="cuda")
            else:
                autocast_ctx = nullcontext()
            with torch.inference_mode(), autocast_ctx:
                imgs = [img.to(self.device)]
                img_sizes = [img.shape[-2:] for img in imgs]

                transformed_imgs = self.mask_generator.resize_and_pad_imgs_instance_panoptic(imgs)
                mask_logits_per_layer, class_logits_per_layer = self.mask_generator(transformed_imgs)
                mask_logits = F.interpolate(mask_logits_per_layer[-1], self.mask_generator.img_size, mode="bilinear")
                mask_logits = self.mask_generator.revert_resize_and_pad_logits_instance_panoptic(mask_logits, img_sizes)

                preds = self.mask_generator.to_per_pixel_preds_panoptic(
                    mask_logits,
                    class_logits_per_layer[-1],
                    self.mask_generator.stuff_classes,
                    self.mask_generator.mask_thresh,
                    self.mask_generator.overlap_thresh,
                )[0]

            instance_mask = preds[..., 1]
        elif self.mask_generator_type == 'mask2former':
            image = Image.open(img_path).convert("RGB")
            inputs = self.processor(image, return_tensors="pt").to(self.device)

            if self.use_half:
                autocast_ctx = torch.autocast("cuda", dtype=torch.float16)
            else:
                autocast_ctx = nullcontext()
            with torch.inference_mode(), autocast_ctx:
                outputs = self.mask_generator(**inputs)

            result = self.processor.post_process_panoptic_segmentation(outputs, target_sizes=[image.size[::-1]])[0]
            instance_mask = result["segmentation"]
        elif self.mask_generator_type == 'entityseg':
            img = read_image(img_path, format="BGR")
            if self.use_half:
                autocast_ctx = torch.autocast("cuda", dtype=torch.float16)
            else:
                autocast_ctx = nullcontext()
            with torch.inference_mode(), autocast_ctx:
                predictions = self.mask_generator(img)

            pred_masks = predictions["instances"].pred_masks
            pred_scores = predictions["instances"].scores

            selected_indexes = (pred_scores >= self.confidence_threshold)
            selected_scores = pred_scores[selected_indexes]
            selected_masks = pred_masks[selected_indexes]
            _, m_H, m_W = selected_masks.shape
            instance_mask = torch.zeros((m_H, m_W), dtype=torch.int, device=self.device)

            selected_scores, ranks = torch.sort(selected_scores)
            ranks = ranks + 1
            for index in ranks:
                instance_mask[(selected_masks[index - 1] == 1)] = int(index)
        elif self.mask_generator_type == 'sam2':
            image = Image.open(img_path).convert("RGB")
            image = np.array(image)
            if self.use_half:
                autocast_ctx = torch.autocast("cuda", dtype=torch.float16)
            else:
                autocast_ctx = nullcontext()
            with torch.inference_mode(), autocast_ctx:
                masks = self.mask_generator.generate(image)
            instance_mask = np.zeros((image.shape[0], image.shape[1]), dtype=int)
            if len(masks) != 0:
                sorted_anns = sorted(masks, key=(lambda x: x['area']))  # predicted_iou
                instance_id = 1
                for ann in sorted_anns:
                    m = ann['segmentation']
                    instance_mask[m] = instance_id
                    instance_id += 1
            instance_mask = torch.from_numpy(instance_mask).to(self.device)
        else:
            instance_mask = None

        return instance_mask

    def compute_padsize(self, H: int, W: int, patch_size: int):
        l, r, t, b = 0, 0, 0, 0
        if W % patch_size:
            lr = patch_size - (W % patch_size)
            l = lr // 2
            r = lr - l

        if H % patch_size:
            tb = patch_size - (H % patch_size)
            t = tb // 2
            b = tb - t

        return l, r, t, b

    def _forward(data_samples):
        """
        """

    def inference(self, img, batch_img_metas):
        """
        """

    def encode_decode(self, inputs, batch_img_metas):
        """
        """

    def extract_feat(self, inputs):
        """
        """

    def _stack_batch_gt(self, batch_data_samples):
        gt_semantic_segs = [
            data_sample.gt_sem_seg.data for data_sample in batch_data_samples
        ]
        return torch.stack(gt_semantic_segs, dim=0)

    def loss(self, inputs, data_samples):
        """
        """


def get_cls_idx(path):
    with open(path, 'r') as f:
        name_sets = f.readlines()
    num_cls = len(name_sets)

    class_names, class_indices = [], []
    for idx in range(num_cls):
        names_i = name_sets[idx].split('; ')
        class_names += names_i
        class_indices += [idx for _ in range(len(names_i))]
    class_names = [item.replace('\n', '') for item in class_names]
    return class_names, class_indices
