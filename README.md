# corrclip-trainfree-ovss-lab

Train-free reproduction, extensions, ablations, visualization tools, and open-engineering artifacts for CorrCLIP open-vocabulary semantic segmentation on VOC21.

## Overview

This repository is a cleaned-up public research workspace built on top of the official [CorrCLIP](https://github.com/zdk258/CorrCLIP) codebase. It focuses on:

- reliable reproduction of the official VOC21 baseline
- a train-free first module: **Focused Residual Self-Calibration**
- system-level score boosting with stronger official priors
- qualitative, mechanism, and class-level visualization tooling

The core idea behind the first module is conservative correction rather than path replacement:

- keep the original CorrCLIP visual path as the main path
- identify anomalous tokens within each region
- apply selective residual correction only where needed

This avoids the common failure mode where hard mask-conditioned rewrites damage already-useful patch relations.

## Main Results

### Official Reproduced Baseline

- config: `configs/cfg_voc21.py`
- result: `mIoU 74.79`

### First Module Result

- method: `Focused Residual Self-Calibration`
- config: `configs/cfg_voc21_mca_residual_focus_selfcal.py`
- result: `mIoU 74.82`

### Local Best Inference-Enhanced Result

- method: `Focused Residual Self-Calibration + p015`
- config: `configs/cfg_voc21_mca_residual_focus_selfcal_p015.py`
- result: `mIoU 74.92`

### System-Best Result

- method: `CorrCLIP + EoMT + p015`
- command:

```bash
python eval.py \
  --config configs/cfg_voc21.py \
  --cfg-options model.mask_generator=eomt model.prob_thd=0.15
```

- result: `mIoU 75.30`

This means the system-level route exceeds the target threshold of `75.29` on VOC21 while remaining train-free.

## Method Snapshot

### Focused Residual Self-Calibration

The first module contains two parts:

1. **Self-Calibration**
   - compute a region prototype
   - detect anomalous tokens by prototype similarity
   - pull anomalous tokens back toward the region prototype

2. **Focused Residual Mixing**
   - keep CorrCLIP's original path
   - inject a soft same-mask residual branch
   - emphasize correction on background tokens, small-region tokens, and anomalous tokens

This is a strict train-free method. No new trainable parameters are introduced.

## Visualization

### Qualitative Comparison

![Qualitative](assets/figures/person_qualitative.png)

### Mechanism Visualization

![Mechanism](assets/figures/person_mechanism.png)

### Per-Class Delta

![Class Delta](assets/figures/class_iou_delta_all.png)

### Caseboard

![Caseboard](assets/figures/caseboard.png)

## Gradio Demo

This repository also includes a lightweight Chinese Gradio demo for single-image segmentation. It keeps the same train-free system-best route used in evaluation:

```bash
python demo_gradio_eomt.py --host 0.0.0.0 --port 7860
```

Route:

- config: `configs/cfg_voc21.py`
- mask generator: `eomt`
- probability threshold: `0.15`
- training: none

The page accepts one uploaded image and returns the original image, semantic mask, final segmentation result, and predicted class list. See `GRADIO_EOMT_DEMO_RUN.md` for background startup, stopping, and SSH tunnel access commands.

### Demo Page

![Gradio Home](assets/gradio/gradio_home_zh.png)

### Demo Result

![Gradio Result](assets/gradio/gradio_result_example.png)

### Segmentation Result

![Segmentation Result](assets/gradio/gradio_segmentation_result_focus.png)

## Environment

Recommended:

- Linux / Ubuntu
- NVIDIA GPU
- Python 3.10

Windows CPU is supported only as a feasibility path. Full formal evaluation is recommended on GPU.

## Minimal Evaluation Commands

### Official Reproduced Baseline

```bash
python eval.py --config configs/cfg_voc21.py
```

### System-Best Route

```bash
python eval.py \
  --config configs/cfg_voc21.py \
  --cfg-options model.mask_generator=eomt model.prob_thd=0.15
```

## Repository Scope

This public repository includes:

- the reproduced CorrCLIP workspace used in this project
- train-free extension configs and implementation code
- visualization and analysis scripts
- representative figures used in reporting

It excludes internal delivery packages, private experiment handoff notes, large runtime caches, and customer-only artifacts.

## License

The repository root uses the MIT license for the original glue code, engineering scripts, documentation, and public packaging work added in this project.

Included upstream or third-party components keep their own licenses:

- `CropFormer/` -> see `CropFormer/LICENSE`
- `eomt/` -> see `eomt/LICENSE`
- `third_party/dino-main/` -> see `third_party/dino-main/LICENSE`

See `THIRD_PARTY_NOTICES.md` for a concise licensing map before redistribution or reuse.

## Release Notes

The first public repository release summary is documented in `RELEASE_NOTES.md`.

## Acknowledgement

This workspace builds on top of the official CorrCLIP implementation and reuses upstream components where needed:

- CorrCLIP
- EoMT
- SAM2
- DINO / DINOv2
- CropFormer / EntitySeg related code paths
