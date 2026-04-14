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

### Class-Level IoU Delta

![Class IoU Delta](assets/figures/class_iou_delta_all.png)

### Caseboard

![Caseboard](assets/figures/caseboard.png)

## Repository Scope

This public repository keeps:

- core CorrCLIP modifications
- key experiment configs
- visualization scripts
- selected figures for README presentation

This public repository intentionally does **not** keep:

- `.cache/`
- `work_dirs/`
- customer delivery packages
- internal `docs/ai/` handoff records
- large raw artifacts and transient experiment outputs

## Environment

Recommended environment:

- Python `3.10`
- PyTorch `2.1.2`
- `mmengine==0.10.7`
- `mmcv==2.1.0`
- `mmsegmentation==1.2.2`

Minimal dependency setup:

```bash
conda create -n corrclip python=3.10 -y
conda activate corrclip

pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu121
pip install -U openmim
mim install mmengine==0.10.7
mim install mmcv==2.1.0
pip install mmsegmentation==1.2.2
pip install -r requirements.txt
```

## Evaluation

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

## Included Utilities

- `mca_visualize_voc.py`: representative qualitative and mechanism visualization
- `mca_visualize_voc_all.py`: full VOC21 qualitative/mechanism export
- `plot_voc_class_iou.py`: class-wise IoU delta plots and tables

## Notes On Scope

This repository is not presented as a clean-room rewrite of CorrCLIP. It is a publicized train-free research-and-engineering workspace built from the official CorrCLIP base, focused on:

- reproduction
- method exploration
- ablation tracking
- visualization
- practical delivery

## Acknowledgement

This work is built on top of the official CorrCLIP project and also depends on upstream components such as DINO, SAM2, EoMT, and OpenMMLab tools.

Please also see the original CorrCLIP repository:

- https://github.com/zdk258/CorrCLIP
