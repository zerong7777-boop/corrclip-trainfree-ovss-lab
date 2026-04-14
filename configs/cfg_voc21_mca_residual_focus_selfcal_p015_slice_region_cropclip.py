_base_ = './cfg_voc21_mca_residual_focus_selfcal_p015.py'

model = dict(
    post_fusion_mode='slice_region_cropclip',
    fusion_aux_prob_thd=0.20,
    fusion_region_area_thd=0.03,
    fusion_main_ratio_thd=0.70,
    fusion_main_margin_thd=0.10,
    fusion_aux_prob_gain_thd=0.02,
    fusion_fallback_classes=['boat', 'bottle', 'diningtable', 'pottedplant', 'sofa'],
    fusion_protected_classes=['person', 'tvmonitor'],
    fusion_crop_score_margin_thd=0.02,
    fusion_crop_context_px=8,
    region_consensus_mode='rtcb',
    region_consensus_ratio=0.75,
    region_top1_ratio_thd=0.55,
    region_margin_thd=0.03,
    small_region_area_thd=0.01,
    background_override_margin=0.20,
)
