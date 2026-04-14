_base_ = './cfg_voc21_mca_residual_focus_selfcal.py'

model = dict(
    query_template_mode='openai_full',
    enable_text_prior_expansion=False,
    region_consensus_mode='rtcb',
    region_consensus_ratio=0.75,
    region_top1_ratio_thd=0.55,
    region_margin_thd=0.03,
    small_region_area_thd=0.01,
    background_override_margin=0.20,
)
