_base_ = './cfg_voc21_mca_residual_focus_selfcal.py'

model = dict(
    query_template_mode='rtcb_voc',
    enable_text_prior_expansion=True,
    region_consensus_mode='none',
)
