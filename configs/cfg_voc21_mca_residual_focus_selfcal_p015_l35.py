_base_ = './cfg_voc21_mca_residual_focus_selfcal.py'

model = dict(
    prob_thd=0.15,
    logit_scale=35,
)
