_base_ = './cfg_voc21_mca_residual_focus_selfcal.py'

model = dict(
    mask_generator='mask2former',
)
