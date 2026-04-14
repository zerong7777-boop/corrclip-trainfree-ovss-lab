_base_ = './cfg_voc21_mca_residual_focus_selfcal_p015.py'

model = dict(
    mask_generator='sam2',
)
