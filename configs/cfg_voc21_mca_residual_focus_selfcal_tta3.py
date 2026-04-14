_base_ = './cfg_voc21_mca_residual_focus_selfcal.py'

model = dict(
    tta_scales=(288, 336, 384),
    tta_flip=False,
)
