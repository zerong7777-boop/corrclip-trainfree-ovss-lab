_base_ = './cfg_voc21_mca_residual_focus_selfcal_p015.py'

model = dict(
    instance_mask_path='data/region_masks/voc_groundedsam2',
)
