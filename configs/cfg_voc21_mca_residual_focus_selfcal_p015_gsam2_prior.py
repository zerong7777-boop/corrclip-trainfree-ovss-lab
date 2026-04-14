_base_ = './cfg_voc21_mca_residual_focus_selfcal_p015_gsam2_maskonly.py'

model = dict(
    external_prior_mode='groundedsam2_region',
    external_prior_score_thd=0.35,
    external_prior_area_thd=0.03,
    external_prior_margin_thd=0.10,
    external_prior_target_classes=['boat', 'bottle', 'diningtable', 'pottedplant', 'sofa'],
    external_prior_protected_classes=['person', 'tvmonitor'],
)
