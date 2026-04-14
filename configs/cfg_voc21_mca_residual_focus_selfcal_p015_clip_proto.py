_base_ = './cfg_voc21_mca_residual_focus_selfcal_p015.py'

model = dict(
    prototype_bank_mode='region_proto',
    prototype_feature_mode='clip',
    prototype_bank_path='data/prototypes/voc_train_clip_proto.npz',
    prototype_target_classes=['boat', 'bottle', 'chair', 'diningtable', 'pottedplant', 'sofa'],
    prototype_protected_classes=['person', 'tvmonitor'],
    prototype_margin_thd=0.10,
    prototype_area_thd=0.03,
    prototype_gain_thd=0.02,
    prototype_topk=8,
    prototype_context_px=12,
)
