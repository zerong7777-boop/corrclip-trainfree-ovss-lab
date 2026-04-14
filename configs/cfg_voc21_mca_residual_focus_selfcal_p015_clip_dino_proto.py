_base_ = './cfg_voc21_mca_residual_focus_selfcal_p015_clip_proto.py'

model = dict(
    prototype_feature_mode='clip_dino',
    prototype_bank_path='data/prototypes/voc_train_clip_dino_proto.npz',
)
