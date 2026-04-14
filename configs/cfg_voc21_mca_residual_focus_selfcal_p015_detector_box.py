_base_ = './cfg_voc21_mca_residual_focus_selfcal_p015.py'

model = dict(
    detector_box_mode='box_prior',
    detector_box_path='data/detector_boxes/voc_box_prior',
    detector_target_classes=['boat', 'bottle', 'chair', 'diningtable', 'pottedplant', 'sofa'],
    detector_protected_classes=['person', 'tvmonitor'],
    detector_score_thd=0.35,
    detector_area_thd=0.03,
    detector_margin_thd=0.10,
    detector_iou_thd=0.20,
    detector_gain_thd=0.02,
)
