_base_ = './cfg_voc21.py'

model = dict(
    mca_mode='mca_residual_focus_selfcal',
    query_template_mode='openai_photo_core',
)
