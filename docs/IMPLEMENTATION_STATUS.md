# Implementation status

## Code included
- EfficientNet-B0 five-class grading architecture and Lightning training/evaluation entry points.
- CSV-based retinal image loading, class weighting and patient-group split helper.
- Attention U-Net model and segmentation data/training components.
- Shared-weight Siamese EfficientNet-B0 with cross-attention and a project-defined RetinaGuard-TNet progression head.
- Longitudinal pair CSV loader with required patient/date fields.
- MC Dropout uncertainty utility, grading metrics, ONNX export entry point and optional Gradio interface.

## Not established by source code alone
- No dataset is included and no model has been trained on the user's data.
- No accuracy, segmentation Dice/IoU, progression, calibration or inference-latency results are claimed.
- Segmentation requires correctly aligned, class-encoded lesion masks.
- Progression requires genuine patient-linked follow-up data and defined outcome labels.
- Uncertainty requires calibration on held-out validation data.
- Edge efficiency requires benchmarking on the target device.
- This prototype is not clinically validated and must not guide patient treatment decisions.
