# RetinaGuard data formats

## DR grading CSV
Required columns: `image_path,label`; include `patient_id` to support leakage-resistant splitting.

```csv
image_path,label,patient_id
D:/datasets/retina/images/img001.png,0,patient_001
D:/datasets/retina/images/img002.png,2,patient_002
```

Labels are integers 0–4: No DR, Mild, Moderate, Severe NPDR, Proliferative DR. Paths can be absolute or relative to `data_root`.

## Lesion segmentation CSV
Columns: `image_path,mask_path`. Each mask is a single-channel integer image with pixel labels 0 background, 1 microaneurysm, 2 haemorrhage and 3 exudate. Confirm alignment and source annotation semantics before training.

## Longitudinal pair CSV
Columns: `baseline_image_path,followup_image_path,progression_label,patient_id,baseline_date,followup_date`. The same patient must have both images and follow-up date later than baseline. The label must represent a defined progression outcome. Public grading datasets are not automatically longitudinal; do not create pairs from unrelated images.
