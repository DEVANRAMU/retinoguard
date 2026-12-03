# RetinaGuard

**A lesion-aware, uncertainty-calibrated and edge-efficient research framework for diabetic retinopathy (DR) image analysis.**

RetinaGuard is a research and educational prototype based on the project's design document. It is **not a clinically validated diagnostic device** and must not replace an ophthalmologist's examination, diagnosis or treatment decisions.

## Project components

| Component | Implementation in this repository | Required evidence/data |
|---|---|---|
| Five-grade DR grading | EfficientNet-B0 classifier and PyTorch Lightning training/evaluation | Fundus images labelled 0–4 |
| Lesion segmentation | Attention U-Net, mask dataset and segmentation training module | Images with aligned pixel-level lesion masks |
| Longitudinal comparison | Shared-weight Siamese EfficientNet-B0 with cross-attention | Two genuine visits from the same patient |
| Progression estimation | Project-defined RetinaGuard-TNet head and training path | Patient-linked follow-up pairs with defined progression labels |
| Uncertainty | MC Dropout, entropy and calibration metrics | Held-out data for calibration |
| Edge deployment | ONNX export command | Trained checkpoint and target-device measurement |

**Important:** APTOS, EyePACS and IDRiD grading images are not automatically longitudinal records. Never pair unrelated images and call them patient follow-up visits. Progression modelling should only be trained and evaluated when genuine patient IDs, dates, intervals and defensible progression labels are available.

## 1. Windows + NVIDIA setup

Use Python 3.10 and PowerShell. Install Git, Python and a current NVIDIA driver first.

```powershell
git clone https://github.com/DEVANRAMU/retinoguard.git
cd retinoguard

py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install the CUDA-enabled PyTorch and torchvision wheels matching your NVIDIA driver from the official selector: https://pytorch.org/get-started/locally/

Then install the remaining requirements:

```powershell
pip install -r requirements.txt
pip install -r requirements-dev.txt
python -m retinaguard.cli check-env
```

The environment check should report `CUDA available: True` and your GPU name before you start GPU training. On Windows, start with `num_workers: 0`; lower `batch_size` if GPU memory is insufficient.

## 2. Prepare the grading dataset

The grading CSV must contain `image_path,label`; adding `patient_id` is strongly recommended so the split helper can keep a patient's images together.

```csv
image_path,label,patient_id
D:/datasets/retina/images/img001.png,0,patient_001
D:/datasets/retina/images/img002.png,2,patient_002
```

For Kaggle EyePACS `trainLabels.csv`, the helper can map labels to image paths:

```powershell
python scripts/build_csv_from_kaggle_labels.py --labels-csv data/raw/trainLabels.csv --images-dir data/raw/train --output-csv data/all_labels.csv
python scripts/make_patient_split.py --input-csv data/all_labels.csv --output-dir data/splits --patient-column patient_id --label-column label --val-size 0.2 --seed 42
```

Check the helper's patient grouping assumption against your actual filename convention before relying on it. If the dataset does not provide patient IDs, do not claim patient-disjoint evaluation. Dataset downloads, credentials and usage terms are your responsibility; never commit credentials, raw images or patient-identifiable information to GitHub.

More detail: [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md).

## 3. Train the five-grade baseline

Review `configs/default.yaml` and check the CSV paths, data root, batch size and number of epochs. Run:

```powershell
python train.py --config configs/default.yaml
```

The best and last checkpoints are saved in `outputs/checkpoints/`; TensorBoard events are saved in `outputs/logs/`.

Monitor training with:

```powershell
tensorboard --logdir outputs/logs
```

For the local APTOS 2019 GPU run, see [docs/APTOS2019_LOCAL_RUN.md](docs/APTOS2019_LOCAL_RUN.md). It covers the dataset CSV preparation, GPU-only config, resume option, and localhost upload page.

## 4. Evaluate a grading checkpoint

Use the checkpoint produced by training:

```powershell
python -m retinaguard.cli evaluate-grading --config configs/default.yaml --checkpoint "outputs/checkpoints/your-best-checkpoint.ckpt" --mc-samples 20
```

The evaluation writes metrics to `outputs/evaluation/grading_metrics.json`, including accuracy, balanced accuracy, macro-F1, quadratic weighted kappa, confusion matrix, class-wise sensitivity/specificity, Brier score and expected calibration error. Use an untouched, patient-disjoint test set for final reported performance; validation results are not final test results.

## 5. Lesion segmentation

Segmentation CSV columns are `image_path,mask_path`. Masks must be single-channel integer images: 0 background, 1 microaneurysm, 2 haemorrhage, 3 exudate. The provided loader expects these combined class-coded masks; separate lesion masks from a source dataset need a careful conversion step that preserves annotation meaning.

Configure `configs/segmentation.yaml`, then run:

```powershell
python -m retinaguard.cli train-segmentation --config configs/segmentation.yaml
```

The segmentation architecture and training loop are included, but suitable aligned lesion annotations are required before meaningful segmentation results can be claimed.

## 6. Longitudinal progression

Longitudinal CSV columns are:

```text
baseline_image_path,followup_image_path,progression_label,patient_id,baseline_date,followup_date
```

Each pair must be two confirmed visits for the same patient, with follow-up later than baseline. Configure `configs/temporal.yaml` and run only when this data exists:

```powershell
python -m retinaguard.cli train-temporal --config configs/temporal.yaml
python -m retinaguard.cli evaluate-temporal --config configs/temporal.yaml --checkpoint "outputs/temporal_checkpoints/your-best-checkpoint.ckpt"
```

This module is an experimental project-defined architecture, not a clinically validated progression predictor.

## 7. Local prediction interface and ONNX

After training a grading checkpoint, install the optional interface dependency and launch:

```powershell
pip install gradio
python -m retinaguard.cli serve --checkpoint "outputs/checkpoints/your-best-checkpoint.ckpt"
```

For ONNX export:

```powershell
python -m retinaguard.cli export-onnx --checkpoint "outputs/checkpoints/your-best-checkpoint.ckpt" --output outputs/retinaguard_grading.onnx
```

Measure latency, model size, memory and accuracy on the intended device before making edge-efficiency claims. Quantisation is not automatically enabled.

## 8. Tests

Run the model smoke tests:

```powershell
pytest -q
```

These check architecture output shapes and selected utilities; they are not a substitute for training and evaluating on the target dataset/GPU.

## Implementation status and limitations

The source code for the grading, segmentation and temporal model components, data loaders, Lightning modules, command-line training/evaluation paths, metrics, uncertainty utilities, inference helpers and setup scripts is included. The APTOS 2019 grading workflow was run locally on an NVIDIA RTX 4050 Laptop GPU. The final recorded validation accuracy was 73.6% (13 epochs); this is a validation result, not an independent test result or clinical validation. No retinal dataset or trained checkpoint is included. Five local prediction-page captures are in [examples/prediction_screenshots](examples/prediction_screenshots).

See [docs/IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md) for the current implementation boundaries and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution and data-use notes.
