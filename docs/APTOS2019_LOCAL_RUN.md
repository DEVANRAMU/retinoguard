# APTOS 2019 local GPU run

This workflow expects the APTOS 2019 training labels and image folders available locally. It does not download or commit the dataset. The `configs/aptos2019.yaml` configuration explicitly selects the GPU and mixed precision; training stops with an error if CUDA is unavailable.

## Prepare CSV files

From the repository root, create the train and validation CSVs. Adjust the paths to match the extracted dataset:

```powershell
python scripts/prepare_aptos.py `
  --labels-csv "C:/datasets/aptos/train.csv" `
  --images-dir "C:/datasets/aptos/train_images" `
  --validation-csv "C:/datasets/aptos/valid.csv" `
  --validation-images-dir "C:/datasets/aptos/val_images" `
  --output-dir data/splits/aptos2019
```

APTOS does not include patient identifiers, so any split made from its labels is image-level rather than patient-disjoint. Preserve the train/validation separation supplied by your dataset when available.

## Train and resume

Confirm the GPU first:

```powershell
python -m retinaguard.cli check-env
```

Then train with the APTOS config:

```powershell
python train.py --config configs/aptos2019.yaml
```

To resume all Lightning training state from a checkpoint:

```powershell
python train.py --config configs/aptos2019.yaml --resume-from "outputs/aptos2019/checkpoints/last.ckpt"
```

Checkpoints and TensorBoard logs are written under `outputs/aptos2019/` and are excluded from Git.

## Start the local upload page

After a checkpoint exists, run `run_local_web.py` from IDLE, or launch `serve_local.py` in the prepared Python environment. The page binds only to `127.0.0.1:8765`, requires CUDA, and processes uploaded images locally without saving them. Open `http://127.0.0.1:8765/` in a browser.

The interface is for research and education only. Its predictions are not medical diagnoses. The five example captures in `examples/prediction_screenshots/` came from validation examples and do not establish clinical performance.
