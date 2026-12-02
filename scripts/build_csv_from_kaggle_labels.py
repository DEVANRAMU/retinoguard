"""Build RetinaGuard CSV from Kaggle EyePACS trainLabels.csv."""
import argparse
from pathlib import Path
import pandas as pd

parser = argparse.ArgumentParser(description="Map Kaggle image/level labels to image_path,label,patient_id CSV.")
parser.add_argument("--labels-csv", required=True, help="Kaggle trainLabels.csv with image and level columns")
parser.add_argument("--images-dir", required=True, help="Directory containing retinal images")
parser.add_argument("--output-csv", default="data/all_labels.csv")
args = parser.parse_args()
labels = pd.read_csv(args.labels_csv)
if not {"image", "level"}.issubset(labels.columns):
    raise SystemExit("Expected Kaggle trainLabels.csv columns: image, level")
image_dir = Path(args.images_dir)
rows, missing = [], []
for row in labels.itertuples(index=False):
    stem = str(row.image)
    path = None
    for suffix in [".jpeg", ".jpg", ".png", ".tif", ".tiff"]:
        candidate = image_dir / (stem if stem.lower().endswith(suffix) else stem + suffix)
        if candidate.is_file():
            path = candidate
            break
    if path is None:
        missing.append(stem)
        continue
    # Group left/right images by patient only when filenames encode laterality that way.
    patient_id = stem.rsplit("_", 1)[0] if stem.lower().endswith(("_left", "_right")) else stem
    rows.append({"image_path": str(path.resolve()), "label": int(row.level), "patient_id": patient_id})
if not rows:
    raise SystemExit("No images matched. Check the image directory and extensions.")
out = Path(args.output_csv)
out.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(out, index=False)
print(f"Wrote {len(rows)} rows to {out}; missing image files: {len(missing)}")
if missing[:10]:
    print("Examples not found:", ", ".join(missing[:10]))
