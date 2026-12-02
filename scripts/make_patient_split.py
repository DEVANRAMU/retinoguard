import argparse
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

parser = argparse.ArgumentParser(description="Create patient-disjoint DR train/validation splits.")
parser.add_argument("--input-csv", required=True)
parser.add_argument("--output-dir", default="data/splits")
parser.add_argument("--patient-column", default="patient_id")
parser.add_argument("--label-column", default="label")
parser.add_argument("--val-size", type=float, default=0.2)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()
df = pd.read_csv(args.input_csv)
for col in [args.patient_column, args.label_column, "image_path"]:
    if col not in df.columns:
        raise SystemExit(f"CSV missing required column: {col}")
if df[args.patient_column].isna().any():
    raise SystemExit("Missing patient IDs: patient-isolated splits cannot be guaranteed.")
if not 0 < args.val_size < 1:
    raise SystemExit("--val-size must be between 0 and 1")
split = GroupShuffleSplit(n_splits=1, test_size=args.val_size, random_state=args.seed)
train_idx, val_idx = next(split.split(df, df[args.label_column], groups=df[args.patient_column]))
train, val = df.iloc[train_idx], df.iloc[val_idx]
assert set(train[args.patient_column]).isdisjoint(set(val[args.patient_column]))
out = Path(args.output_dir)
out.mkdir(parents=True, exist_ok=True)
train.to_csv(out / "train.csv", index=False)
val.to_csv(out / "val.csv", index=False)
print(f"Train: {len(train)} images / {train[args.patient_column].nunique()} patients")
print(f"Val:   {len(val)} images / {val[args.patient_column].nunique()} patients")
print("Train label counts:", train[args.label_column].value_counts().sort_index().to_dict())
print("Val label counts:  ", val[args.label_column].value_counts().sort_index().to_dict())
