"""Create a group-isolated train/validation split for paired longitudinal data."""
import argparse
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

parser = argparse.ArgumentParser()
parser.add_argument("--input-csv", required=True)
parser.add_argument("--output-dir", required=True)
parser.add_argument("--patient-column", default="patient_id")
parser.add_argument("--label-column", default="progression_label")
parser.add_argument("--val-size", type=float, default=0.2)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()
df = pd.read_csv(args.input_csv)
for col in [args.patient_column, args.label_column]:
    if col not in df.columns:
        raise SystemExit(f"Missing required column: {col}")
if df[args.patient_column].isna().any():
    raise SystemExit("Missing patient IDs; cannot enforce patient-level isolation.")
if not 0 < args.val_size < 1:
    raise SystemExit("--val-size must be in (0,1)")
splitter = GroupShuffleSplit(n_splits=1, test_size=args.val_size, random_state=args.seed)
train_idx, val_idx = next(splitter.split(df, df[args.label_column], groups=df[args.patient_column]))
train, val = df.iloc[train_idx], df.iloc[val_idx]
assert set(train[args.patient_column]).isdisjoint(set(val[args.patient_column]))
out = Path(args.output_dir)
out.mkdir(parents=True, exist_ok=True)
train.to_csv(out / "train_pairs.csv", index=False)
val.to_csv(out / "val_pairs.csv", index=False)
print(f"Train pairs: {len(train)}; validation pairs: {len(val)}; patients are disjoint.")
print("Train labels:", train[args.label_column].value_counts().sort_index().to_dict())
print("Validation labels:", val[args.label_column].value_counts().sort_index().to_dict())
