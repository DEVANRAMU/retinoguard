"""Build RetinaGuard CSVs from APTOS 2019 training files.

APTOS provides image IDs and diagnosis labels but no patient IDs. The output is
therefore not patient-disjoint. Use supplied train/validation CSVs when present;
otherwise the training labels are split by image and stratified by diagnosis.
"""
import argparse
import csv
import random
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create RetinaGuard train/validation CSVs from APTOS 2019."
    )
    parser.add_argument("--labels-csv", default="data/aptos2019/train.csv")
    parser.add_argument("--images-dir", default="data/aptos2019/train_images")
    parser.add_argument("--validation-csv")
    parser.add_argument("--validation-images-dir", default="data/aptos2019/val_images")
    parser.add_argument("--output-dir", default="data/splits/aptos2019")
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not 0 < args.val_size < 1:
        parser.error("--val-size must be between 0 and 1")

    def load_split(csv_path: str, images_dir: str) -> list[dict[str, str]]:
        with Path(csv_path).open(newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            if not {"id_code", "diagnosis"}.issubset(reader.fieldnames or []):
                raise SystemExit(f"Expected columns id_code, diagnosis in {csv_path}")
            labels = list(reader)

        if not labels:
            raise SystemExit(f"No labels found in {csv_path}")
        if not {"id_code", "diagnosis"}.issubset(labels[0]):
            raise SystemExit(f"Expected columns id_code, diagnosis in {csv_path}")

        rows, missing = [], []
        image_root = Path(images_dir)
        for row in labels:
            image_id = str(row["id_code"])
            image_path = next(
                (
                    candidate
                    for suffix in (".png", ".jpg", ".jpeg", ".tif", ".tiff")
                    if (candidate := image_root / f"{image_id}{suffix}").is_file()
                ),
                None,
            )
            if image_path is None:
                missing.append(image_id)
                continue
            diagnosis = int(row["diagnosis"])
            if diagnosis not in range(5):
                raise SystemExit(f"Invalid APTOS diagnosis {diagnosis} for {image_id}")
            rows.append({"image_path": str(image_path.resolve()), "label": diagnosis})

        if missing:
            raise SystemExit(
                f"{len(missing)} labelled images are missing from {image_root}; "
                f"examples: {', '.join(missing[:10])}"
            )
        if not rows:
            raise SystemExit(f"No labelled images found from {csv_path}")
        return rows

    train = load_split(args.labels_csv, args.images_dir)
    if args.validation_csv:
        val = load_split(args.validation_csv, args.validation_images_dir)
    else:
        by_label: dict[int, list[dict[str, str]]] = {}
        for row in train:
            by_label.setdefault(int(row["label"]), []).append(row)
        rng = random.Random(args.seed)
        train_rows, val = [], []
        for rows in by_label.values():
            rng.shuffle(rows)
            val_count = min(len(rows) - 1, max(1, round(len(rows) * args.val_size)))
            val.extend(rows[:val_count])
            train_rows.extend(rows[val_count:])
        train = train_rows
        rng.shuffle(train)
        rng.shuffle(val)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    def write_split(filename: str, rows: list[dict[str, str]]) -> None:
        with (output_dir / filename).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=["image_path", "label"])
            writer.writeheader()
            writer.writerows(rows)

    write_split("train.csv", train)
    write_split("val.csv", val)

    def counts(rows: list[dict[str, str]]) -> dict[int, int]:
        result: dict[int, int] = {}
        for row in rows:
            label = int(row["label"])
            result[label] = result.get(label, 0) + 1
        return dict(sorted(result.items()))

    print(f"Train: {len(train)} images; label counts: {counts(train)}")
    print(f"Val:   {len(val)} images; label counts: {counts(val)}")
    split_type = "provided" if args.validation_csv else "stratified by image"
    print(f"Validation split: {split_type}; APTOS does not provide patient IDs.")


if __name__ == "__main__":
    main()
