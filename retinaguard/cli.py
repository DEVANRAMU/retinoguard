import argparse
import json
from pathlib import Path

import lightning as L
import numpy as np
import torch
import yaml
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, roc_auc_score,
)
from torch.utils.data import DataLoader

from .data import DRDataModule, FundusCSVDataset, SegmentationDataModule
from .lightning_modules import DRGradingModule, SegmentationModule, TemporalProgressionModule
from .temporal_data import TemporalDataModule, LongitudinalPairDataset
from .metrics import grading_metrics
from .uncertainty import mc_dropout_predict


def read_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def check_env(_):
    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        print("CUDA runtime:", torch.version.cuda)
    else:
        print("GPU not available to this PyTorch installation. Check NVIDIA driver and CUDA-enabled wheel.")


def train_grading(args):
    cfg = read_config(args.config)
    L.seed_everything(int(cfg.get("seed", 42)), workers=True)
    dm = DRDataModule(
        cfg["train_csv"], cfg["val_csv"], cfg.get("data_root", "."),
        cfg.get("image_size", 224), cfg.get("batch_size", 16),
        cfg.get("num_workers", 0), cfg.get("use_class_weights", True),
    )
    dm.setup()
    model = DRGradingModule(
        num_classes=5, pretrained=cfg.get("pretrained", True),
        learning_rate=float(cfg.get("learning_rate", 3e-4)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
        class_weights=dm.class_weights,
        dropout=float(cfg.get("dropout", 0.3)),
    )
    ckptdir = Path(cfg.get("checkpoint_dir", "outputs/checkpoints"))
    ckptdir.mkdir(parents=True, exist_ok=True)
    logger = TensorBoardLogger(save_dir=cfg.get("event_dir", "outputs/logs"), name="grading")
    callbacks = [
        ModelCheckpoint(
            dirpath=ckptdir, filename="best-{epoch:02d}-{val_macro_f1:.3f}",
            monitor="val_macro_f1", mode="max", save_top_k=1, save_last=True,
        ),
        EarlyStopping(monitor="val_loss", mode="min", patience=int(cfg.get("patience", 7))),
        LearningRateMonitor(logging_interval="epoch"),
    ]
    trainer = L.Trainer(
        max_epochs=int(cfg.get("max_epochs", 20)),
        accelerator=cfg.get("accelerator", "auto"), devices="auto",
        precision=cfg.get("precision", "16-mixed" if torch.cuda.is_available() else "32-true"),
        logger=logger, callbacks=callbacks, default_root_dir="outputs",
        log_every_n_steps=10,
    )
    resume_checkpoint = getattr(args, "resume_from", None) or cfg.get("resume_from_checkpoint")
    trainer.fit(model, dm, ckpt_path=resume_checkpoint or None)
    print("Training finished. Best checkpoint:", callbacks[0].best_model_path)


def evaluate_grading(args):
    cfg = read_config(args.config)
    ds = FundusCSVDataset(cfg["val_csv"], cfg.get("data_root", "."), cfg.get("image_size", 224), train=False)
    dl = DataLoader(
        ds, batch_size=int(cfg.get("batch_size", 16)), shuffle=False,
        num_workers=int(cfg.get("num_workers", 0)),
    )
    model = DRGradingModule.load_from_checkpoint(
        args.checkpoint, pretrained=False, class_weights=None, map_location="cpu"
    )
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    ys, ps, all_probs, all_entropy, all_mi = [], [], [], [], []
    for x, y in dl:
        x = x.to(device)
        if args.mc_samples and args.mc_samples >= 2:
            unc = mc_dropout_predict(model.model, x, n_samples=args.mc_samples)
            probs = unc["probabilities"].cpu()
            all_entropy.extend(unc["predictive_entropy"].cpu().tolist())
            all_mi.extend(unc["mutual_information"].cpu().tolist())
        else:
            with torch.inference_mode():
                probs = torch.softmax(model(x), dim=1).cpu()
        pred = probs.argmax(1)
        ys.extend(y.tolist())
        ps.extend(pred.tolist())
        all_probs.extend(probs.tolist())
    result = grading_metrics(ys, ps, all_probs)
    if all_entropy:
        result["mc_dropout"] = {
            "samples_per_image": int(args.mc_samples),
            "mean_predictive_entropy": float(np.mean(all_entropy)),
            "mean_mutual_information": float(np.mean(all_mi)),
        }
    out = Path("outputs/evaluation")
    out.mkdir(parents=True, exist_ok=True)
    (out / "grading_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "classification_report"}, indent=2))
    print("Saved:", out / "grading_metrics.json")


def train_segmentation(args):
    cfg = read_config(args.config)
    L.seed_everything(int(cfg.get("seed", 42)), workers=True)
    dm = SegmentationDataModule(
        cfg["train_csv"], cfg["val_csv"], cfg.get("data_root", "."),
        cfg.get("image_size", 512), cfg.get("batch_size", 4), cfg.get("num_workers", 0),
    )
    dm.setup()
    model = SegmentationModule(
        num_classes=4, learning_rate=float(cfg.get("learning_rate", 1e-4)),
        base_channels=int(cfg.get("base_channels", 32)),
    )
    ckptdir = Path(cfg.get("checkpoint_dir", "outputs/segmentation_checkpoints"))
    ckptdir.mkdir(parents=True, exist_ok=True)
    cb = ModelCheckpoint(
        dirpath=ckptdir, filename="best-{epoch:02d}-{val_lesion_dice_micro:.3f}",
        monitor="val_lesion_dice_micro", mode="max", save_top_k=1, save_last=True,
    )
    trainer = L.Trainer(
        max_epochs=int(cfg.get("max_epochs", 50)),
        accelerator=cfg.get("accelerator", "auto"), devices="auto",
        logger=TensorBoardLogger(save_dir=cfg.get("event_dir", "outputs/segmentation_logs"), name="attention_unet"),
        callbacks=[cb, EarlyStopping(monitor="val_loss", mode="min", patience=10)],
    )
    trainer.fit(model, dm)
    print("Best segmentation checkpoint:", cb.best_model_path)


def train_temporal(args):
    cfg = read_config(args.config)
    L.seed_everything(int(cfg.get("seed", 42)), workers=True)
    dm = TemporalDataModule(
        cfg["train_csv"], cfg["val_csv"], cfg.get("data_root", "."),
        cfg.get("image_size", 224), cfg.get("batch_size", 8), cfg.get("num_workers", 0),
    )
    dm.setup()
    model = TemporalProgressionModule(
        pretrained=cfg.get("pretrained", True),
        learning_rate=float(cfg.get("learning_rate", 1e-4)),
    )
    ckptdir = Path(cfg.get("checkpoint_dir", "outputs/temporal_checkpoints"))
    ckptdir.mkdir(parents=True, exist_ok=True)
    cb = ModelCheckpoint(
        dirpath=ckptdir, filename="best-{epoch:02d}-{val_macro_f1:.3f}",
        monitor="val_macro_f1", mode="max", save_top_k=1, save_last=True,
    )
    trainer = L.Trainer(
        max_epochs=int(cfg.get("max_epochs", 30)),
        accelerator=cfg.get("accelerator", "auto"), devices="auto",
        precision=cfg.get("precision", "16-mixed" if torch.cuda.is_available() else "32-true"),
        logger=TensorBoardLogger(save_dir=cfg.get("event_dir", "outputs/temporal_logs"), name="retinaguard_tnet"),
        callbacks=[cb, EarlyStopping(monitor="val_loss", mode="min", patience=8)],
    )
    trainer.fit(model, dm)
    print("Best temporal checkpoint:", cb.best_model_path)


def evaluate_temporal(args):
    cfg = read_config(args.config)
    ds = LongitudinalPairDataset(cfg["val_csv"], cfg.get("data_root", "."), cfg.get("image_size", 224), False)
    dl = DataLoader(ds, batch_size=int(cfg.get("batch_size", 8)), shuffle=False,
                    num_workers=int(cfg.get("num_workers", 0)))
    model = TemporalProgressionModule.load_from_checkpoint(
        args.checkpoint, pretrained=False, map_location="cpu"
    )
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    ys, probs_all = [], []
    with torch.inference_mode():
        for baseline, followup, y in dl:
            logits = model(baseline.to(device), followup.to(device))["progression_logits"]
            probs_all.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
            ys.extend(y.tolist())
    probs, y = np.asarray(probs_all), np.asarray(ys)
    pred = (probs >= 0.5).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    result = {
        "n_pairs": int(len(y)), "n_patients": int(ds.frame.patient_id.nunique()),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "auroc": float(roc_auc_score(y, probs)) if len(np.unique(y)) == 2 else None,
        "auprc": float(average_precision_score(y, probs)) if len(np.unique(y)) == 2 else None,
        "sensitivity": float(tp / (tp + fn)) if tp + fn else None,
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "brier_score": float(brier_score_loss(y, probs)), "confusion_matrix": cm.tolist(),
        "threshold": 0.5,
        "note": "Exploratory metrics only; select threshold/calibration on validation data and report final results on an untouched patient-level test set.",
    }
    out = Path("outputs/temporal_evaluation")
    out.mkdir(parents=True, exist_ok=True)
    (out / "temporal_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print("Saved:", out / "temporal_metrics.json")


def export_onnx(args):
    model = DRGradingModule.load_from_checkpoint(
        args.checkpoint, pretrained=False, class_weights=None, map_location="cpu"
    )
    model.eval()
    model.model.cpu()
    sample = torch.randn(1, 3, 224, 224)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model.model, sample, args.output,
        input_names=["fundus_image"], output_names=["grade_logits"],
        dynamic_axes={"fundus_image": {0: "batch"}, "grade_logits": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    print("Exported ONNX model:", args.output)


def main():
    parser = argparse.ArgumentParser(prog="retinaguard", description="RetinaGuard research implementation")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check-env")
    check.set_defaults(func=check_env)
    train = sub.add_parser("train-grading")
    train.add_argument("--config", default="configs/default.yaml")
    train.add_argument("--resume-from", default=None, help="Resume training state from a Lightning checkpoint")
    train.set_defaults(func=train_grading)
    evaluate = sub.add_parser("evaluate-grading")
    evaluate.add_argument("--config", default="configs/default.yaml")
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--mc-samples", type=int, default=0)
    evaluate.set_defaults(func=evaluate_grading)
    segment = sub.add_parser("train-segmentation")
    segment.add_argument("--config", default="configs/segmentation.yaml")
    segment.set_defaults(func=train_segmentation)
    temporal = sub.add_parser("train-temporal")
    temporal.add_argument("--config", default="configs/temporal.yaml")
    temporal.set_defaults(func=train_temporal)
    temporal_eval = sub.add_parser("evaluate-temporal")
    temporal_eval.add_argument("--config", default="configs/temporal.yaml")
    temporal_eval.add_argument("--checkpoint", required=True)
    temporal_eval.set_defaults(func=evaluate_temporal)
    serve = sub.add_parser("serve")
    serve.add_argument("--checkpoint", required=True)
    serve.add_argument("--segmentation-checkpoint", default=None)
    serve.add_argument("--image-size", type=int, default=224)
    serve.set_defaults(func=lambda a: __import__("retinaguard.app", fromlist=["launch"]).launch(
        a.checkpoint, a.segmentation_checkpoint, a.image_size
    ))
    export = sub.add_parser("export-onnx")
    export.add_argument("--checkpoint", required=True)
    export.add_argument("--output", default="outputs/retinaguard_grading.onnx")
    export.set_defaults(func=export_onnx)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
