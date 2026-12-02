import numpy as np
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, cohen_kappa_score,
)

GRADE_NAMES = ["No DR", "Mild", "Moderate", "Severe NPDR", "Proliferative DR"]


def calibration_metrics(probabilities, y_true, n_bins=15):
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(y_true, dtype=int)
    if p.ndim != 2 or p.shape[1] != 5 or len(p) != len(y):
        raise ValueError("probabilities must have shape [N,5] and match y_true")
    if len(y) == 0 or np.any((y < 0) | (y > 4)):
        raise ValueError("y_true must contain at least one label in 0..4")
    onehot = np.eye(5)[y]
    brier = float(np.mean(np.sum((p - onehot) ** 2, axis=1)))
    conf, correct = p.max(axis=1), (p.argmax(axis=1) == y).astype(float)
    ece, bins = 0.0, []
    edges = np.linspace(0, 1, n_bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            acc, avg_conf = float(correct[mask].mean()), float(conf[mask].mean())
            count = int(mask.sum())
            ece += count / len(y) * abs(acc - avg_conf)
            bins.append({"lower": float(lo), "upper": float(hi), "count": count,
                         "accuracy": acc, "confidence": avg_conf})
    return {"brier_score": brier, "expected_calibration_error": float(ece), "calibration_bins": bins}


def grading_metrics(y_true, y_pred, probabilities=None):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4])
    total = cm.sum()
    sensitivity, specificity = [], []
    for i in range(5):
        tp = cm[i, i]
        fn, fp = cm[i, :].sum() - tp, cm[:, i].sum() - tp
        tn = total - tp - fn - fp
        sensitivity.append(float(tp / (tp + fn)) if tp + fn else None)
        specificity.append(float(tn / (tn + fp)) if tn + fp else None)
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=[0, 1, 2, 3, 4], average="macro", zero_division=0)),
        "quadratic_weighted_kappa": float(cohen_kappa_score(y_true, y_pred, labels=[0, 1, 2, 3, 4], weights="quadratic")),
        "sensitivity_by_class": sensitivity, "specificity_by_class": specificity,
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=[0, 1, 2, 3, 4], target_names=GRADE_NAMES,
            zero_division=0, output_dict=True,
        ),
    }
    if probabilities is not None:
        result.update(calibration_metrics(probabilities, y_true))
    return result
