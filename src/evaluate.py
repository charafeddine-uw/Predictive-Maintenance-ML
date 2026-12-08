"""Recreate the notebook split and evaluate the frozen artifact."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split

from src.predict import DATA, ROOT, TARGET, COLS, load_model


def split_data():
    data = pd.read_csv(DATA)
    train, rest = train_test_split(data, test_size=.30, random_state=42,
                                   stratify=data[TARGET])
    val, test = train_test_split(rest, test_size=.50, random_state=42,
                                 stratify=rest[TARGET])
    return train, val, test


def best_threshold(y, scores):
    thresholds = np.linspace(.01, .99, 99)
    return float(max(thresholds, key=lambda t: f1_score(y, scores >= t)))


def metrics(y, scores, threshold):
    classes = scores >= threshold
    return {
        "Accuracy": accuracy_score(y, classes),
        "Precision": precision_score(y, classes, zero_division=0),
        "Recall": recall_score(y, classes, zero_division=0),
        "F1": f1_score(y, classes, zero_division=0),
        "ROC-AUC": roc_auc_score(y, scores),
        "AP": average_precision_score(y, scores),
    }


def main():
    bundle = load_model()
    _, val, test = split_data()
    model, threshold = bundle["model"], bundle["threshold"]
    val_scores = model.predict_proba(val[COLS])[:, 1]
    test_scores = model.predict_proba(test[COLS])[:, 1]
    y = test[TARGET]
    fpr, tpr, _ = roc_curve(y, test_scores)
    precision, recall, _ = precision_recall_curve(y, test_scores)
    report = {
        "threshold": threshold,
        "threshold_reproduced_on_validation": best_threshold(val[TARGET], val_scores),
        "validation": metrics(val[TARGET], val_scores, threshold),
        "test": metrics(y, test_scores, threshold),
        "confusion": confusion_matrix(y, test_scores >= threshold).tolist(),
        "roc": [fpr.tolist(), tpr.tolist()],
        "pr": [recall.tolist(), precision.tolist()],
    }
    (ROOT / "reports/evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    print({k: v for k, v in report.items() if k not in ("roc", "pr")})


if __name__ == "__main__":
    main()
