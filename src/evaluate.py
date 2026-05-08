import time
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_auc_score
)

def false_positive_rate(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return fp / (fp + tn) if (fp + tn) > 0 else 0.0

def evaluate_model(model, X, y, threshold=0.5):
    start = time.perf_counter()

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[:, 1]
    else:
        scores = model.decision_function(X)
        probs = 1 / (1 + np.exp(-scores))

    preds = (probs >= threshold).astype(int)
    elapsed = time.perf_counter() - start

    metrics = {
        "accuracy": accuracy_score(y, preds),
        "precision": precision_score(y, preds, zero_division=0),
        "recall": recall_score(y, preds, zero_division=0),
        "f1": f1_score(y, preds, zero_division=0),
        "roc_auc": roc_auc_score(y, probs),
        "false_positive_rate": false_positive_rate(y, preds),
        "inference_time_sec": elapsed,
        "confusion_matrix": confusion_matrix(y, preds).tolist()
    }
    return metrics

def compare_models(fitted, y_val):
    rows = []
    for name, (model, X_val, _) in fitted.items():
        metrics = evaluate_model(model, X_val, y_val)
        metrics["model"] = name
        rows.append(metrics)
    return pd.DataFrame(rows)