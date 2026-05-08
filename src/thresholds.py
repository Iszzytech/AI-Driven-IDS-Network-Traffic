import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score


def tune_threshold(model, X_val, y_val):
    probs = model.predict_proba(X_val)[:, 1]
    rows = []

    for threshold in np.arange(0.10, 0.95, 0.05):
        preds = (probs >= threshold).astype(int)
        rows.append(
            {
                "threshold": round(threshold, 2),
                "precision": precision_score(y_val, preds, zero_division=0),
                "recall": recall_score(y_val, preds, zero_division=0),
                "f1": f1_score(y_val, preds, zero_division=0),
            }
        )

    return pd.DataFrame(rows)