import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def plot_feature_importance(model, feature_names, top_n=10, save_path=None):
    importances = model.feature_importances_

    fi = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importances,
        }
    ).sort_values("importance", ascending=False).head(top_n)

    plt.figure(figsize=(8, 5))
    plt.barh(fi["feature"], fi["importance"])
    plt.gca().invert_yaxis()
    plt.xlabel("Importance")
    plt.title("Top Feature Importances")
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")

    plt.show()
    return fi


def plot_confusion_matrix(cm, save_path=None):
    cm = np.array(cm)

    plt.figure(figsize=(5, 4))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()

    plt.xticks([0, 1], ["Pred: Normal", "Pred: Attack"])
    plt.yticks([0, 1], ["True: Normal", "True: Attack"])

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")

    plt.show()