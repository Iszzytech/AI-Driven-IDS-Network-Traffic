from pathlib import Path

from src.train import train_models
from src.evaluate import compare_models, evaluate_model
from src.thresholds import tune_threshold
from src.plots import plot_feature_importance, plot_confusion_matrix
from src.config import NUMERIC_FEATURES


def main():
    # Create result folders
    reports_dir = Path("reports")
    figures_dir = reports_dir / "figures"
    tables_dir = reports_dir / "tables"

    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    fitted, y_val, y_test = train_models()

    print("\n=== VALIDATION MODEL COMPARISON ===")
    results = compare_models(fitted, y_val)

    results_sorted = results[
        [
            "model", 
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "false_positive_rate",
            "inference_time_sec",
        ]
    ].sort_values(by="f1", ascending=False)

    print(results_sorted)

    # Save model comparison table
    results_sorted.to_csv(tables_dir / "model_comparison.csv", index=False)

    # Extra analysis using Random Forest
    rf_model, X_val_rf, X_test_rf = fitted["rf"]

    print("\n=== THRESHOLD TUNING FOR RANDOM FOREST ===")
    threshold_df = tune_threshold(rf_model, X_val_rf, y_val)
    print(threshold_df)

    # Save threshold tuning table
    threshold_df.to_csv(tables_dir / "threshold_tuning_rf.csv", index=False)

    print("\n=== TEST SET EVALUATION FOR RANDOM FOREST ===")
    test_metrics = evaluate_model(rf_model, X_test_rf, y_test)
    print(test_metrics)

    # Save test metrics to txt file
    with open(tables_dir / "rf_test_metrics.txt", "w") as f:
        for key, value in test_metrics.items():
            f.write(f"{key}: {value}\n")

    # Save confusion matrix figure
    plot_confusion_matrix(
        test_metrics["confusion_matrix"],
        save_path=figures_dir / "rf_confusion_matrix.png",
    )

    print("\n=== TOP FEATURE IMPORTANCE ===")
    fi = plot_feature_importance(
        rf_model,
        NUMERIC_FEATURES,
        top_n=10,
        save_path=figures_dir / "rf_feature_importance.png",
    )
    print(fi)

    # Save feature importance table
    fi.to_csv(tables_dir / "rf_feature_importance.csv", index=False)


if __name__ == "__main__":
    main()