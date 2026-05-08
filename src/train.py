import joblib
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from .data_loader import load_raw_data, save_processed_data
from .preprocess import clean_data, split_data, scale_data
from .config import MODEL_DIR, RANDOM_STATE


def train_models():
    # Load all raw CSV files
    df = load_raw_data()

    # Clean and process
    df = clean_data(df)

    # Save cleaned merged dataset
    save_processed_data(df)

    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    # Scale only for logistic regression
    X_train_scaled, X_val_scaled, X_test_scaled, scaler = scale_data(X_train, X_val, X_test)

    models = {
        "logreg": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        ),
        "rf": RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            class_weight="balanced"
        ),
        "xgb": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=RANDOM_STATE
        ),
    }

    fitted = {}

    # Logistic Regression uses scaled data
    models["logreg"].fit(X_train_scaled, y_train)
    fitted["logreg"] = (models["logreg"], X_val_scaled, X_test_scaled)

    # Random Forest uses raw numeric data
    models["rf"].fit(X_train, y_train)
    fitted["rf"] = (models["rf"], X_val, X_test)

    # XGBoost uses raw numeric data
    models["xgb"].fit(X_train, y_train)
    fitted["xgb"] = (models["xgb"], X_val, X_test)

    # Save models
    joblib.dump(scaler, MODEL_DIR / "scaler.pkl")
    for name, (model, _, _) in fitted.items():
        joblib.dump(model, MODEL_DIR / f"{name}.pkl")

    return fitted, y_val, y_test