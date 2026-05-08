import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .config import TARGET_COL, NUMERIC_FEATURES, RANDOM_STATE


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip()
    return df


def normalize_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # CIC-IDS2017 usually has "Label"
    if "Label" not in df.columns:
        raise KeyError("Expected 'Label' column not found in dataset.")

    df["Label"] = df["Label"].astype(str).str.strip()

    # Binary mapping: BENIGN -> 0, everything else -> 1
    df[TARGET_COL] = df["Label"].apply(lambda x: 0 if x.upper() == "BENIGN" else 1)

    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Clean column names first
    df = clean_column_names(df)

    # Normalize labels
    df = normalize_labels(df)

    # Remove duplicates
    df = df.drop_duplicates()

    # Replace inf values
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Make sure selected feature columns exist
    missing_features = [col for col in NUMERIC_FEATURES if col not in df.columns]
    if missing_features:
        raise KeyError(f"Missing expected feature columns: {missing_features}")

    # Keep only needed columns + target
    keep_cols = NUMERIC_FEATURES + [TARGET_COL]
    df = df[keep_cols].copy()

    # Convert all selected features to numeric
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows with missing values in important columns
    df.dropna(subset=NUMERIC_FEATURES + [TARGET_COL], inplace=True)

    # Ensure target is int
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    return df


def split_data(df: pd.DataFrame):
    X = df[NUMERIC_FEATURES]
    y = df[TARGET_COL]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=RANDOM_STATE,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def scale_data(X_train, X_val, X_test):
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_val_scaled, X_test_scaled, scaler