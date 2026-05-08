import pandas as pd
from pathlib import Path
from .config import RAW_DATA_DIR, PROCESSED_DATA_PATH

def load_raw_data() -> pd.DataFrame:
    csv_files = list(Path(RAW_DATA_DIR).glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {RAW_DATA_DIR}")

    dataframes = []
    for file in csv_files:
        print(f"Loading: {file.name}")
        df = pd.read_csv(file, low_memory=False)
        dataframes.append(df)

    combined_df = pd.concat(dataframes, ignore_index=True)
    return combined_df

def save_processed_data(df: pd.DataFrame):
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"Saved processed dataset to: {PROCESSED_DATA_PATH}")

def load_processed_data() -> pd.DataFrame:
    if not PROCESSED_DATA_PATH.exists():
        raise FileNotFoundError(f"Processed file not found: {PROCESSED_DATA_PATH}")
    return pd.read_csv(PROCESSED_DATA_PATH, low_memory=False)