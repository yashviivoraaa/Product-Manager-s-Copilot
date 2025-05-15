from pathlib import Path
import pandas as pd

def load_dataset(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["tenure_days"] = (
        pd.to_datetime(df["date_reviewed"]) - pd.to_datetime(df["date_started_using"])
    ).dt.days
    return df

# ml/data.py  (add to load_dataset or a new helper)
def add_tenure_bucket(df):
    df["tenure_bucket"] = df["tenure_days"].apply(
        lambda d: 0 if d < 90 else 1 if d < 365 else 2
    )
    return df
