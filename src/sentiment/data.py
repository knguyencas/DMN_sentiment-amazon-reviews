import pandas as pd

from . import config


def find_data_path():
    for path in config.RAW_CSV_CANDIDATES:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Reviews.csv was not found."
    )


def load_raw(path=None):
    path = path or find_data_path()
    return pd.read_csv(path)


def deduplicate(df_raw):
    return (
        df_raw
        .dropna(subset=["Text", "Score"])
        .drop_duplicates(subset=["UserId", "Text"])
        .reset_index(drop=True)
    )


def build_label_pools(df):
    df_stage2 = df[df["Score"] == 3].copy()
    df_stage2["label"] = 2

    df_binary = df[df["Score"] != 3].copy()
    df_binary["label"] = df_binary["Score"].apply(lambda s: 1 if s >= 4 else 0)

    return df_binary, df_stage2
