import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils import resample

from . import config


def make_splits(df_binary):
    """Stratified 70/10/20 train/val/test split on the binary pool."""
    X_all = df_binary["clean_text"].fillna("").values
    y_all = df_binary["label"].values
    idx = np.arange(len(df_binary))

    idx_tv, idx_test, y_tv, y_test = train_test_split(
        idx, y_all, test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE, stratify=y_all,
    )
    idx_train, idx_val, y_train, y_val = train_test_split(
        idx_tv, y_tv, test_size=config.VAL_SIZE,
        random_state=config.RANDOM_STATE, stratify=y_tv,
    )

    X_train, X_val, X_test = X_all[idx_train], X_all[idx_val], X_all[idx_test]

    df_train = df_binary.iloc[idx_train].reset_index(drop=True)
    df_val = df_binary.iloc[idx_val].reset_index(drop=True)
    df_test = df_binary.iloc[idx_test].reset_index(drop=True)

    return {
        "X_train": X_train, "y_train": y_train, "df_train": df_train,
        "X_val": X_val, "y_val": y_val, "df_val": df_val,
        "X_test": X_test, "y_test": y_test, "df_test": df_test,
    }


def undersample_train(X_train, y_train, ratio=None):
    ratio = ratio if ratio is not None else config.UNDERSAMPLE_RATIO

    neg_idx = np.where(y_train == 0)[0]
    pos_idx = np.where(y_train == 1)[0]

    n_pos_keep = len(neg_idx) * ratio
    pos_sampled = resample(
        pos_idx, n_samples=n_pos_keep,
        random_state=config.RANDOM_STATE, replace=False,
    )

    bal_idx = np.concatenate([neg_idx, pos_sampled])
    rng = np.random.RandomState(config.RANDOM_STATE)
    rng.shuffle(bal_idx)

    return X_train[bal_idx], y_train[bal_idx]
