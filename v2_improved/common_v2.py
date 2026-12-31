# common_v2.py
# Shared code for Version 2 (our improvements).
# Version 1 files in v1_original are NOT changed.

import pandas as pd
from sklearn.model_selection import train_test_split


def load_data(remove_duplicates=False):
    """Load the dataset with the paper's preprocessing.
    If remove_duplicates is True, exact duplicate rows are removed first."""
    df = pd.read_csv("data/phishing_uci.csv")

    if "index" in df.columns:
        df = df.drop(columns="index")

    df["Result"] = df["Result"].replace(-1, 0)   # phishing = 0, legitimate = 1

    if remove_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)

    X = df.drop("Result", axis=1)
    y = df["Result"]
    return X, y


def split(X, y, seed):
    """80% train, 20% test, same method as Version 1 (no stratify)."""
    return train_test_split(X, y, test_size=0.2, random_state=seed)