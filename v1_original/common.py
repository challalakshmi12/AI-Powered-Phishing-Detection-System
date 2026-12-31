# common.py
# Shared code for the paper reproduction (Version 1).
# Every later step imports load_and_split() from here.

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42  # ASSUMPTION: the paper does not give a split seed


def load_and_split():
    # 1. Load the dataset
    df = pd.read_csv("data/phishing_uci.csv")

    # 2. Paper: drop the index column (if present)
    if "index" in df.columns:
        df = df.drop(columns="index")

    # 3. Paper: replace the target value -1 with 0 (phishing = 0, legitimate = 1)
    df["Result"] = df["Result"].replace(-1, 0)

    # 4. Algorithm 1: X = all columns except Result, y = Result
    X = df.drop("Result", axis=1)
    y = df["Result"]

    # 5. 80% train, 20% test (no stratify, as the paper does not mention it)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )
    return X_train, X_test, y_train, y_test