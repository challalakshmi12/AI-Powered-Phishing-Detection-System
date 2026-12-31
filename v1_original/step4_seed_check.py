# step4_seed_check.py
# Purpose: measure how much the accuracy changes when only the random split changes.
# Model settings are exactly the paper's (same as step3). We report ALL runs.

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score

# Load and preprocess exactly like common.py
df = pd.read_csv("data/phishing_uci.csv")
df["Result"] = df["Result"].replace(-1, 0)
X = df.drop("Result", axis=1)
y = df["Result"]


def make_models(seed):
    return {
        "GBM": GradientBoostingClassifier(n_estimators=100, max_features="sqrt", random_state=seed),
        "XGB": XGBClassifier(n_estimators=100),
        "LGBM": LGBMClassifier(boosting_type="gbdt", n_jobs=5, random_state=5, verbose=-1),
    }


rows = []
for use_stratify in [False, True]:
    for seed in range(10):
        stratify_arg = y if use_stratify else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=seed, stratify=stratify_arg
        )
        for name, model in make_models(seed).items():
            model.fit(X_train, y_train)
            acc = accuracy_score(y_test, model.predict(X_test)) * 100
            rows.append({"Stratified": use_stratify, "Seed": seed, "Model": name, "Accuracy": acc})
        print("done: stratified =", use_stratify, "| seed =", seed)

res = pd.DataFrame(rows)
res.round(2).to_csv("results/step4_seed_check_all_runs.csv", index=False)

summary = res.groupby(["Stratified", "Model"])["Accuracy"].agg(["mean", "std", "min", "max"]).round(2)
print("\nAccuracy (%) over 10 different splits")
print(summary)
print("\nPaper: GBM 94.21 | XGB 97.78 | LGBM 97.29")