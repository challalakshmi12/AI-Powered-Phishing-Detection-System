# step1_dedup_eval.py
# Purpose: measure how much the paper's accuracy depends on duplicate rows.
# A = paper's way (keep duplicates), B = remove duplicates first.
# Models use the paper's reported baseline settings.

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, f1_score

from common_v2 import load_data, split


def make_models(seed):
    return {
        "GBM": GradientBoostingClassifier(n_estimators=100, max_features="sqrt", random_state=seed),
        "XGB": XGBClassifier(n_estimators=100),
        "LGBM": LGBMClassifier(boosting_type="gbdt", n_jobs=5, random_state=5, verbose=-1),
    }


def leaked_fraction(X_train, X_test):
    """Fraction of test rows that have an exact copy inside the training set."""
    train_rows = set(map(tuple, X_train.values))
    leaked = sum(1 for row in X_test.values if tuple(row) in train_rows)
    return leaked / len(X_test) * 100


# First, check whether identical feature rows ever have DIFFERENT labels
X_all, y_all = load_data(remove_duplicates=False)
full = X_all.copy()
full["Result"] = y_all
unique_rows = full.drop_duplicates()
conflicts = unique_rows.duplicated(subset=X_all.columns.tolist()).sum()
print("Rows in total              :", len(full))
print("Rows after removing copies :", len(unique_rows))
print("Same features but different label (conflicts):", conflicts)
print("-" * 60)

settings = {
    "A: keep duplicates (paper's way)": False,
    "B: remove duplicates (leak-safe)": True,
}

rows = []
for setting_name, remove in settings.items():
    X, y = load_data(remove_duplicates=remove)
    for seed in range(10):
        X_train, X_test, y_train, y_test = split(X, y, seed)
        leak = leaked_fraction(X_train, X_test)
        for model_name, model in make_models(seed).items():
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            rows.append({
                "Setting": setting_name,
                "Seed": seed,
                "Model": model_name,
                "Accuracy": accuracy_score(y_test, pred) * 100,
                "F1": f1_score(y_test, pred, average="weighted") * 100,
                "Test_rows_with_copy_in_train_%": leak,
            })
        print("done:", setting_name, "| seed", seed)

res = pd.DataFrame(rows)
res.round(3).to_csv("results/v2_step1_dedup_all_runs.csv", index=False)

summary = res.groupby(["Setting", "Model"])[["Accuracy", "F1", "Test_rows_with_copy_in_train_%"]].mean().round(2)
print("\nMean over 10 splits")
print(summary)

print("\nPaper: GBM 94.21 | XGB 97.78 | LGBM 97.29")
print("Saved: results/v2_step1_dedup_all_runs.csv")