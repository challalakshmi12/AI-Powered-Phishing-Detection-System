# step2_stacking.py
# Purpose: hybrid stacking model vs the single models, on duplicate-free data.
# GBM / XGB / LGBM use the paper's baseline settings.
# Random Forest and the stacking meta-model are OUR additions (not in the paper).

import time
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score

from common_v2 import load_data, split

X, y = load_data(remove_duplicates=True)   # fair, duplicate-free data
print("Rows used:", len(X))


def base_models(seed):
    return [
        ("gbm", GradientBoostingClassifier(n_estimators=100, max_features="sqrt", random_state=seed)),
        ("xgb", XGBClassifier(n_estimators=100)),
        ("lgbm", LGBMClassifier(boosting_type="gbdt", n_jobs=5, random_state=5, verbose=-1)),
        ("rf", RandomForestClassifier(n_estimators=100, random_state=seed)),   # our addition
    ]


def all_models(seed):
    models = dict(base_models(seed))
    models["Stacking"] = StackingClassifier(
        estimators=base_models(seed),
        final_estimator=LogisticRegression(max_iter=1000),   # meta-model (our addition)
        cv=5,
        stack_method="predict_proba",
        n_jobs=1,
    )
    return models


rows = []
for seed in range(10):
    X_train, X_test, y_train, y_test = split(X, y, seed)
    start = time.time()
    for name, model in all_models(seed).items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rows.append({
            "Seed": seed,
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred) * 100,
            "F1": f1_score(y_test, pred, average="weighted") * 100,
            "Phishing_recall": recall_score(y_test, pred, pos_label=0) * 100,
        })
    print("done: seed", seed, "(%.0f s)" % (time.time() - start))

res = pd.DataFrame(rows)
res.round(3).to_csv("results/v2_step2_stacking_all_runs.csv", index=False)

summary = res.groupby("Model")[["Accuracy", "F1", "Phishing_recall"]].agg(["mean", "std"]).round(2)
print("\nMean and std over 10 splits (duplicate-free data)")
print(summary)

# How often does the stack beat each single model, split by split?
acc = res.pivot(index="Seed", columns="Model", values="Accuracy")
print("\nSplits (out of 10) where Stacking accuracy is higher than:")
for m in ["gbm", "xgb", "lgbm", "rf"]:
    print("  %-5s: %d / 10   (mean difference %+.2f points)" % (
        m, (acc["Stacking"] > acc[m]).sum(), (acc["Stacking"] - acc[m]).mean()))

print("\nSaved: results/v2_step2_stacking_all_runs.csv")
