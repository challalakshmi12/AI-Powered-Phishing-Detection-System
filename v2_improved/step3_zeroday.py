# step3_zeroday.py
# Purpose: simulated zero-day test.
# Phishing rows are grouped into clusters. One whole cluster is held out as test
# (the model never sees that type of phishing). A random-holdout control of the
# same size shows how much of the drop is due to "unseen pattern".
# Data: duplicate-free. Models: same as step2 (paper models + RF + stacking).

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from common_v2 import load_data

K = 5          # ASSUMPTION: number of clusters
SEED = 42

X, y = load_data(remove_duplicates=True)
X = X.reset_index(drop=True)
y = y.reset_index(drop=True)

phish_idx = np.where(y.values == 0)[0]
legit_idx = np.where(y.values == 1)[0]

# 1. Cluster ONLY the phishing rows
km = KMeans(n_clusters=K, n_init=10, random_state=SEED).fit(X.iloc[phish_idx])
cluster_of = pd.Series(km.labels_, index=phish_idx)
print("Phishing rows per cluster:")
print(cluster_of.value_counts().sort_index().to_string())

# 2. Legitimate test rows: the same random 20% for every experiment
rng = np.random.RandomState(SEED)
legit_test = rng.choice(legit_idx, size=int(0.2 * len(legit_idx)), replace=False)


def base_models():
    return [
        ("gbm", GradientBoostingClassifier(n_estimators=100, max_features="sqrt", random_state=SEED)),
        ("xgb", XGBClassifier(n_estimators=100)),
        ("lgbm", LGBMClassifier(boosting_type="gbdt", n_jobs=5, random_state=5, verbose=-1)),
        ("rf", RandomForestClassifier(n_estimators=100, random_state=SEED)),
    ]


def all_models():
    models = dict(base_models())
    models["Stacking"] = StackingClassifier(
        estimators=base_models(),
        final_estimator=LogisticRegression(max_iter=1000),
        cv=5, stack_method="predict_proba", n_jobs=1,
    )
    return models


def evaluate(test_phish_idx, setting, cluster_id, rows):
    test_idx = np.concatenate([test_phish_idx, legit_test])
    train_idx = np.setdiff1d(np.arange(len(X)), test_idx)
    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx].values

    for name, model in all_models().items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rows.append({
            "Cluster": cluster_id,
            "Setting": setting,
            "Model": name,
            "Phishing_recall": np.mean(pred[y_test == 0] == 0) * 100,   # phishing caught
            "False_alarm_rate": np.mean(pred[y_test == 1] == 0) * 100,  # legit flagged as phishing
        })


rows = []
for c in range(K):
    cluster_rows = cluster_of[cluster_of == c].index.values
    # (a) unseen cluster: the whole cluster is held out
    evaluate(cluster_rows, "Unseen cluster", c, rows)
    # (b) random control: same number of random phishing rows held out
    random_rows = rng.choice(phish_idx, size=len(cluster_rows), replace=False)
    evaluate(random_rows, "Random control", c, rows)
    print("done: cluster", c, "(%d phishing rows held out)" % len(cluster_rows))

res = pd.DataFrame(rows)
res.round(2).to_csv("results/v2_step3_zeroday_all_runs.csv", index=False)

print("\nPhishing recall (%) on the held-out phishing rows, per cluster")
print(res[res.Setting == "Unseen cluster"].pivot(index="Cluster", columns="Model", values="Phishing_recall").round(1))

print("\nMean over the 5 clusters")
print(res.groupby(["Setting", "Model"])[["Phishing_recall", "False_alarm_rate"]].mean().round(2))

print("\nSaved: results/v2_step3_zeroday_all_runs.csv")