# step3_train_baseline.py
# Purpose: train GBM, XGBoost and LightGBM with the paper's reported settings
# (no GridSearch yet) and evaluate them on the test set.

import time
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from common import load_and_split

X_train, X_test, y_train, y_test = load_and_split()

# The three models with the settings the paper reports
models = {
    "GBM": GradientBoostingClassifier(
        n_estimators=100, max_features="sqrt", random_state=42  # seed = assumption
    ),
    "XGB": XGBClassifier(n_estimators=100),  # all other settings = defaults
    "LGBM": LGBMClassifier(
        boosting_type="gbdt", n_jobs=5, random_state=5, verbose=-1  # verbose=-1 replaces silent=True
    ),
}

# What the paper reports (accuracy, in percent)
paper_accuracy = {"GBM": 94.21, "XGB": 97.78, "LGBM": 97.29}

rows = []
for name, model in models.items():
    print("=" * 60)
    print("Model:", name)

    start = time.time()
    model.fit(X_train, y_train)          # training
    train_time = time.time() - start

    start = time.time()
    y_pred = model.predict(X_test)       # prediction on the test set
    predict_time = time.time() - start

    acc = accuracy_score(y_test, y_pred) * 100
    print("Accuracy: %.2f %%   (paper: %.2f %%)" % (acc, paper_accuracy[name]))
    print("Train time: %.3f s | Predict time: %.4f s" % (train_time, predict_time))

    print("\nConfusion matrix (rows = actual, columns = predicted)")
    print("order: 0 = phishing, 1 = legitimate")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification report (0 = phishing, 1 = legitimate)")
    print(classification_report(y_test, y_pred, digits=4))

    rows.append({
        "Model": name,
        "My_accuracy_%": round(acc, 2),
        "Paper_accuracy_%": paper_accuracy[name],
        "Train_time_s": round(train_time, 3),
        "Predict_time_s": round(predict_time, 4),
    })

summary = pd.DataFrame(rows)
print("=" * 60)
print(summary)
summary.to_csv("results/step3_baseline_summary.csv", index=False)
print("\nSaved: results/step3_baseline_summary.csv")