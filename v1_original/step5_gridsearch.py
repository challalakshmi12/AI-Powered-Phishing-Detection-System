# step5_gridsearch.py
# Purpose: GridSearchCV with 10-fold cross-validation for GBM, XGBoost, LightGBM.
# ASSUMPTION: the paper does not give the parameter grids, so these are my choices.
# Each grid includes the paper's reported baseline value.

import time
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from common import load_and_split

X_train, X_test, y_train, y_test = load_and_split()

# (model with the paper's fixed settings, grid to search)
setups = {
    "GBM": (
        GradientBoostingClassifier(max_features="sqrt", random_state=42),
        {"n_estimators": [100, 200, 300], "learning_rate": [0.1, 0.2], "max_depth": [3, 5]},
    ),
    "XGB": (
        XGBClassifier(),
        {"n_estimators": [100, 200, 300], "learning_rate": [0.1, 0.2], "max_depth": [3, 6]},
    ),
    "LGBM": (
        LGBMClassifier(boosting_type="gbdt", n_jobs=5, random_state=5, verbose=-1),
        {"n_estimators": [100, 200, 300], "learning_rate": [0.1, 0.2], "num_leaves": [31, 63]},
    ),
}

paper_accuracy = {"GBM": 94.21, "XGB": 97.78, "LGBM": 97.29}

rows = []
for name, (model, grid) in setups.items():
    print("=" * 60)
    print("Model:", name)

    search = GridSearchCV(model, grid, cv=10, scoring="accuracy", n_jobs=1)

    start = time.time()
    search.fit(X_train, y_train)   # tuning uses ONLY the training data
    tune_time = time.time() - start

    best = search.best_estimator_
    y_pred = best.predict(X_test)  # test set used once, after tuning
    acc = accuracy_score(y_test, y_pred) * 100

    print("Best parameters :", search.best_params_)
    print("Best 10-fold CV accuracy (train data): %.2f %%" % (search.best_score_ * 100))
    print("Test accuracy: %.2f %%   (paper: %.2f %%)" % (acc, paper_accuracy[name]))
    print("Tuning time: %.1f s" % tune_time)

    print("\nConfusion matrix (rows = actual, columns = predicted)")
    print("order: 0 = phishing, 1 = legitimate")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification report (0 = phishing, 1 = legitimate)")
    print(classification_report(y_test, y_pred, digits=4))

    rows.append({
        "Model": name,
        "Best_params": str(search.best_params_),
        "CV_accuracy_%": round(search.best_score_ * 100, 2),
        "Test_accuracy_%": round(acc, 2),
        "Paper_accuracy_%": paper_accuracy[name],
    })

summary = pd.DataFrame(rows)
print("=" * 60)
print(summary.to_string(index=False))
summary.to_csv("results/step5_gridsearch_summary.csv", index=False)
print("\nSaved: results/step5_gridsearch_summary.csv")