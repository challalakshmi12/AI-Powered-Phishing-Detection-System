# step5_save_model.py
# Purpose: train the hybrid stacking model once and save it for the dashboard.
# Data: duplicate-free. Same split as the other Version 2 steps (seed 42).

import os
import joblib
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, recall_score

from common_v2 import load_data, split

SEED = 42

X, y = load_data(remove_duplicates=True)
X_train, X_test, y_train, y_test = split(X, y, SEED)

stack = StackingClassifier(
    estimators=[
        ("gbm", GradientBoostingClassifier(n_estimators=100, max_features="sqrt", random_state=SEED)),
        ("xgb", XGBClassifier(n_estimators=100)),
        ("lgbm", LGBMClassifier(boosting_type="gbdt", n_jobs=5, random_state=5, verbose=-1)),
        ("rf", RandomForestClassifier(n_estimators=100, random_state=SEED)),
    ],
    final_estimator=LogisticRegression(max_iter=1000),
    cv=5,
    stack_method="predict_proba",
    n_jobs=1,
)
stack.fit(X_train, y_train)

pred = stack.predict(X_test)
print("Stacking test accuracy : %.2f %%" % (accuracy_score(y_test, pred) * 100))
print("Phishing recall        : %.2f %%" % (recall_score(y_test, pred, pos_label=0) * 100))

os.makedirs("models", exist_ok=True)
joblib.dump(
    {
        "model": stack,
        "features": list(X.columns),
        "X_train": X_train,
        "X_test": X_test,
        "y_test": y_test,
    },
    "models/stacking_model.joblib",
)
print("Saved: models/stacking_model.joblib")