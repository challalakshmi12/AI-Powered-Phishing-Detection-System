# step7_shap.py
# Purpose: reproduce the paper's SHAP analysis (Algorithm 1, step 5):
#   explainer = shap.Explainer(model, X_test)
#   shap_values = explainer(X_test)
# Bar plot, beeswarm plot and waterfall plot for GBM, XGBoost and LightGBM.
# Models use the paper's reported settings (baseline).

import numpy as np
import matplotlib.pyplot as plt
import shap
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from common import load_and_split

X_train, X_test, y_train, y_test = load_and_split()

models = {
    "GBM": GradientBoostingClassifier(n_estimators=100, max_features="sqrt", random_state=42),
    "XGB": XGBClassifier(n_estimators=100),
    "LGBM": LGBMClassifier(boosting_type="gbdt", n_jobs=5, random_state=5, verbose=-1),
}

INSTANCE = 0  # ASSUMPTION: the paper does not say which sample its waterfall plot uses

for name, model in models.items():
    print("=" * 60)
    print("SHAP for", name)
    model.fit(X_train, y_train)

    explainer = shap.Explainer(model, X_test)   # as in the paper
    sv = explainer(X_test)                       # SHAP values for the test set

    # Some versions return one set of values per class; keep the class-1 values
    if len(sv.values.shape) == 3:
        sv = sv[:, :, 1]

    print("SHAP values shape:", sv.values.shape)
    print("SHAP value range: %.3f to %.3f" % (sv.values.min(), sv.values.max()))

    # Top 5 features by mean |SHAP|
    mean_abs = np.abs(sv.values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:5]
    print("Top 5 features (mean |SHAP|):")
    for i in order:
        print("  %-25s %.3f" % (X_test.columns[i], mean_abs[i]))

    # 1. Bar plot
    shap.plots.bar(sv, show=False)
    plt.title("SHAP bar plot - " + name)
    plt.savefig("figures/shap_bar_" + name + ".png", dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Beeswarm plot
    shap.plots.beeswarm(sv, show=False)
    plt.title("SHAP beeswarm plot - " + name)
    plt.savefig("figures/shap_beeswarm_" + name + ".png", dpi=150, bbox_inches="tight")
    plt.close()

    # 3. Waterfall plot for one sample
    shap.plots.waterfall(sv[INSTANCE], show=False)
    plt.savefig("figures/shap_waterfall_" + name + ".png", dpi=150, bbox_inches="tight")
    plt.close()

    print("Saved 3 plots for", name)