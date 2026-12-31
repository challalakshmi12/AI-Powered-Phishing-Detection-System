# step4_shap_vs_lime.py
# Purpose: compare SHAP (paper's method) with LIME (our addition) on the SAME model.
# Model: XGBoost with the paper's baseline settings. Data: duplicate-free.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from scipy.stats import spearmanr
from lime.lime_tabular import LimeTabularExplainer
from xgboost import XGBClassifier

from common_v2 import load_data, split

SEED = 42
N = 200   # number of test URLs to explain (LIME is slow, so we use a sample)

X, y = load_data(remove_duplicates=True)
X_train, X_test, y_train, y_test = split(X, y, SEED)
features = list(X.columns)

model = XGBClassifier(n_estimators=100)
model.fit(X_train.values, y_train.values)
print("Test accuracy: %.2f %%" % (model.score(X_test.values, y_test.values) * 100))

Xs = X_test.iloc[:N].values

# ---- SHAP (exact for trees) ----
shap_vals = shap.TreeExplainer(model).shap_values(Xs)    # shape (N, 30)

# ---- LIME ----
lime_explainer = LimeTabularExplainer(
    X_train.values,
    feature_names=features,
    class_names=["Phishing", "Legitimate"],
    categorical_features=list(range(len(features))),   # all features are codes -1/0/1
    discretize_continuous=False,
    random_state=SEED,
)
lime_w = np.zeros((N, len(features)))
for i in range(N):
    exp = lime_explainer.explain_instance(
        Xs[i], model.predict_proba, num_features=len(features), num_samples=1000
    )
    for f_index, weight in exp.as_map()[1]:     # weights toward class 1 (legitimate)
        lime_w[i, f_index] = weight
    if (i + 1) % 50 == 0:
        print("LIME done for", i + 1, "of", N, "URLs")

# ---- Global comparison: mean absolute importance ----
shap_imp = np.abs(shap_vals).mean(axis=0)
lime_imp = np.abs(lime_w).mean(axis=0)
rho, _ = spearmanr(shap_imp, lime_imp)

# ---- Per-URL comparison ----
overlaps, signs = [], []
for i in range(N):
    top_shap = set(np.argsort(-np.abs(shap_vals[i]))[:5])
    top_lime = set(np.argsort(-np.abs(lime_w[i]))[:5])
    overlaps.append(len(top_shap & top_lime))
    for f in top_shap:
        if shap_vals[i, f] != 0 and lime_w[i, f] != 0:
            signs.append(np.sign(shap_vals[i, f]) == np.sign(lime_w[i, f]))

print("\n===== Agreement between SHAP and LIME =====")
print("Spearman rank correlation (global importance): %.3f" % rho)
print("Average overlap of top-5 features per URL     : %.2f out of 5" % np.mean(overlaps))
print("Sign agreement on SHAP's top-5 features       : %.1f %%" % (np.mean(signs) * 100))

order = np.argsort(-shap_imp)[:10]
table = pd.DataFrame({
    "Feature": [features[i] for i in order],
    "SHAP_mean_abs": shap_imp[order].round(3),
    "LIME_mean_abs": lime_imp[order].round(3),
    "SHAP_rank": [int((shap_imp > shap_imp[i]).sum()) + 1 for i in order],
    "LIME_rank": [int((lime_imp > lime_imp[i]).sum()) + 1 for i in order],
})
print("\nTop 10 features by SHAP, with LIME's view")
print(table.to_string(index=False))
table.to_csv("results/v2_step4_shap_vs_lime.csv", index=False)

# ---- Figure: normalised importance side by side ----
labels = [features[i] for i in order][::-1]
s = (shap_imp[order] / shap_imp[order].max())[::-1]
l = (lime_imp[order] / lime_imp[order].max())[::-1]
pos = np.arange(len(labels))
plt.figure(figsize=(8, 5.5))
plt.barh(pos - 0.2, s, height=0.4, label="SHAP")
plt.barh(pos + 0.2, l, height=0.4, label="LIME")
plt.yticks(pos, labels)
plt.xlabel("Importance (scaled so the largest = 1)")
plt.title("SHAP vs LIME on the same XGBoost model (Spearman = %.2f)" % rho)
plt.legend()
plt.tight_layout()
plt.savefig("figures/v2_shap_vs_lime.png", dpi=150)
plt.close()
print("\nSaved: results/v2_step4_shap_vs_lime.csv, figures/v2_shap_vs_lime.png")