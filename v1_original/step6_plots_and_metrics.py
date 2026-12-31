# step6_plots_and_metrics.py
# Purpose: reproduce the paper's evaluation outputs for the three models:
#   - Tables 2-4 style metrics (weighted averages)
#   - Figure 6 style confusion matrices
#   - Figure 7 style ROC curves (train and test AUC)
#   - Figure 5 style accuracy bar chart
#   - Table 5 style execution time
# Models use the paper's reported settings (baseline).

import time
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_curve, roc_auc_score)

from common import load_and_split

X_train, X_test, y_train, y_test = load_and_split()

models = {
    "GBM": GradientBoostingClassifier(n_estimators=100, max_features="sqrt", random_state=42),
    "XGB": XGBClassifier(n_estimators=100),
    "LGBM": LGBMClassifier(boosting_type="gbdt", n_jobs=5, random_state=5, verbose=-1),
}

paper = {  # accuracy, and weighted-average precision / recall / F1 from the paper's tables
    "GBM":  {"acc": 94.21, "prec": 94.21, "rec": 94.21, "f1": 94.21},
    "XGB":  {"acc": 97.78, "prec": 97.79, "rec": 97.78, "f1": 97.78},
    "LGBM": {"acc": 97.29, "prec": 97.30, "rec": 97.29, "f1": 97.28},
}

rows = []
cms = {}
roc_data = {}

for name, model in models.items():
    model.fit(X_train, y_train)

    start = time.time()
    y_pred = model.predict(X_test)
    predict_time = time.time() - start

    # Probabilities for the ROC curve (probability of class 1 = legitimate)
    p_train = model.predict_proba(X_train)[:, 1]
    p_test = model.predict_proba(X_test)[:, 1]

    cms[name] = confusion_matrix(y_test, y_pred)
    roc_data[name] = {
        "train": (roc_curve(y_train, p_train), roc_auc_score(y_train, p_train)),
        "test": (roc_curve(y_test, p_test), roc_auc_score(y_test, p_test)),
    }

    rows.append({
        "Model": name,
        "Accuracy_%": accuracy_score(y_test, y_pred) * 100,
        "Precision_%": precision_score(y_test, y_pred, average="weighted") * 100,
        "Recall_%": recall_score(y_test, y_pred, average="weighted") * 100,
        "F1_%": f1_score(y_test, y_pred, average="weighted") * 100,
        "Paper_Acc_%": paper[name]["acc"],
        "Paper_F1_%": paper[name]["f1"],
        "Train_AUC": roc_data[name]["train"][1],
        "Test_AUC": roc_data[name]["test"][1],
        "Predict_time_s": predict_time,
    })

table = pd.DataFrame(rows).round(4)
print(table.to_string(index=False))
table.to_csv("results/step6_final_metrics.csv", index=False)

# ---- Figure: confusion matrices (class 0 = phishing, 1 = legitimate) ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (name, cm) in zip(axes, cms.items()):
    ax.imshow(cm, cmap="Blues")
    ax.set_title("Confusion matrix: " + name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Phishing (0)", "Legit (1)"])
    ax.set_yticklabels(["Phishing (0)", "Legit (1)"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.tight_layout()
plt.savefig("figures/fig_confusion_matrices.png", dpi=150)
plt.close()

# ---- Figure: ROC curves ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (name, d) in zip(axes, roc_data.items()):
    (fpr_tr, tpr_tr, _), auc_tr = d["train"]
    (fpr_te, tpr_te, _), auc_te = d["test"]
    ax.plot(fpr_tr, tpr_tr, label="Train AUC: %.3f" % auc_tr)
    ax.plot(fpr_te, tpr_te, label="Test AUC: %.3f" % auc_te)
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_title(name + " ROC curve")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig("figures/fig_roc_curves.png", dpi=150)
plt.close()

# ---- Figure: accuracy, mine vs paper ----
fig, ax = plt.subplots(figsize=(7, 5))
x = range(len(table))
ax.bar([i - 0.2 for i in x], table["Accuracy_%"], width=0.4, label="My result")
ax.bar([i + 0.2 for i in x], table["Paper_Acc_%"], width=0.4, label="Paper")
ax.set_xticks(list(x))
ax.set_xticklabels(table["Model"])
ax.set_ylim(90, 100)
ax.set_ylabel("Accuracy (%)")
ax.set_title("Accuracy: my reproduction vs paper")
ax.legend()
plt.tight_layout()
plt.savefig("figures/fig_accuracy_vs_paper.png", dpi=150)
plt.close()

print("\nSaved: results/step6_final_metrics.csv")
print("Saved: figures/fig_confusion_matrices.png, fig_roc_curves.png, fig_accuracy_vs_paper.png")