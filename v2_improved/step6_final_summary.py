# step6_final_summary.py
# Purpose: combine the saved results into final tables and figures.
# No new experiments are run. It only reads the CSV files from results/.

import pandas as pd
import matplotlib.pyplot as plt


def clean(name):
    """Make model names consistent across files."""
    n = str(name)
    if n.lower() == "stacking":
        return "Stacking"
    if n.lower() == "rf":
        return "RF"
    return n.upper()   # GBM, XGB, LGBM


s1 = pd.read_csv("results/v2_step1_dedup_all_runs.csv")
s2 = pd.read_csv("results/v2_step2_stacking_all_runs.csv")
s3 = pd.read_csv("results/v2_step3_zeroday_all_runs.csv")
for d in (s1, s2, s3):
    d["Model"] = d["Model"].map(clean)

# ---------- Table 1: effect of duplicate rows ----------
t1 = s1.groupby(["Model", "Setting"])["Accuracy"].mean().unstack("Setting")
t1.columns = ["A_keep_duplicates_%", "B_remove_duplicates_%"]
t1["Drop_points"] = (t1["B_remove_duplicates_%"] - t1["A_keep_duplicates_%"])
paper = {"GBM": 94.21, "XGB": 97.78, "LGBM": 97.29}
t1.insert(0, "Paper_%", pd.Series(paper))
t1 = t1.round(2)
print("TABLE 1: Accuracy with and without duplicate rows (mean of 10 splits)")
print(t1.to_string())
t1.to_csv("results/final_table1_duplicates.csv")

# ---------- Table 2: hybrid versus single models (duplicate-free) ----------
t2 = s2.groupby("Model")[["Accuracy", "F1", "Phishing_recall"]].agg(["mean", "std"]).round(2)
print("\nTABLE 2: Hybrid stacking versus single models, duplicate-free data (10 splits)")
print(t2.to_string())
t2.to_csv("results/final_table2_hybrid.csv")

# ---------- Table 3: simulated zero-day ----------
t3 = s3.groupby(["Model", "Setting"])["Phishing_recall"].mean().unstack("Setting")
t3["Drop_points"] = t3["Unseen cluster"] - t3["Random control"]
t3 = t3.round(2)
print("\nTABLE 3: Phishing recall (%), seen patterns versus unseen cluster (5 clusters)")
print(t3.to_string())
t3.to_csv("results/final_table3_zeroday.csv")

# ---------- Figure 1: duplicates ----------
order = ["GBM", "XGB", "LGBM"]
fig, ax = plt.subplots(figsize=(7, 5))
x = range(len(order))
ax.bar([i - 0.27 for i in x], [paper[m] for m in order], width=0.27, label="Paper")
ax.bar(list(x), [t1.loc[m, "A_keep_duplicates_%"] for m in order], width=0.27, label="Ours, duplicates kept")
ax.bar([i + 0.27 for i in x], [t1.loc[m, "B_remove_duplicates_%"] for m in order], width=0.27, label="Ours, duplicates removed")
ax.set_xticks(list(x))
ax.set_xticklabels(order)
ax.set_ylim(90, 100)
ax.set_ylabel("Accuracy (%)")
ax.set_title("Effect of duplicate rows on accuracy")
ax.legend()
plt.tight_layout()
plt.savefig("figures/v2_final_duplicates.png", dpi=150)
plt.close()

# ---------- Figure 2: zero-day ----------
order2 = ["GBM", "XGB", "LGBM", "RF", "Stacking"]
fig, ax = plt.subplots(figsize=(8, 5))
x = range(len(order2))
ax.bar([i - 0.2 for i in x], [t3.loc[m, "Random control"] for m in order2], width=0.4, label="Seen patterns (random)")
ax.bar([i + 0.2 for i in x], [t3.loc[m, "Unseen cluster"] for m in order2], width=0.4, label="Unseen cluster (simulated zero-day)")
ax.set_xticks(list(x))
ax.set_xticklabels(order2)
ax.set_ylim(70, 100)
ax.set_ylabel("Phishing recall (%)")
ax.set_title("Phishing caught: seen versus unseen attack patterns")
ax.legend()
plt.tight_layout()
plt.savefig("figures/v2_final_zeroday.png", dpi=150)
plt.close()

print("\nSaved: results/final_table1_duplicates.csv, final_table2_hybrid.csv, final_table3_zeroday.csv")
print("Saved: figures/v2_final_duplicates.png, figures/v2_final_zeroday.png")