# step7_check_url_data.py
# Purpose: look at the PhiUSIIL dataset before building anything on it.

import pandas as pd

df = pd.read_csv("data/phiusiil.csv", usecols=["URL", "label"])
print("Rows:", len(df))

print("\nLabel counts (docs say: 1 = legitimate, 0 = phishing):")
print(df["label"].value_counts())

print("\nDuplicate URLs:", df["URL"].duplicated().sum())
print("Same URL with different labels:",
      (df.groupby("URL")["label"].nunique() > 1).sum())

print("\n5 sample URLs for each label:")
for lab, name in [(0, "label 0"), (1, "label 1")]:
    print("---", name)
    for u in df[df["label"] == lab]["URL"].sample(5, random_state=1):
        print("  ", u[:100])

# Simple shortcut check: do the two classes differ in https / www?
df["starts_https"] = df["URL"].str.lower().str.startswith("https")
df["has_www"] = df["URL"].str.lower().str.contains("://www.", regex=False)
df["length"] = df["URL"].str.len()
print("\nShortcut check, by label:")
print(df.groupby("label")[["starts_https", "has_www", "length"]].mean().round(3))