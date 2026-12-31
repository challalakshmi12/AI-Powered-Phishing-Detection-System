# step1_check_data.py
# Purpose: check that the dataset loads and matches the paper.

import pandas as pd

# Load the CSV file (the path is relative to the project folder)
df = pd.read_csv("data/phishing_uci.csv")

print("Shape (rows, columns):", df.shape)
print("Column names:")
print(list(df.columns))

# The paper says: drop the index column, if there is one.
if "index" in df.columns:
    df = df.drop(columns="index")
    print("Dropped the 'index' column")
else:
    print("This file has no 'index' column, nothing to drop")

print("Missing values:", df.isna().sum().sum())

print("Class counts in the 'Result' column:")
print(df["Result"].value_counts())

print("Exact duplicate rows:", df.duplicated().sum())