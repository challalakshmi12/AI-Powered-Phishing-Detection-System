# step2_preprocess_split.py
# Purpose: run the paper's preprocessing and split, then print what we got.

from common import load_and_split

X_train, X_test, y_train, y_test = load_and_split()

print("Number of features:", X_train.shape[1])
print("Train size:", X_train.shape[0])
print("Test size :", X_test.shape[0])

print("\nTrain class counts (0 = phishing, 1 = legitimate):")
print(y_train.value_counts().sort_index())

print("\nTest class counts (0 = phishing, 1 = legitimate):")
print(y_test.value_counts().sort_index())

print("\nPaper's test counts (Tables 2-4): class 0 = 1228, class 1 = 983")