# app.py
# Dashboard: hybrid stacking model + SHAP + LIME explanations.
# Run from the project root with:  streamlit run v2_improved\app.py

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import shap
from lime.lime_tabular import LimeTabularExplainer

st.set_page_config(page_title="Phishing Detector", layout="wide")


@st.cache_resource
def load_everything():
    bundle = joblib.load("models/stacking_model.joblib")
    stack = bundle["model"]
    features = bundle["features"]
    # SHAP explains the XGBoost member of the stack (exact for trees)
    shap_explainer = shap.TreeExplainer(stack.named_estimators_["xgb"])
    # LIME explains the WHOLE stack through predict_proba
    lime_explainer = LimeTabularExplainer(
        bundle["X_train"].values,
        feature_names=features,
        class_names=["Phishing", "Legitimate"],
        categorical_features=list(range(len(features))),
        discretize_continuous=False,
        random_state=42,
    )
    return bundle, shap_explainer, lime_explainer


bundle, shap_explainer, lime_explainer = load_everything()
stack = bundle["model"]
features = bundle["features"]
X_train, X_test, y_test = bundle["X_train"], bundle["X_test"], bundle["y_test"]


def contribution_plot(names, values, title):
    """values > 0 push toward PHISHING (red), values < 0 toward LEGITIMATE (green)."""
    order = np.argsort(np.abs(values))[::-1][:10][::-1]
    names = [names[i] for i in order]
    values = np.array(values)[order]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.barh(names, values, color=["#d62728" if v > 0 else "#2ca02c" for v in values])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel("<- toward legitimate    toward phishing ->")
    fig.tight_layout()
    return fig


st.title("Phishing Website Detector")
st.caption("Hybrid stacking model (GBM + XGBoost + LightGBM + Random Forest) with SHAP and LIME explanations")

# ---------------- Sidebar: choose the input ----------------
st.sidebar.header("1. Choose the website")
mode = st.sidebar.radio("Input mode", ["Pick an example", "Set the 30 features myself"])

row = None
actual = None

if mode == "Pick an example":
    kind = st.sidebar.selectbox("Example type", ["Phishing site", "Legitimate site"])
    wanted = 0 if kind == "Phishing site" else 1
    indices = np.where(y_test.values == wanted)[0]
    number = st.sidebar.number_input("Example number", min_value=1, max_value=len(indices), value=1, step=1)
    row = X_test.iloc[[indices[number - 1]]]
    actual = "Phishing" if wanted == 0 else "Legitimate"
    with st.expander("Show the 30 feature values of this example"):
        st.dataframe(row.T.rename(columns={row.index[0]: "value"}))
else:
    st.sidebar.write("Set each feature below (-1 = phishing-like, 0 = suspicious, 1 = legitimate-like).")
    values = {}
    cols = st.columns(3)
    for i, f in enumerate(features):
        options = sorted(int(v) for v in X_train[f].unique())
        default = int(X_train[f].mode()[0])
        values[f] = cols[i % 3].selectbox(f, options, index=options.index(default), key="feat_" + f)
    row = pd.DataFrame([values], columns=features)

# ---------------- Prediction ----------------
proba = stack.predict_proba(row)[0]       # [P(phishing), P(legitimate)] because class 0 = phishing
p_phish = proba[0]

st.header("Result")
c1, c2, c3 = st.columns(3)
if p_phish >= 0.5:
    c1.error("PHISHING")
else:
    c1.success("LEGITIMATE")
c2.metric("Probability of phishing", "%.1f %%" % (p_phish * 100))
if actual is not None:
    c3.metric("Actual label (known in dataset)", actual)

# ---------------- Explanations ----------------
st.header("Why did the model decide this?")
left, right = st.columns(2)

with left:
    shap_vals = shap_explainer.shap_values(row)[0]     # log-odds toward class 1 (legitimate)
    fig = contribution_plot(features, -shap_vals, "SHAP (XGBoost member of the hybrid)")
    st.pyplot(fig)

with right:
    with st.spinner("Computing LIME explanation..."):
        predict_fn = lambda a: stack.predict_proba(pd.DataFrame(a, columns=features))
        exp = lime_explainer.explain_instance(row.values[0], predict_fn, num_features=10, num_samples=1000)
        pairs = exp.as_map()[1]                          # weights toward class 1 (legitimate)
        names = [features[i] for i, w in pairs]
        weights = [-w for i, w in pairs]
    fig = contribution_plot(names, weights, "LIME (whole hybrid model)")
    st.pyplot(fig)

st.info(
    "Red bars push toward phishing, green bars toward legitimate. SHAP and LIME agree on the "
    "most important features but can differ on the smaller ones, so we show both."
)

# ---------------- Honest limits ----------------
with st.expander("About this model and its limits"):
    st.write(
        "- Trained on the UCI/Kaggle phishing dataset after removing 5,206 exact duplicate rows.\n"
        "- Test accuracy on a random split is about 95-96%.\n"
        "- On phishing patterns the model never saw (simulated zero-day test), it caught only about "
        "82% of phishing sites, so a random-split score overstates real-world performance.\n"
        "- The 30 features (SSL state, web traffic, domain age ...) need live internet lookups, "
        "so this demo takes feature values and not a raw URL."
    )