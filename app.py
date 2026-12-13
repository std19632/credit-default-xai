"""Streamlit app: credit-card default prediction with LIME + SHAP explanations.
Loads saved artifacts only - never retrains.     Run:  streamlit run app.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from explain import agreement, build_explainers, lime_explain, load_artifacts, shap_explain  # noqa: E402

st.set_page_config(page_title="Credit Default Explainer", layout="wide")

LABELS = {
    "LIMIT_BAL": "Credit limit (NT$)", "SEX": "Sex", "EDUCATION": "Education", "MARRIAGE": "Marital status",
    "AGE": "Age (years)",
    "PAY_0": "Repayment status Sep", "PAY_2": "Repayment status Aug", "PAY_3": "Repayment status Jul",
    "PAY_4": "Repayment status Jun", "PAY_5": "Repayment status May", "PAY_6": "Repayment status Apr",
    **{f"BILL_AMT{i}": f"Bill amount {m} (NT$)" for i, m in zip(range(1, 7), ["Sep", "Aug", "Jul", "Jun", "May", "Apr"])},
    **{f"PAY_AMT{i}": f"Amount paid {m} (NT$)" for i, m in zip(range(1, 7), ["Sep", "Aug", "Jul", "Jun", "May", "Apr"])},
}
CAT_OPTIONS = {
    "SEX": {1: "Male", 2: "Female"},
    "EDUCATION": {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"},
    "MARRIAGE": {1: "Married", 2: "Single", 3: "Other"},
}
PAY_OPTIONS = {-2: "-2: No consumption", -1: "-1: Paid in full", 0: "0: Revolving credit (min. paid)",
               **{k: f"{k}: Delayed {k} month(s)" for k in range(1, 9)}}


@st.cache_resource
def get_resources():
    model, meta, bg, lime_train = load_artifacts()
    shap_exp, lime_exp = build_explainers(model, meta, bg, lime_train)
    return model, meta, shap_exp, lime_exp


model, meta, shap_exp, lime_exp = get_resources()
FEATS = meta["features"]

st.title("💳 Credit Card Default Risk — with LIME & SHAP explanations")
st.caption(f"Model: **{meta['model_name']}** (pre-trained, loaded from disk). "
           f"Test ROC-AUC: {meta['test_metrics']['roc_auc']:.3f}")

# ---------------- Input form ----------------
with st.form("client"):
    st.subheader("Client information")
    c1, c2, c3 = st.columns(3)
    vals = {}
    with c1:
        vals["LIMIT_BAL"] = st.number_input(LABELS["LIMIT_BAL"], min_value=0.0, value=meta["medians"]["LIMIT_BAL"], step=10000.0)
        vals["AGE"] = st.number_input(LABELS["AGE"], min_value=18, max_value=100, value=int(meta["medians"]["AGE"]))
        for c in ["SEX", "EDUCATION", "MARRIAGE"]:
            vals[c] = st.selectbox(LABELS[c], list(CAT_OPTIONS[c]), format_func=CAT_OPTIONS[c].get)
    with c2:
        st.markdown("**Repayment status (last 6 months)**")
        for c in ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]:
            vals[c] = st.selectbox(LABELS[c], list(PAY_OPTIONS), index=2, format_func=PAY_OPTIONS.get)
    with c3:
        st.markdown("**Bill and payment amounts (NT$)**")
        for i in range(1, 7):
            b, p = st.columns(2)
            vals[f"BILL_AMT{i}"] = b.number_input(LABELS[f"BILL_AMT{i}"], value=meta["medians"][f"BILL_AMT{i}"], step=1000.0)
            vals[f"PAY_AMT{i}"] = p.number_input(LABELS[f"PAY_AMT{i}"], min_value=0.0, value=meta["medians"][f"PAY_AMT{i}"], step=500.0)
    seed = st.number_input("LIME random seed", min_value=0, value=42)
    submitted = st.form_submit_button("Predict & explain", type="primary")

# ---------------- Validation ----------------
def validate(v):
    errs, warns = [], []
    if v["LIMIT_BAL"] <= 0:
        errs.append("Credit limit must be greater than 0.")
    for i in range(1, 7):
        if v[f"PAY_AMT{i}"] < 0:
            errs.append(f"{LABELS[f'PAY_AMT{i}']} cannot be negative.")
    for c in FEATS:
        lo, hi = meta["ranges"][c]
        if not (lo <= v[c] <= hi):
            warns.append(f"{LABELS[c]} = {v[c]:,.0f} is outside the training range [{lo:,.0f}, {hi:,.0f}]; "
                         "the prediction is an extrapolation and less reliable.")
    return errs, warns


def bar(series, title, xlabel):
    s = series[series.abs() > 0].reindex(series.abs().sort_values().index).dropna().tail(10)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh([LABELS.get(i, i) for i in s.index], s.values,
            color=["#d62728" if v > 0 else "#1f77b4" for v in s.values])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(title); ax.set_xlabel(xlabel)
    fig.tight_layout()
    return fig


if submitted:
    errs, warns = validate(vals)
    for e in errs:
        st.error(e)
    if errs:
        st.stop()
    for w in warns:
        st.warning(w)

    x = pd.DataFrame([vals])[FEATS].astype(float)
    with st.spinner("Computing explanations..."):
        s = shap_explain(shap_exp, model, x)
        l = lime_explain(lime_exp, model, x, seed=int(seed))
        a = agreement(l["values"], s["values"])

    p = s["model_output"]
    pred = "Default" if p >= meta["threshold"] else "No default"
    st.header("Prediction")
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted class", pred)
    m2.metric("P(default)", f"{p:.1%}")
    m3.metric("P(no default)", f"{1-p:.1%}")

    st.header("Local explanations")
    st.info("Both methods explain the same output: **probability of default** (class 1), "
            "on the original input features. Red = pushes risk up, blue = pushes risk down.")
    e1, e2 = st.columns(2)
    with e1:
        st.subheader("LIME")
        st.pyplot(bar(l["values"], "LIME local weights", "Weight on P(default)"))
        st.markdown("**LIME diagnostics**")
        st.table(pd.DataFrame({"Value": [f"{l['fidelity_r2']:.3f}", f"{l['blackbox_pred']:.4f}", f"{l['surrogate_pred']:.4f}"]},
                              index=["Local weighted fidelity (R²)", "Black-box prediction", "Local surrogate prediction"]))
        with st.expander("LIME rules"):
            st.write(pd.Series(l["rules"], name="weight"))
    with e2:
        st.subheader("SHAP")
        st.pyplot(bar(s["values"], "SHAP values", "Contribution to P(default)"))
        st.markdown("**SHAP diagnostics** (scale: probability)")
        st.table(pd.DataFrame({"Value": [f"{s['base_value']:.4f}", f"{s['reconstructed']:.4f}",
                                         f"{s['model_output']:.4f}", f"{s['abs_error']:.2e}"]},
                              index=["Baseline E[f(x)]", "Reconstructed output (base + ΣSHAP)",
                                     "Model output", "Absolute reconstruction error"]))

    st.header("Agreement between LIME and SHAP")
    g1, g2, g3, g4 = st.columns(4)
    g1.write("**Top-3 LIME**"); g1.write(a["top_lime"])
    g2.write("**Top-3 SHAP**"); g2.write(a["top_shap"])
    g3.metric("Top-3 agreement", f"{a['topk_agreement']:.2f}", help="|shared| / 3")
    g4.metric("Directional agreement", "n/a" if np.isnan(a["directional_agreement"]) else f"{a['directional_agreement']:.2f}",
              help="Share of shared top-3 features where both methods agree on the sign")

    st.header("What does this mean?")
    up = s["values"][s["values"] > 0].sort_values(ascending=False).head(2).index.tolist()
    down = s["values"][s["values"] < 0].sort_values().head(2).index.tolist()
    st.markdown(
        f"The model estimates a **{p:.0%} chance** that this client will miss next month's payment "
        f"(the model's average score is {s['base_value']:.0%}; scores are inflated by class weighting, "
        f"so compare clients by rank rather than reading them as exact probabilities). "
        + (f"The factors that **raised** the risk most are {', '.join(LABELS[f] for f in up)}. " if up else "")
        + (f"The factors that **lowered** it most are {', '.join(LABELS[f] for f in down)}. " if down else "")
        + ("Both explanation methods broadly agree on the key drivers." if a["topk_agreement"] >= 2/3
           else "The two explanation methods disagree somewhat, so treat the ranking of drivers with caution.")
    )
    st.markdown(
        "**Limitations:** these explanations describe how *the model* reacts, not what *causes* default. "
        "They show associations learned from 2005 Taiwanese data and may not transfer to other times or places. "
        "LIME is an approximation from random samples (results can shift with the seed, check the R²); "
        "SHAP values depend on the chosen background data. Sensitive attributes like sex or marital status "
        "may appear as drivers, which raises fairness concerns. This tool should support, not replace, human judgement."
    )
