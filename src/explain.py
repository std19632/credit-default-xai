"""LIME + SHAP explanation utilities shared by the Streamlit app and the evaluation script.

Both methods explain the SAME output: P(default = 1), on the PROBABILITY scale,
over the 23 ORIGINAL input features (the model is trained directly on them).
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"


def load_artifacts():
    model = joblib.load(ART / "model.joblib")
    meta = joblib.load(ART / "metadata.joblib")
    background = joblib.load(ART / "background.joblib")      # small train sample for SHAP
    lime_train = joblib.load(ART / "lime_training.joblib")   # train sample for LIME statistics
    return model, meta, background, lime_train


def build_explainers(model, meta, background, lime_train):
    features = meta["features"]
    shap_exp = shap.TreeExplainer(
        model,
        data=background,
        model_output="probability",            # explain P(default) directly
        feature_perturbation="interventional",
    )
    cat_idx = [features.index(c) for c in meta["categorical"]]
    lime_exp = LimeTabularExplainer(
        training_data=lime_train.values,
        feature_names=features,
        class_names=["No default", "Default"],
        categorical_features=cat_idx,
        mode="classification",
        discretize_continuous=True,
    )
    return shap_exp, lime_exp


def predict_proba_fn(model, features):
    def f(X):
        return model.predict_proba(pd.DataFrame(X, columns=features))
    return f


def shap_explain(shap_exp, model, x: pd.DataFrame):
    """x: one-row DataFrame. Returns dict with values per feature + diagnostics."""
    sv = shap_exp.shap_values(x)
    sv = np.asarray(sv)
    # handle (n, f), (n, f, 2) and list-of-2 formats
    if sv.ndim == 3 and sv.shape[-1] == 2:
        sv = sv[..., 1]
    elif sv.ndim == 3 and sv.shape[0] == 2:
        sv = sv[1]
    vals = sv.reshape(-1)
    base = np.asarray(shap_exp.expected_value).reshape(-1)
    base = float(base[-1])
    model_out = float(model.predict_proba(x)[0, 1])
    recon = base + float(vals.sum())
    return {
        "values": pd.Series(vals, index=x.columns),
        "base_value": base,
        "reconstructed": recon,
        "model_output": model_out,
        "abs_error": abs(recon - model_out),
        "scale": "probability of default (class 1)",
    }


def lime_explain(lime_exp, model, x: pd.DataFrame, seed: int = 42, num_features: int = 10, num_samples: int = 5000):
    features = list(x.columns)
    lime_exp.random_state = np.random.RandomState(seed)
    if hasattr(lime_exp, "discretizer") and lime_exp.discretizer is not None:
        lime_exp.discretizer.random_state = np.random.RandomState(seed)
    exp = lime_exp.explain_instance(
        x.values[0], predict_proba_fn(model, features),
        labels=(1,), num_features=num_features, num_samples=num_samples,
    )
    weights = pd.Series(0.0, index=features)
    for idx, w in exp.as_map()[1]:                 # map back to ORIGINAL feature index
        weights.iloc[idx] = w
    rules = dict(exp.as_list(label=1))            # human-readable conditions, e.g. "PAY_0 > 1.00"
    return {
        "values": weights,
        "rules": rules,
        "fidelity_r2": float(exp.score),          # weighted R^2 of local surrogate
        "surrogate_pred": float(np.asarray(exp.local_pred).reshape(-1)[0]),
        "blackbox_pred": float(model.predict_proba(x)[0, 1]),
        "intercept": float(exp.intercept[1]),
    }


def agreement(lime_vals: pd.Series, shap_vals: pd.Series, k: int = 3):
    top_l = lime_vals.abs().sort_values(ascending=False).index[:k].tolist()
    top_s = shap_vals.abs().sort_values(ascending=False).index[:k].tolist()
    shared = [f for f in top_l if f in top_s]
    same_sign = [f for f in shared if np.sign(lime_vals[f]) == np.sign(shap_vals[f])]
    return {
        "top_lime": top_l,
        "top_shap": top_s,
        "shared": shared,
        "topk_agreement": len(shared) / k,
        "directional_agreement": (len(same_sign) / len(shared)) if shared else np.nan,
    }
