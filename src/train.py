"""Train + tune models with no leakage, log experiments, save artifacts.

Run:  python src/train.py            (full search)
      python src/train.py --quick    (fast smoke test)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import CATEGORICAL, FEATURES, load_clean  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
EXP = ROOT / "experiments"
SEED = 42


def search_spaces(pos_weight):
    return {
        # Interpretable baseline: scaling lives INSIDE the pipeline so CV folds never see validation stats
        "LogisticRegression": (
            Pipeline([("scaler", StandardScaler()),
                      ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
            {"clf__C": loguniform(1e-3, 1e2)},
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=SEED, n_jobs=-1, class_weight="balanced_subsample"),
            {"n_estimators": randint(200, 500), "max_depth": randint(4, 16),
             "min_samples_leaf": randint(5, 60), "max_features": uniform(0.2, 0.6)},
        ),
        "XGBoost": (
            XGBClassifier(random_state=SEED, n_jobs=-1, eval_metric="logloss",
                          tree_method="hist", scale_pos_weight=pos_weight),
            {"n_estimators": randint(200, 700), "max_depth": randint(2, 7),
             "learning_rate": loguniform(0.01, 0.2), "subsample": uniform(0.6, 0.4),
             "colsample_bytree": uniform(0.5, 0.5), "min_child_weight": randint(1, 20),
             "reg_lambda": loguniform(1e-2, 10)},
        ),
        "LightGBM": (
            LGBMClassifier(random_state=SEED, n_jobs=-1, verbose=-1, is_unbalance=True),
            {"n_estimators": randint(200, 800), "num_leaves": randint(8, 64),
             "learning_rate": loguniform(0.01, 0.2), "subsample": uniform(0.6, 0.4),
             "subsample_freq": [1], "colsample_bytree": uniform(0.5, 0.5),
             "min_child_samples": randint(20, 200), "reg_lambda": loguniform(1e-2, 10)},
        ),
    }


def test_metrics(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "accuracy": accuracy_score(y, yhat), "precision": precision_score(y, yhat),
            "recall": recall_score(y, yhat), "f1": f1_score(y, yhat)}


def main(quick=False):
    ART.mkdir(exist_ok=True); EXP.mkdir(exist_ok=True)
    X, y = load_clean()
    print(f"Data: {X.shape}, default rate = {y.mean():.3f}")

    # 1) Split FIRST. The test set is never touched during tuning.
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    pos_weight = (y_tr == 0).sum() / (y_tr == 1).sum()

    cv = StratifiedKFold(n_splits=3 if quick else 5, shuffle=True, random_state=SEED)
    n_iter = 3 if quick else 15
    runs, searches = [], {}
    for name, (est, space) in search_spaces(pos_weight).items():
        t0 = time.time()
        s = RandomizedSearchCV(est, space, n_iter=n_iter if name != "LogisticRegression" else min(n_iter, 15),
                               scoring="roc_auc", cv=cv, random_state=SEED, n_jobs=1 if name != "LogisticRegression" else -1,
                               return_train_score=True, refit=True)
        s.fit(X_tr, y_tr)
        searches[name] = s
        res = pd.DataFrame(s.cv_results_)
        res.insert(0, "model", name)
        runs.append(res)
        print(f"{name:18s} best CV ROC-AUC = {s.best_score_:.4f}  ({time.time()-t0:.0f}s)  {s.best_params_}")

    all_runs = pd.concat(runs, ignore_index=True)
    keep = ["model", "params", "mean_test_score", "std_test_score", "mean_train_score", "mean_fit_time", "rank_test_score"]
    all_runs[keep].to_csv(EXP / "cv_results.csv", index=False)

    # 2) Pick the best BLACK-BOX model on CV score (not test score)
    blackbox = {k: v for k, v in searches.items() if k != "LogisticRegression"}
    best_name = max(blackbox, key=lambda k: blackbox[k].best_score_)
    best = blackbox[best_name].best_estimator_
    print(f"\nSelected black-box model: {best_name}")

    # 3) Final, one-time evaluation on held-out test set
    summary = {}
    for name, s in searches.items():
        p = s.best_estimator_.predict_proba(X_te)[:, 1]
        summary[name] = {"cv_roc_auc_mean": s.best_score_,
                         "cv_roc_auc_std": float(s.cv_results_["std_test_score"][s.best_index_]),
                         "best_params": {k: (v.item() if hasattr(v, "item") else v) for k, v in s.best_params_.items()},
                         "test": test_metrics(y_te, p)}
    pd.DataFrame({k: {"cv_roc_auc": v["cv_roc_auc_mean"], **{f"test_{m}": x for m, x in v["test"].items()}}
                  for k, v in summary.items()}).T.round(4).to_csv(EXP / "model_comparison.csv")
    p_best = best.predict_proba(X_te)[:, 1]
    print(pd.read_csv(EXP / "model_comparison.csv", index_col=0))
    print("\nConfusion matrix (best, thr=0.5):\n", confusion_matrix(y_te, (p_best >= 0.5).astype(int)))
    print(classification_report(y_te, (p_best >= 0.5).astype(int)))

    # Logistic regression coefficients (built-in interpretability, for the trade-off discussion)
    lr = searches["LogisticRegression"].best_estimator_
    pd.Series(lr.named_steps["clf"].coef_[0], index=FEATURES).sort_values().to_csv(EXP / "logreg_coefficients.csv")

    # 4) Save artifacts for inference (the app never retrains)
    rng = np.random.RandomState(SEED)
    joblib.dump(best, ART / "model.joblib")
    joblib.dump(X_tr.sample(100, random_state=SEED), ART / "background.joblib")
    joblib.dump(X_tr.sample(min(5000, len(X_tr)), random_state=SEED), ART / "lime_training.joblib")
    X_te.assign(default=y_te).to_csv(ART / "test_set.csv", index=False)
    meta = {
        "model_name": best_name, "features": FEATURES, "categorical": CATEGORICAL,
        "ranges": {c: (float(X_tr[c].min()), float(X_tr[c].max())) for c in FEATURES},
        "medians": {c: float(X_tr[c].median()) for c in FEATURES},
        "threshold": 0.5, "train_default_rate": float(y_tr.mean()),
        "test_metrics": summary[best_name]["test"], "seed": SEED,
    }
    joblib.dump(meta, ART / "metadata.joblib")
    with open(EXP / "summary.json", "w") as f:
        json.dump({"selected": best_name, "models": summary}, f, indent=2, default=float)
    print(f"\nArtifacts saved to {ART}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
