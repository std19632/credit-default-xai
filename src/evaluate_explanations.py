"""Evaluate LIME + SHAP on 30 random held-out test observations, pick representative cases,
and run the 5-seed LIME stability check.   Run:  python src/evaluate_explanations.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from explain import (ART, ROOT, agreement, build_explainers, lime_explain,  # noqa: E402
                     load_artifacts, shap_explain)

OUT = ROOT / "experiments"


def main():
    model, meta, bg, lime_train = load_artifacts()
    shap_exp, lime_exp = build_explainers(model, meta, bg, lime_train)
    feats = meta["features"]
    test = pd.read_csv(ART / "test_set.csv")
    sample = test.sample(30, random_state=2026)

    rows = []
    for i, (idx, r) in enumerate(sample.iterrows()):
        x = r[feats].to_frame().T.astype(float)
        s = shap_explain(shap_exp, model, x)
        l = lime_explain(lime_exp, model, x, seed=42)
        a = agreement(l["values"], s["values"])
        rows.append({
            "test_index": idx, "true_label": int(r["default"]), "p_default": s["model_output"],
            "lime_fidelity_r2": l["fidelity_r2"], "lime_surrogate_pred": l["surrogate_pred"],
            "shap_base": s["base_value"], "shap_reconstructed": s["reconstructed"],
            "shap_abs_error": s["abs_error"], "top3_agreement": a["topk_agreement"],
            "directional_agreement": a["directional_agreement"],
            "top3_lime": ", ".join(a["top_lime"]), "top3_shap": ", ".join(a["top_shap"]),
        })
        print(f"[{i+1:2d}/30] p={s['model_output']:.3f}  R2={l['fidelity_r2']:.3f}  "
              f"agree={a['topk_agreement']:.2f}  shap_err={s['abs_error']:.2e}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "explanation_eval_30.csv", index=False)
    stats = df[["lime_fidelity_r2", "shap_abs_error", "top3_agreement", "directional_agreement"]] \
        .agg(["mean", "median", "std", "min", "max"]).T
    stats.to_csv(OUT / "explanation_summary_stats.csv")
    print("\nSummary statistics:\n", stats.round(4))

    # Representative cases
    cases = {
        # highest LIME fidelity among cases where at least 2 of the top-3 features agree
        "1_high_fidelity_strong_agreement": df[df["top3_agreement"] >= 2/3].sort_values("lime_fidelity_r2", ascending=False).iloc[0],
        "2_low_fidelity": df.sort_values("lime_fidelity_r2").iloc[0],
        "3_disagreement": df.sort_values(["top3_agreement", "lime_fidelity_r2"]).iloc[0],
    }
    case_df = pd.DataFrame(cases).T
    case_df.to_csv(OUT / "representative_cases.csv")
    print("\nRepresentative cases:\n", case_df[["test_index", "p_default", "lime_fidelity_r2",
                                              "top3_agreement", "top3_lime", "top3_shap"]])

    # Seed stability: one observation, five LIME seeds
    idx = int(cases["1_high_fidelity_strong_agreement"]["test_index"])
    x = test.loc[[idx], feats].astype(float)
    seed_rows, tops = [], []
    for seed in [0, 1, 2, 3, 4]:
        l = lime_explain(lime_exp, model, x, seed=seed)
        top5 = l["values"].abs().sort_values(ascending=False).index[:5].tolist()
        tops.append(set(top5[:3]))
        seed_rows.append({"seed": seed, "fidelity_r2": l["fidelity_r2"], "top5": ", ".join(top5),
                          **{f"w_{f}": l["values"][f] for f in feats}})
    sdf = pd.DataFrame(seed_rows)
    jacc = [len(a & b) / len(a | b) for i, a in enumerate(tops) for b in tops[i+1:]]
    sdf.to_csv(OUT / "lime_seed_stability.csv", index=False)
    wcols = [c for c in sdf.columns if c.startswith("w_")]
    cv = (sdf[wcols].std() / sdf[wcols].mean().abs()).replace(np.inf, np.nan)
    print(f"\nSeed stability on test index {idx}:")
    print(sdf[["seed", "fidelity_r2", "top5"]].to_string(index=False))
    print(f"Mean pairwise Jaccard of top-3 sets: {np.mean(jacc):.3f}")
    print("Weight std across seeds (top features):\n",
          sdf[wcols].std().sort_values(ascending=False).head(5).round(4))


if __name__ == "__main__":
    main()
