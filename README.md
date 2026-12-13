# Explainable Credit Card Default Prediction (LIME + SHAP)

Predicts whether a credit-card client will default next month, and explains each prediction with LIME and SHAP.

- **Dataset:** Default of Credit Card Clients (Taiwan, 2005), UCI ML Repository id 350. 30,000 clients and 23 input features. Binary target `default`.
- **Live app:** https://std19632-credit-default-xai.streamlit.app
- **GitHub:** https://github.com/std19632/credit-default-xai
- **Models:** Logistic Regression (interpretable baseline), Random Forest, XGBoost, LightGBM. Best black-box chosen by 5-fold CV ROC-AUC.

## Repository structure
```
app.py                        Streamlit app (loads artifacts, never retrains)
src/data.py                   loading + deterministic cleaning
src/eda.py                    exploratory analysis -> experiments/eda/
src/train.py                  split -> CV tuning -> test evaluation -> save artifacts
src/explain.py                LIME/SHAP helpers shared by app and evaluation
src/evaluate_explanations.py  30-observation evaluation + case selection + seed stability
artifacts/                    model.joblib, metadata.joblib, background.joblib, lime_training.joblib, test_set.csv
experiments/                  cv_results.csv, model_comparison.csv, summary.json, explanation_*.csv
data/                         the raw UCI dataset (.xls) + source/licence note
```

## Reproduce
Use Python 3.12 or 3.13.
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# the dataset is already in data/
python src/eda.py
python src/train.py                     # ~10-20 min; --quick for a smoke test
python src/evaluate_explanations.py
streamlit run app.py
```
All randomness is seeded (`SEED=42`; 30-sample draw uses `random_state=2026`).

## No-leakage design
- Train/test split (80/20, stratified) happens **before** any fitting.
- Cleaning is row-wise only (recoding undocumented category codes), so it learns nothing from the data.
- Scaling for logistic regression sits inside a `Pipeline`, so it is refit inside every CV fold.
- Hyperparameters and model choice use CV on the training set only. The test set is used once, for the final report.

## Explanation setup
Both LIME and SHAP explain **P(default = 1) on the probability scale**, over the 23 original features.
SHAP uses `TreeExplainer(model_output="probability", feature_perturbation="interventional")` with 100 background rows.
LIME uses `LimeTabularExplainer` (5,000 samples, quartile discretization), and its weights are mapped back to the original feature index.

## Deployment
Deployed on Streamlit Community Cloud from this repository (branch `main`, entry point `app.py`, Python 3.13).
The app loads `artifacts/` once with `st.cache_resource` and never retrains on a user request.
Dependencies are pinned in `requirements.txt` to the exact versions used for training, so the saved model unpickles identically in the cloud.
To update the model: re-run `src/train.py` and `src/evaluate_explanations.py`, then commit `artifacts/` and `experiments/`. Streamlit redeploys automatically on push.
