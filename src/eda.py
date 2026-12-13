"""Exploratory data analysis. Saves tables + figures to experiments/eda/.   Run: python src/eda.py"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import FEATURES, TARGET, clean, load_raw  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "experiments" / "eda"
OUT.mkdir(parents=True, exist_ok=True)

raw = load_raw()
print("Raw shape:", raw.shape)
print("Missing values:", int(raw.isna().sum().sum()))
print("Duplicate rows:", int(raw.duplicated().sum()))
print("Undocumented EDUCATION codes (0,5,6):", int(raw["EDUCATION"].isin([0, 5, 6]).sum()))
print("Undocumented MARRIAGE code (0):", int((raw["MARRIAGE"] == 0).sum()))
df = clean(raw)
print("Clean shape:", df.shape)
print("Class balance:\n", df[TARGET].value_counts(normalize=True).round(3))

df.describe().T.round(2).to_csv(OUT / "describe.csv")
df.corr()[TARGET].drop(TARGET).sort_values().to_csv(OUT / "corr_with_target.csv")

fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(df[FEATURES].corr(), cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=90); ax.set_yticks(range(len(FEATURES)), FEATURES)
fig.colorbar(im); ax.set_title("Feature correlation"); fig.tight_layout(); fig.savefig(OUT / "corr_heatmap.png", dpi=120)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
df.groupby("PAY_0")[TARGET].mean().plot.bar(ax=axes[0], title="Default rate by PAY_0 (Sep status)")
df.boxplot(column="LIMIT_BAL", by=TARGET, ax=axes[1]); axes[1].set_title("Credit limit by default")
df[TARGET].value_counts().plot.bar(ax=axes[2], title="Class counts")
fig.suptitle(""); fig.tight_layout(); fig.savefig(OUT / "key_plots.png", dpi=120)
print(f"Saved EDA outputs to {OUT}")
