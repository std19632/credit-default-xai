"""Data loading and cleaning for the Default of Credit Card Clients (Taiwan, UCI id=350) dataset."""
from pathlib import Path

import pandas as pd

TARGET = "default"

FEATURES = [
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
]
CATEGORICAL = ["SEX", "EDUCATION", "MARRIAGE"]

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    # ucimlrepo / raw .xls header variants: X1..X23 + Y
    if "X1" in df.columns:
        mapping = {f"X{i+1}": name for i, name in enumerate(FEATURES)}
        mapping["Y"] = TARGET
        df = df.rename(columns=mapping)
    df = df.rename(columns={
        "default payment next month": TARGET,
        "default.payment.next.month": TARGET,
        "PAY_1": "PAY_0",
    })
    return df


def load_raw() -> pd.DataFrame:
    """Load the dataset from data/ (xls or csv). Falls back to ucimlrepo download."""
    candidates = list(DATA_DIR.glob("*.xls")) + list(DATA_DIR.glob("*.xlsx")) + list(DATA_DIR.glob("*.csv"))
    if candidates:
        path = candidates[0]
        if path.suffix in (".xls", ".xlsx"):
            df = pd.read_excel(path, header=1)  # first row of the UCI file is X1..X23 labels
        else:
            df = pd.read_csv(path)
    else:
        from ucimlrepo import fetch_ucirepo
        d = fetch_ucirepo(id=350)
        df = pd.concat([d.data.features, d.data.targets], axis=1)
    df = _standardise_columns(df)
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Columns missing after loading: {missing}")
    return df[FEATURES + [TARGET]]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic, row-wise cleaning only (no statistics learned from data -> no leakage)."""
    df = df.copy().drop_duplicates()
    # EDUCATION: 1=grad school, 2=university, 3=high school, 4=others; 0/5/6 are undocumented -> others
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    # MARRIAGE: 1=married, 2=single, 3=others; 0 undocumented -> others
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df.astype({c: "int64" for c in CATEGORICAL + [TARGET]})


def load_clean():
    df = clean(load_raw())
    return df[FEATURES], df[TARGET]
