from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "expenses.csv"
TARGET = "smoker"


@st.cache_data(show_spinner=False)
def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    frame = pd.read_csv(path)
    required = {"age", "sex", "bmi", "children", "smoker", "region", "charges"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    return frame


def build_feature_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    working = df.copy()
    categorical = working.select_dtypes(include=["int64", "object"]).columns.tolist()
    categorical.remove(TARGET)
    encoded = pd.get_dummies(working, columns=categorical)
    encoded[TARGET] = encoded[TARGET].map({"yes": 1, "no": 0})
    return encoded.drop(columns=TARGET), encoded[TARGET].astype(int)


def align_features(frame: pd.DataFrame, model: object) -> pd.DataFrame:
    expected = list(getattr(model, "feature_names_in_", []))
    if expected:
        return frame.reindex(columns=expected, fill_value=0)
    expected_count = getattr(model, "n_features_in_", frame.shape[1])
    if frame.shape[1] != expected_count:
        raise ValueError(
            f"Feature mismatch: model expects {expected_count}, received {frame.shape[1]}."
        )
    return frame


def encode_single_input(payload: dict[str, object], model: object) -> pd.DataFrame:
    raw = pd.DataFrame([payload])
    categorical = ["age", "sex", "children", "region"]
    encoded = pd.get_dummies(raw, columns=categorical)
    return align_features(encoded, model)


def iqr_outlier_counts(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for column in df.select_dtypes(include=np.number).columns:
        q1, q3 = df[column].quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((df[column] < low) | (df[column] > high)).sum())
        rows.append({"Feature": column, "Outliers": count, "Rate": count / len(df)})
    return pd.DataFrame(rows)

