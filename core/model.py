from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

from core.data import BASE_DIR, align_features, build_feature_frame


MODEL_PATH = BASE_DIR / "gradient_boosting_model.pkl"


@st.cache_resource(show_spinner=False)
def load_model(path: Path = MODEL_PATH) -> object:
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")
    with path.open("rb") as handle:
        model = pickle.load(handle)
    if not hasattr(model, "predict"):
        raise TypeError("Loaded artifact is not a prediction model.")
    return model


@st.cache_data(show_spinner=False)
def evaluate_model(_model: object, df: pd.DataFrame) -> dict[str, object]:
    x, y = build_feature_frame(df)
    x = align_features(x, _model)
    _, x_test, _, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )
    predicted = _model.predict(x_test)
    probability = _model.predict_proba(x_test)[:, 1]
    fpr, tpr, thresholds = roc_curve(y_test, probability)
    return {
        "accuracy": accuracy_score(y_test, predicted),
        "precision": precision_score(y_test, predicted, zero_division=0),
        "recall": recall_score(y_test, predicted, zero_division=0),
        "f1": f1_score(y_test, predicted, zero_division=0),
        "auc": roc_auc_score(y_test, probability),
        "matrix": confusion_matrix(y_test, predicted),
        "fpr": fpr,
        "tpr": tpr,
        "thresholds": thresholds,
        "test_size": len(y_test),
    }


def feature_importance(model: object) -> pd.DataFrame:
    values = getattr(model, "feature_importances_", None)
    if values is None:
        return pd.DataFrame(columns=["feature", "importance"])
    names = getattr(model, "feature_names_in_", np.arange(len(values)).astype(str))
    frame = pd.DataFrame({"feature": names, "importance": values})
    return frame.sort_values("importance", ascending=False).reset_index(drop=True)

