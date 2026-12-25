"""Preprocessing and inference helpers for the Customer Churn ANN model."""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    AGE_MAX,
    AGE_MIN,
    BALANCE_MIN,
    CHURN_THRESHOLD,
    CREDIT_SCORE_MAX,
    CREDIT_SCORE_MIN,
    EXPECTED_FEATURE_COLUMNS,
    LABEL_ENCODER_PATH,
    MODEL_PATH,
    ONEHOT_ENCODER_PATH,
    PRODUCTS_MAX,
    PRODUCTS_MIN,
    SALARY_MIN,
    SCALER_PATH,
    TENURE_MAX,
    TENURE_MIN,
)


@dataclass(frozen=True)
class CustomerInput:
    """Validated customer attributes matching the churn dataset schema."""

    credit_score: float
    geography: str
    gender: str
    age: int
    tenure: int
    balance: float
    num_of_products: int
    has_cr_card: int
    is_active_member: int
    estimated_salary: float

    def validate(self) -> None:
        """Raise ValueError if any input attribute is outside expected bounds."""
        if not (CREDIT_SCORE_MIN <= self.credit_score <= CREDIT_SCORE_MAX):
            raise ValueError(
                f"credit_score must be between {CREDIT_SCORE_MIN} and {CREDIT_SCORE_MAX}."
            )
        if not (AGE_MIN <= self.age <= AGE_MAX):
            raise ValueError(f"age must be between {AGE_MIN} and {AGE_MAX}.")
        if not (TENURE_MIN <= self.tenure <= TENURE_MAX):
            raise ValueError(f"tenure must be between {TENURE_MIN} and {TENURE_MAX}.")
        if self.balance < BALANCE_MIN:
            raise ValueError(f"balance must be >= {BALANCE_MIN}.")
        if not (PRODUCTS_MIN <= self.num_of_products <= PRODUCTS_MAX):
            raise ValueError(
                f"num_of_products must be between {PRODUCTS_MIN} and {PRODUCTS_MAX}."
            )
        if self.has_cr_card not in (0, 1):
            raise ValueError("has_cr_card must be 0 or 1.")
        if self.is_active_member not in (0, 1):
            raise ValueError("is_active_member must be 0 or 1.")
        if self.estimated_salary < SALARY_MIN:
            raise ValueError(f"estimated_salary must be >= {SALARY_MIN}.")
        if not self.geography:
            raise ValueError("geography must be a non-empty string.")
        if not self.gender:
            raise ValueError("gender must be a non-empty string.")


@dataclass(frozen=True)
class ChurnArtifacts:
    """Container for the loaded Keras model and scikit-learn preprocessors."""

    model: Any
    label_encoder_gender: Any
    onehot_encoder_geo: Any
    scaler: Any


@dataclass(frozen=True)
class PredictionResult:
    """Structured output returned by churn prediction."""

    probability: float
    is_likely_to_churn: bool
    threshold: float


def _load_pickle(path: Path) -> Any:
    """Load a pickled preprocessing artifact from disk."""
    if not path.is_file():
        raise FileNotFoundError(f"Required artifact not found: {path}")
    with path.open("rb") as file:
        return pickle.load(file)


def load_artifacts(
    model_path: Path = MODEL_PATH,
    label_encoder_path: Path = LABEL_ENCODER_PATH,
    onehot_encoder_path: Path = ONEHOT_ENCODER_PATH,
    scaler_path: Path = SCALER_PATH,
) -> ChurnArtifacts:
    """Load the preserved Keras model, encoders, and feature scaler."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Required model file not found: {model_path}")

    # Lazy import keeps pure preprocessing code and unit tests lightweight.
    import tensorflow as tf

    model = tf.keras.models.load_model(model_path)
    label_encoder_gender = _load_pickle(label_encoder_path)
    onehot_encoder_geo = _load_pickle(onehot_encoder_path)
    scaler = _load_pickle(scaler_path)

    return ChurnArtifacts(
        model=model,
        label_encoder_gender=label_encoder_gender,
        onehot_encoder_geo=onehot_encoder_geo,
        scaler=scaler,
    )


def build_feature_dataframe(
    customer: CustomerInput,
    label_encoder_gender: Any,
    onehot_encoder_geo: Any,
    expected_columns: tuple[str, ...] = EXPECTED_FEATURE_COLUMNS,
) -> pd.DataFrame:
    """Encode customer inputs into a single-row DataFrame in scaler feature order."""
    customer.validate()

    encoded_gender = int(label_encoder_gender.transform([customer.gender])[0])

    # Pass a DataFrame with column name 'Geography' to avoid sklearn feature-name warnings.
    geo_input = pd.DataFrame({"Geography": [customer.geography]})
    geo_encoded = onehot_encoder_geo.transform(geo_input)
    if hasattr(geo_encoded, "toarray"):
        geo_encoded = geo_encoded.toarray()

    geo_columns = list(onehot_encoder_geo.get_feature_names_out(["Geography"]))
    geo_df = pd.DataFrame(geo_encoded, columns=geo_columns)

    base_df = pd.DataFrame(
        {
            "CreditScore": [customer.credit_score],
            "Gender": [encoded_gender],
            "Age": [customer.age],
            "Tenure": [customer.tenure],
            "Balance": [customer.balance],
            "NumOfProducts": [customer.num_of_products],
            "HasCrCard": [customer.has_cr_card],
            "IsActiveMember": [customer.is_active_member],
            "EstimatedSalary": [customer.estimated_salary],
        }
    )

    features = pd.concat([base_df.reset_index(drop=True), geo_df.reset_index(drop=True)], axis=1)

    missing_columns = [col for col in expected_columns if col not in features.columns]
    if missing_columns:
        raise ValueError(f"Missing expected feature columns: {missing_columns}")

    return features.loc[:, list(expected_columns)]


def predict_churn_probability(customer: CustomerInput, artifacts: ChurnArtifacts) -> float:
    """Return the predicted probability of churn in the range [0.0, 1.0]."""
    features = build_feature_dataframe(
        customer=customer,
        label_encoder_gender=artifacts.label_encoder_gender,
        onehot_encoder_geo=artifacts.onehot_encoder_geo,
    )
    scaled_features = artifacts.scaler.transform(features)
    raw_prediction = artifacts.model.predict(scaled_features, verbose=0)
    probability = float(raw_prediction[0][0])

    if not math.isfinite(probability) or not (0.0 <= probability <= 1.0):
        raise ValueError(f"Model produced an invalid probability: {probability}")

    return probability


def predict_churn(
    customer: CustomerInput,
    artifacts: ChurnArtifacts,
    threshold: float = CHURN_THRESHOLD,
) -> PredictionResult:
    """Predict churn probability and binary classification for one customer."""
    if not (0.0 <= threshold <= 1.0):
        raise ValueError("threshold must be between 0.0 and 1.0.")

    probability = predict_churn_probability(customer, artifacts)
    return PredictionResult(
        probability=probability,
        is_likely_to_churn=probability > threshold,
        threshold=threshold,
    )
