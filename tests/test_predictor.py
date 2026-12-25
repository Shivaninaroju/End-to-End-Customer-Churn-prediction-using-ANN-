"""Unit tests for input validation, preprocessing, feature ordering, and prediction logic."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import EXPECTED_FEATURE_COLUMNS
from src.predictor import (
    ChurnArtifacts,
    CustomerInput,
    build_feature_dataframe,
    load_artifacts,
    predict_churn,
    predict_churn_probability,
)


class FakeLabelEncoder:
    def __init__(self) -> None:
        self.classes_ = np.array(["Female", "Male"])
        self._mapping = {"Female": 0, "Male": 1}

    def transform(self, values: list[str]) -> np.ndarray:
        return np.array([self._mapping[v] for v in values])


class FakeOneHotEncoder:
    def __init__(self) -> None:
        self.categories_ = [np.array(["France", "Germany", "Spain"])]
        self.received_input: object = None

    def get_feature_names_out(self, input_features: list[str]) -> np.ndarray:
        prefix = input_features[0]
        return np.array([f"{prefix}_{cat}" for cat in self.categories_[0]])

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        self.received_input = df
        if not isinstance(df, pd.DataFrame) or list(df.columns) != ["Geography"]:
            raise AssertionError("Expected DataFrame with column ['Geography'].")
        value = df["Geography"].iloc[0]
        return np.array([[1.0 if value == cat else 0.0 for cat in self.categories_[0]]])


class FakeScaler:
    def __init__(self) -> None:
        self.received_columns: tuple[str, ...] | None = None

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        self.received_columns = tuple(df.columns)
        return df.to_numpy(dtype=float)


class FakeModel:
    def __init__(self, output_value: float) -> None:
        self._output_value = output_value
        self.received_verbose: int | None = None

    def predict(self, x: np.ndarray, verbose: int = 1) -> np.ndarray:
        self.received_verbose = verbose
        return np.array([[self._output_value]], dtype=np.float32)


def _sample_customer(**overrides) -> CustomerInput:
    base = {
        "credit_score": 650.0,
        "geography": "Germany",
        "gender": "Female",
        "age": 42,
        "tenure": 5,
        "balance": 125000.0,
        "num_of_products": 1,
        "has_cr_card": 1,
        "is_active_member": 0,
        "estimated_salary": 95000.0,
    }
    base.update(overrides)
    return CustomerInput(**base)


def test_build_feature_dataframe_preserves_exact_column_order() -> None:
    label_encoder = FakeLabelEncoder()
    onehot_encoder = FakeOneHotEncoder()
    customer = _sample_customer(geography="Germany", gender="Female")

    df = build_feature_dataframe(customer, label_encoder, onehot_encoder)

    assert isinstance(onehot_encoder.received_input, pd.DataFrame)
    assert list(onehot_encoder.received_input.columns) == ["Geography"]
    assert tuple(df.columns) == EXPECTED_FEATURE_COLUMNS
    assert df.shape == (1, 12)
    assert df.loc[0, "Gender"] == 0
    assert df.loc[0, "Geography_France"] == 0.0
    assert df.loc[0, "Geography_Germany"] == 1.0
    assert df.loc[0, "Geography_Spain"] == 0.0


def test_build_feature_dataframe_raises_when_expected_column_missing() -> None:
    label_encoder = FakeLabelEncoder()
    onehot_encoder = FakeOneHotEncoder()
    customer = _sample_customer()

    with pytest.raises(ValueError, match="Missing expected feature columns"):
        build_feature_dataframe(
            customer,
            label_encoder,
            onehot_encoder,
            expected_columns=("CreditScore", "NonExistentColumn"),
        )


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"credit_score": 100}, "credit_score"),
        ({"age": 12}, "age"),
        ({"tenure": 15}, "tenure"),
        ({"balance": -1.0}, "balance"),
        ({"num_of_products": 0}, "num_of_products"),
        ({"has_cr_card": 2}, "has_cr_card"),
        ({"is_active_member": -1}, "is_active_member"),
        ({"estimated_salary": -50.0}, "estimated_salary"),
        ({"geography": ""}, "geography"),
        ({"gender": ""}, "gender"),
    ],
)
def test_customer_input_validation_rejects_invalid_values(overrides: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _sample_customer(**overrides).validate()


def test_predict_churn_returns_structured_result_and_uses_verbose_zero() -> None:
    scaler = FakeScaler()
    model = FakeModel(output_value=0.73)
    artifacts = ChurnArtifacts(
        model=model,
        label_encoder_gender=FakeLabelEncoder(),
        onehot_encoder_geo=FakeOneHotEncoder(),
        scaler=scaler,
    )

    result = predict_churn(_sample_customer(), artifacts, threshold=0.5)

    assert scaler.received_columns == EXPECTED_FEATURE_COLUMNS
    assert model.received_verbose == 0
    assert result.probability == pytest.approx(0.73, abs=1e-6)
    assert result.is_likely_to_churn is True
    assert result.threshold == 0.5


def test_predict_churn_threshold_boundary_is_strict_greater_than() -> None:
    artifacts = ChurnArtifacts(
        model=FakeModel(output_value=0.5),
        label_encoder_gender=FakeLabelEncoder(),
        onehot_encoder_geo=FakeOneHotEncoder(),
        scaler=FakeScaler(),
    )
    result = predict_churn(_sample_customer(), artifacts, threshold=0.5)
    assert result.is_likely_to_churn is False


@pytest.mark.parametrize("bad_output", [-0.1, 1.2, float("nan"), float("inf")])
def test_predict_churn_probability_rejects_invalid_model_output(bad_output: float) -> None:
    artifacts = ChurnArtifacts(
        model=FakeModel(output_value=bad_output),
        label_encoder_gender=FakeLabelEncoder(),
        onehot_encoder_geo=FakeOneHotEncoder(),
        scaler=FakeScaler(),
    )
    with pytest.raises(ValueError, match="invalid probability"):
        predict_churn_probability(_sample_customer(), artifacts)


def test_predict_churn_rejects_invalid_threshold() -> None:
    artifacts = ChurnArtifacts(
        model=FakeModel(output_value=0.3),
        label_encoder_gender=FakeLabelEncoder(),
        onehot_encoder_geo=FakeOneHotEncoder(),
        scaler=FakeScaler(),
    )
    with pytest.raises(ValueError, match="threshold"):
        predict_churn(_sample_customer(), artifacts, threshold=1.5)


def test_load_artifacts_raises_clear_error_for_missing_model(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Required model file not found"):
        load_artifacts(model_path=tmp_path / "does_not_exist.h5")
