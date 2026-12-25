"""Tests verifying preserved model artifacts, metadata, and dataset integrity."""

from __future__ import annotations

import csv
import io
import pickletools

import pytest

from src.config import (
    DATA_PATH,
    EXPECTED_FEATURE_COLUMNS,
    LABEL_ENCODER_PATH,
    MODEL_PATH,
    ONEHOT_ENCODER_PATH,
    SCALER_PATH,
)


def _extract_pickle_strings(path) -> list[str]:
    out = io.StringIO()
    pickletools.dis(path.read_bytes(), out=out)
    strings: list[str] = []
    for line in out.getvalue().splitlines():
        if "BINUNICODE" in line and "'" in line:
            strings.append(line.split("'", 1)[1].rsplit("'", 1)[0])
    return strings


def test_required_artifact_files_exist_and_are_non_empty() -> None:
    for artifact_path in (
        DATA_PATH,
        MODEL_PATH,
        LABEL_ENCODER_PATH,
        ONEHOT_ENCODER_PATH,
        SCALER_PATH,
    ):
        assert artifact_path.is_file(), f"Missing artifact: {artifact_path}"
        assert artifact_path.stat().st_size > 0, f"Empty artifact: {artifact_path}"


def test_dataset_schema_and_row_count() -> None:
    expected_columns = [
        "RowNumber",
        "CustomerId",
        "Surname",
        "CreditScore",
        "Geography",
        "Gender",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
        "EstimatedSalary",
        "Exited",
    ]
    with DATA_PATH.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        assert reader.fieldnames == expected_columns
        rows = list(reader)

    assert len(rows) == 10000
    assert all(row["Exited"] in ("0", "1") for row in rows)


def test_model_h5_is_valid_hdf5_with_expected_architecture() -> None:
    data = MODEL_PATH.read_bytes()
    # HDF5 magic header
    assert data[:8] == b"\x89HDF\r\n\x1a\n"
    assert b"Sequential" in data
    assert b"binary_crossentropy" in data
    assert b"2.15.0" in data


def test_scaler_pickle_metadata_matches_expected_feature_order() -> None:
    strings = _extract_pickle_strings(SCALER_PATH)
    assert "StandardScaler" in strings
    assert "1.6.1" in strings

    present_in_order = [s for s in strings if s in EXPECTED_FEATURE_COLUMNS]
    assert tuple(present_in_order) == EXPECTED_FEATURE_COLUMNS


def test_encoder_pickle_metadata() -> None:
    label_strings = _extract_pickle_strings(LABEL_ENCODER_PATH)
    assert "LabelEncoder" in label_strings
    assert "1.6.1" in label_strings

    geo_strings = _extract_pickle_strings(ONEHOT_ENCODER_PATH)
    assert "OneHotEncoder" in geo_strings
    assert "1.6.1" in geo_strings
    for country in ("France", "Germany", "Spain"):
        assert country in geo_strings


def test_sklearn_artifacts_load_and_transform() -> None:
    pytest.importorskip("sklearn")

    import pickle

    from src.predictor import CustomerInput, build_feature_dataframe

    with LABEL_ENCODER_PATH.open("rb") as file:
        label_encoder = pickle.load(file)
    with ONEHOT_ENCODER_PATH.open("rb") as file:
        onehot_encoder = pickle.load(file)
    with SCALER_PATH.open("rb") as file:
        scaler = pickle.load(file)

    customer = CustomerInput(
        credit_score=600,
        geography="France",
        gender="Male",
        age=40,
        tenure=3,
        balance=60000.0,
        num_of_products=2,
        has_cr_card=1,
        is_active_member=1,
        estimated_salary=50000.0,
    )
    features = build_feature_dataframe(customer, label_encoder, onehot_encoder)
    assert tuple(features.columns) == EXPECTED_FEATURE_COLUMNS
    assert tuple(scaler.feature_names_in_) == EXPECTED_FEATURE_COLUMNS

    scaled = scaler.transform(features)
    assert scaled.shape == (1, len(EXPECTED_FEATURE_COLUMNS))


def test_full_model_inference_end_to_end() -> None:
    pytest.importorskip("tensorflow")
    pytest.importorskip("sklearn")

    from src.predictor import CustomerInput, load_artifacts, predict_churn

    artifacts = load_artifacts()
    customer = CustomerInput(
        credit_score=600,
        geography="France",
        gender="Male",
        age=40,
        tenure=3,
        balance=60000.0,
        num_of_products=2,
        has_cr_card=1,
        is_active_member=1,
        estimated_salary=50000.0,
    )
    result = predict_churn(customer, artifacts)
    assert 0.0 <= result.probability <= 1.0
    assert isinstance(result.is_likely_to_churn, bool)
    assert result.threshold == 0.5
