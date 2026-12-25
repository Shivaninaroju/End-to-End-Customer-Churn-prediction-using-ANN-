"""Streamlit web application for Customer Churn Prediction."""

from __future__ import annotations

import streamlit as st

from src.config import (
    AGE_DEFAULT,
    AGE_MAX,
    AGE_MIN,
    BALANCE_DEFAULT,
    BALANCE_MIN,
    CHURN_THRESHOLD,
    CREDIT_SCORE_DEFAULT,
    CREDIT_SCORE_MAX,
    CREDIT_SCORE_MIN,
    PRODUCTS_DEFAULT,
    PRODUCTS_MAX,
    PRODUCTS_MIN,
    SALARY_DEFAULT,
    SALARY_MIN,
    TENURE_DEFAULT,
    TENURE_MAX,
    TENURE_MIN,
)
from src.predictor import ChurnArtifacts, CustomerInput, load_artifacts, predict_churn


@st.cache_resource
def get_artifacts() -> ChurnArtifacts:
    """Load and cache the trained model, encoders, and scaler once per session."""
    return load_artifacts()


def main() -> None:
    st.set_page_config(
        page_title="Customer Churn Prediction",
        page_icon="📊",
        layout="centered",
    )

    st.title("Customer Churn Prediction")
    st.write(
        "Estimate whether a bank customer is likely to exit based on profile and account details."
    )

    try:
        artifacts = get_artifacts()
    except FileNotFoundError as exc:
        st.error(f"Missing required model file: {exc}")
        st.stop()
    except Exception as exc:  # pragma: no cover - defensive UI guard
        st.error(f"Failed to load model artifacts: {exc}")
        st.info(
            "Verify that your virtual environment uses Python 3.11 and the compatible "
            "versions listed in requirements.txt."
        )
        st.stop()

    geography_options = list(artifacts.onehot_encoder_geo.categories_[0])
    gender_options = list(artifacts.label_encoder_gender.classes_)

    with st.form("churn_prediction_form"):
        st.subheader("Customer Details")
        col1, col2 = st.columns(2)

        with col1:
            geography = st.selectbox("Geography", geography_options)
            gender = st.selectbox("Gender", gender_options)
            age = st.slider("Age", min_value=AGE_MIN, max_value=AGE_MAX, value=AGE_DEFAULT)
            credit_score = st.number_input(
                "Credit Score",
                min_value=CREDIT_SCORE_MIN,
                max_value=CREDIT_SCORE_MAX,
                value=CREDIT_SCORE_DEFAULT,
                step=1,
            )
            tenure = st.slider(
                "Tenure (Years)",
                min_value=TENURE_MIN,
                max_value=TENURE_MAX,
                value=TENURE_DEFAULT,
            )

        with col2:
            balance = st.number_input(
                "Account Balance",
                min_value=BALANCE_MIN,
                value=BALANCE_DEFAULT,
                step=500.0,
                format="%.2f",
            )
            estimated_salary = st.number_input(
                "Estimated Salary",
                min_value=SALARY_MIN,
                value=SALARY_DEFAULT,
                step=500.0,
                format="%.2f",
            )
            num_of_products = st.slider(
                "Number of Products",
                min_value=PRODUCTS_MIN,
                max_value=PRODUCTS_MAX,
                value=PRODUCTS_DEFAULT,
            )
            has_cr_card_label = st.selectbox("Has Credit Card", ["Yes", "No"])
            is_active_label = st.selectbox("Is Active Member", ["Yes", "No"])

        submitted = st.form_submit_button("Predict Churn Risk", use_container_width=True)

    if submitted:
        customer = CustomerInput(
            credit_score=float(credit_score),
            geography=geography,
            gender=gender,
            age=int(age),
            tenure=int(tenure),
            balance=float(balance),
            num_of_products=int(num_of_products),
            has_cr_card=1 if has_cr_card_label == "Yes" else 0,
            is_active_member=1 if is_active_label == "Yes" else 0,
            estimated_salary=float(estimated_salary),
        )

        with st.spinner("Running prediction..."):
            result = predict_churn(customer, artifacts, threshold=CHURN_THRESHOLD)

        st.subheader("Prediction Result")
        st.metric("Churn Probability", f"{result.probability:.2%}")
        st.progress(min(max(result.probability, 0.0), 1.0))

        if result.is_likely_to_churn:
            st.warning("The customer is likely to churn.")
        else:
            st.success("The customer is not likely to churn.")

        st.caption(
            f"Classification threshold: {result.threshold:.2f} "
            f"(raw probability: {result.probability:.4f})."
        )

    st.divider()
    st.caption(
        "Note: Predictions are generated from a historical dataset for educational and "
        "decision-support purposes only."
    )


if __name__ == "__main__":
    main()
