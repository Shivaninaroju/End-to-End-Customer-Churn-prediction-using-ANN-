# Customer Churn Prediction using ANN

A clean, modular Streamlit web application that predicts whether a bank customer is likely to exit (churn) using a preserved TensorFlow/Keras Artificial Neural Network (`model.h5`) and Scikit-learn preprocessing pipeline (`LabelEncoder`, `OneHotEncoder`, and `StandardScaler`).

---

## Problem Statement

Customer churn (customer attrition) directly impacts banking revenue and retention costs. This project takes 10 customer profile and account attributes, applies the exact preprocessing transforms saved with the trained model, and outputs an estimated churn probability with a binary classification based on a `0.50` threshold.

---

## Dataset Overview

- **File:** `data/Churn_Modelling.csv`
- **Size:** 10,000 rows, 14 columns, **0 missing values**
- **Target column:** `Exited` (`0` = stayed: **7,963 / 79.63%**, `1` = exited: **2,037 / 20.37%**)
- **Dropped identifier columns:** `RowNumber`, `CustomerId`, `Surname`
- **Input features (10 raw -> 12 encoded):**
  - Numerical / binary: `CreditScore`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`, `IsActiveMember`, `EstimatedSalary`
  - Categorical: `Gender` (`LabelEncoder`: `Female` = `0`, `Male` = `1`), `Geography` (`OneHotEncoder`: `Geography_France`, `Geography_Germany`, `Geography_Spain`)
- **Scaling:** `StandardScaler` fit on the training split across all 12 encoded features in the exact order defined in `src/config.py`.

---

## Model Architecture

The preserved model (`models/model.h5`, saved with **TensorFlow/Keras 2.15.0**) uses the Sequential API:

| Layer | Type | Output Shape | Activation | Parameters |
|---|---|---|---|---|
| Input | `InputLayer` | `(None, 12)` | — | 0 |
| Hidden Layer 1 | `Dense` | `(None, 64)` | `relu` | 832 |
| Hidden Layer 2 | `Dense` | `(None, 32)` | `relu` | 2,080 |
| Output Layer | `Dense` | `(None, 1)` | `sigmoid` | 33 |

- **Total trainable parameters:** `2,945`
- **Optimizer:** `Adam` (default learning rate `0.001`)
- **Loss function:** `binary_crossentropy`
- **Metric logged during training:** `accuracy`

> **Evaluation Metrics Note:** No headline accuracy or test score is reported in this README because the dataset is imbalanced (~80% stayed vs. ~20% exited) and the original training notebook used `X_test`/`y_test` directly as `validation_data` for `EarlyStopping`. Before quoting performance benchmarks, evaluate on a properly isolated test split and report precision, recall, F1-score, ROC-AUC, and a confusion matrix.

---

## Project Structure

```text
End-to-End-Customer-Churn-prediction-using-ANN-/
├── .github/
│   └── workflows/
│       └── ci.yml                 # GitHub Actions CI (Ruff lint/format + pytest)
├── .streamlit/
│   └── config.toml                # Streamlit UI theme and browser settings
├── data/
│   └── Churn_Modelling.csv        # Bank customer churn dataset (10,000 rows)
├── models/
│   ├── model.h5                   # Preserved Keras 2.15.0 ANN model
│   ├── label_encoder_gender.pkl   # scikit-learn 1.6.1 LabelEncoder (Gender)
│   ├── onehot_encoder_geo.pkl     # scikit-learn 1.6.1 OneHotEncoder (Geography)
│   └── scaler.pkl                 # scikit-learn 1.6.1 StandardScaler (12 features)
├── notebooks/
│   ├── experiments.ipynb          # Original training & preprocessing notebook
│   ├── prediction.ipynb           # Single-customer inference notebook
│   └── archive/                   # Archived starter notebooks (original flat paths)
│       ├── hyperparametertuningann.ipynb
│       └── salaryregression.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py                  # Paths, feature order, threshold, UI defaults
│   └── predictor.py               # Input validation, encoding, scaling, inference
├── tests/
│   ├── __init__.py
│   ├── test_artifacts.py          # Artifact existence, CSV schema, HDF5/pickle checks
│   └── test_predictor.py          # Unit tests for preprocessing and prediction logic
├── .gitignore                     # Ignores venvs, caches, logs/, backups/
├── app.py                         # Streamlit UI (cached artifact loading + form)
├── LICENSE                        # Existing MIT License (preserved unchanged)
├── pyproject.toml                 # Project metadata, pytest, and Ruff configuration
├── requirements.txt               # Pinned runtime dependencies (Python 3.11)
├── requirements-dev.txt           # Development, notebook, lint, and test dependencies
└── README.md
```

---

## Tech Stack

- **Web App:** Streamlit (`>=1.39.0,<1.41.0`)
- **Deep Learning:** TensorFlow / Keras (`2.15.0`)
- **Preprocessing:** Scikit-learn (`1.6.1`), Pandas (`>=2.1.0,<3.0.0`), NumPy (`>=1.23.5,<2.0.0`)
- **Testing & Quality:** pytest, Ruff, GitHub Actions

---

## Local Setup & Execution (Windows CMD)

### Prerequisites
- **Git** installed and available in `PATH`
- **Python 3.11 (64-bit)** — required for compatibility with `tensorflow==2.15.0` and the preserved `models/model.h5` artifact

### 1. Clone the Repository
```cmd
git clone https://github.com/Shivaninaroju/End-to-End-Customer-Churn-prediction-using-ANN-.git
cd End-to-End-Customer-Churn-prediction-using-ANN-
```

### 2. Create and Activate a Virtual Environment
```cmd
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
```

### 3. Install Dependencies
For running the Streamlit app only:
```cmd
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For notebooks, testing, and linting as well:
```cmd
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

### 4. Run the Streamlit Application
```cmd
streamlit run app.py
```
Open your browser at `http://localhost:8501`, fill in the customer attributes, and click **Predict Churn Risk**.

### 5. Run the Notebooks (Optional)
```cmd
jupyter notebook
```
Open `notebooks/prediction.ipynb` or `notebooks/experiments.ipynb`.
*(Tip: Avoid re-running `model.save(...)` unless you intentionally want to overwrite the preserved model artifact.)*

### 6. Run Tests and Linting
```cmd
pytest -v
ruff check .
ruff format --check .
```
- Unit tests in `tests/test_predictor.py` and static artifact/metadata checks in `tests/test_artifacts.py` run even without TensorFlow installed.
- Full end-to-end scikit-learn and TensorFlow integration tests in `tests/test_artifacts.py` execute automatically when those packages are installed (for example, in the Python 3.11 environment and in GitHub Actions CI).

### 7. Deactivate the Virtual Environment
```cmd
deactivate
```

---

## Live Demo Note

A previously listed Streamlit Community Cloud URL was:
`https://end-to-end-ann-classification-jwixyyg3xw9ozeadksvoto.streamlit.app/`

If this deployment belongs to your Streamlit Cloud account, confirm that its **Main file path** points to `app.py` at the repository root and that its Python version is set to **3.11** after merging.

---

## Known Limitations & Notes

- **Artifact compatibility:** `models/model.h5` uses the legacy Keras 2.15.0 HDF5 format, and `models/*.pkl` were pickled with scikit-learn `1.6.1`. Keep the pinned versions in `requirements.txt` to avoid deserialization failures or `InconsistentVersionWarning`.
- **Archived notebooks:** `notebooks/archive/` preserves two starter notebooks extracted from the original `Dataset/annclassification.zip` archive. They retain their original relative file paths and are excluded from Ruff linting.
- **Educational / decision-support use:** Predictions are based on a historical dataset and should not be used as the sole basis for real-world financial or customer-account decisions.

---

## Contact

Shivani Naroju — `shivaninaroju1@gmail.com`
