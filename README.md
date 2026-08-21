# Production ML Fraud Detection System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-blue.svg?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.13" />
  <img src="https://img.shields.io/badge/FastAPI-0.141+-009688.svg?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/ONNX_Runtime-1.29+-00599C.svg?style=for-the-badge&logo=onnx&logoColor=white" alt="ONNX Runtime" />
  <img src="https://img.shields.io/badge/Scikit--Learn-1.9+-F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="Scikit-Learn" />
  <img src="https://img.shields.io/badge/XGBoost-3.4+-229954.svg?style=for-the-badge" alt="XGBoost" />
  <img src="https://img.shields.io/badge/MLflow-3.15+-0194E2.svg?style=for-the-badge&logo=mlflow&logoColor=white" alt="MLflow" />
  <img src="https://img.shields.io/badge/Docker-Containerized-2496ED.svg?style=for-the-badge&logo=docker&logoColor=white" alt="Docker" />
  <img src="https://img.shields.io/badge/Code_Style-Ruff-D7FF00.svg?style=for-the-badge&logo=ruff&logoColor=black" alt="Ruff" />
  <img src="https://img.shields.io/badge/CI-GitHub_Actions-2088FF.svg?style=for-the-badge&logo=githubactions&logoColor=white" alt="GitHub Actions" />
  <img src="https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge" alt="License" />
</p>

An end-to-end, production-grade Machine Learning and MLOps ecosystem designed for real-time Credit Card Fraud Detection. This repository demonstrates standard-setting practices across data validation, leakage prevention, policy-driven model selection, ONNX runtime optimization, cloud object storage persistence, FastAPI serving, automated testing, and CI/CD containerization.

> 💡 **Purpose**: Built as an enterprise-grade portfolio system to showcase how to engineer, optimize, test, and deploy production ML models from raw transactional data to ultra-low latency containerized REST APIs.

---

## ⚡ Quick Start (Run in 2 Minutes)

Clone the repository, setup dependencies via `uv`, execute the automated pipeline, and launch the API server:

```bash
# 1. Clone the repository
git clone https://github.com/Youssefx64/fraud-detection-mlops
cd fraud-detection-mlops

# 2. Sync dependencies using uv
uv sync
source .venv/bin/activate

# 3. Execute the complete End-to-End MLOps Pipeline
uv run python -m fraud_detection_mlops.training.pipeline

# 4. Start the FastAPI Prediction Server
uv run uvicorn fraud_detection_mlops.api.main:app --host 0.0.0.0 --port 8000 --reload
```

- **Interactive API Documentation (Swagger)**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **Service Health Check**: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

### Test a Real-time Prediction via cURL

```bash
curl -X 'POST' \
  'http://127.0.0.1:8000/predict' \
  -H 'Content-Type: application/json' \
  -d '{
    "V1": 0.1, "V2": -0.2, "V3": 0.3, "V4": -0.1, "V5": 0.2,
    "V6": -0.3, "V7": 0.1, "V8": 0.05, "V9": -0.2, "V10": 0.15,
    "V11": -0.1, "V12": 0.2, "V13": -0.15, "V14": 0.1, "V15": -0.05,
    "V16": 0.2, "V17": -0.1, "V18": 0.05, "V19": -0.2, "V20": 0.1,
    "V21": -0.15, "V22": 0.2, "V23": -0.1, "V24": 0.05, "V25": -0.2,
    "V26": 0.1, "V27": -0.15, "V28": 0.2,
    "Amount": 12000.0
  }'
```

**Response**:
```json
{
  "prediction": 0,
  "probability": 0.0234
}
```

---

## 🏗️ System Architecture & Workflow

```mermaid
flowchart TD

    subgraph Data_Layer ["1. Data Pipeline & Quality Control"]
        A["Kaggle Raw Dataset (creditcard_2023.csv)"] --> B["Data Ingestion (ingestion.py)"]
        B --> C["Pandera Schema Validation (validation.py)"]
        C --> D["Data Quality & Leakage Audit (quality.py, leakage.py)"]
        D --> E["Stratified Split 70/10/20 (split.py)"]
    end

    subgraph Training_Layer ["2. Machine Learning & Model Selection"]
        E --> F["Feature Preprocessing - ColumnTransformer (preprocessing.py)"]
        F --> G["Candidate Models: LogReg, Random Forest, XGBoost (train.py)"]
        G --> H["5-Fold Stratified Cross Validation (cross_validation.py)"]
        H --> I["Policy Quality Gates & Candidate Ranking (model_selection.py)"]
        I --> J["Retrain Winner on Train+Val Dataset (final_evaluation.py)"]
        J --> K["Evaluate Once on Untouched Test Set (evaluate.py)"]
    end

    subgraph Optimization_Layer ["3. Optimization, Serialization & Cloud Storage"]
        K --> L["Joblib Model Persistence (.joblib)"]
        L --> M["ONNX Model Conversion via skl2onnx (.onnx)"]
        M --> N["ONNX Validation: 100% Equivalence Test (onnx_validator.py)"]
        N --> O["Cloud Object Storage Upload: iDrive E2 / S3 (object_storage.py)"]
        K --> P["MLflow Run Tracking & Model Registry (tracking.py)"]
    end

    subgraph Serving_Layer ["4. Inference Serving, Testing & CI/CD"]
        M --> Q["FastAPI Service - ONNX Runtime CPU Session (main.py)"]
        P --> Q
        Q --> R["Pytest Unit & API Schema Tests (tests/unit/)"]
        Q --> S["Docker Containerization (Dockerfile)"]
        R --> T["GitHub Actions CI Pipeline (.github/workflows/ci.yml)"]
    end
```

---

## 🚀 Key System Features

- **Config-Driven Architecture**: All parameters, split ratios, MLflow URIs, and policy thresholds are centralized in `configs/config.yaml` and loaded via `config.py` with automatic `.env` resolution (`python-dotenv`).
- **Data Ingestion & Strict Validation**: Pandera DataFrame schemas enforce strict column data types (`V1..V28`, `Amount`, `Class`, `id`) and non-negative transaction limits.
- **Diagnostic Leakage Auditing**: Proactively audits synthetic ID/target correlation (`~0.864`) and duplicate feature vector conflicts.
- **Strict Data Leakage Prevention**: Preprocessors (`ColumnTransformer`) are fitted strictly on `Train` splits.
- **Multi-Model Evaluation & 5-Fold Stratified CV**: Evaluates Logistic Regression, Random Forest, and XGBoost using Stratified K-Fold CV.
- **Policy Quality Gates**: Enforces `min_precision >= 0.95` and `min_recall >= 0.99`, dynamically selecting the winner based on mean `PR-AUC`.
- **Final Model Retraining**: Retrains the winning candidate on combined `Train + Validation` data before single-pass evaluation on untouched `Test` data.
- **ONNX Inference Optimization**: Converts Scikit-learn pipelines into ONNX format (`skl2onnx`) for ultra-low latency execution via `onnxruntime`.
- **ONNX Equivalence Validation**: Verifies **100% prediction agreement** between Joblib and ONNX models on test data.
- **Cloud Object Storage Integration**: Uploads ONNX artifacts to iDrive E2 / S3-compatible cloud storage with fault-tolerant fallback handling.
- **MLflow Tracking & Model Registry**: Tracks parameters, metrics, and logs models to an SQLite backend (`mlflow.db`) with `skops` format.
- **FastAPI Real-time API**: Exposes `/health` and `/predict` endpoints using lightweight ONNX Runtime execution sessions.
- **Automated Unit Testing & Linting**: Pytest suite covering API endpoints, quality gates, and data checks, formatted and linted with `Ruff`.
- **GitHub Actions CI & Docker**: Automated CI workflow (`ci.yml`) and reproducible `python:3.13-slim` Docker containerization using `uv`.

---

## 🧰 Tech Stack

### Machine Learning & Optimization
- **Python**: `3.13`
- **Data Engineering**: `Pandas`, `NumPy`
- **Validation**: `Pandera`
- **Machine Learning**: `Scikit-Learn`, `XGBoost`
- **Serialization**: `Joblib`, `skops`
- **Inference Acceleration**: `ONNX`, `skl2onnx`, `onnxruntime`

### MLOps & Infrastructure
- **Experiment Tracking**: `MLflow` (SQLite backend: `mlflow.db`)
- **Model Registry**: `MLflow Model Registry`
- **Cloud Storage**: `Boto3` (iDrive E2 / S3-compatible Object Storage)
- **Environment Management**: `uv` (`pyproject.toml`, `uv.lock`), `python-dotenv`

### API & Containerization
- **Web Framework**: `FastAPI`
- **ASGI Server**: `Uvicorn`
- **Schema Validation**: `Pydantic v2`
- **Containerization**: `Docker` (`python:3.13-slim`)

### Testing & Code Quality
- **Unit Testing**: `Pytest`, `HTTPX`, `FastAPI TestClient`
- **Linter & Formatter**: `Ruff`
- **CI/CD Pipeline**: `GitHub Actions` (`.github/workflows/ci.yml`)

---

## 📊 Dataset & Kaggle Source

This project uses the official **[Credit Card Fraud Detection Dataset 2023](https://www.kaggle.com/datasets/nelgiriyewithana/credit-card-fraud-detection-dataset-2023)** available on Kaggle.

### Dataset Overview

| Characteristic | Value | Notes |
|---|---|---|
| **Dataset Source** | [Kaggle Dataset Link](https://www.kaggle.com/datasets/nelgiriyewithana/credit-card-fraud-detection-dataset-2023) | Credit Card Fraud Detection Dataset 2023 |
| **Total Transactions** | `568,630` | Labeled financial records |
| **PCA Features** | `V1` → `V28` | Anonymized numerical principal components |
| **Transaction Amount** | `Amount` | Scaled via `StandardScaler` |
| **Target Label** | `Class` | `0` (Legitimate) / `1` (Fraudulent) |
| **Class Distribution** | `50% / 50%` | Perfectly balanced (284,315 each) |
| **Identifier Column** | `id` | Explicitly dropped to prevent target leakage |

### Dataset Audit & Feature Handling

```text
id      → Excluded from feature matrix (High synthetic ordering correlation ~0.864)
Class   → Target Label (Binary Classification)
Amount  → Scaled via StandardScaler
V1-V28  → Passed through unchanged (Already standardized PCA components)
```

The raw dataset is stored under `data/raw/creditcard_2023.csv` and is kept strictly separate from processed data splits (`data/processed/`).

---

## 📂 Project Architecture & Structure

```text
fraud-detection-mlops/
│
├── .github/
│   └── workflows/
│       └── ci.yml                     # GitHub Actions CI Workflow
│
├── configs/
│   └── config.yaml                    # Centralized YAML project settings
│
├── data/
│   ├── raw/
│   │   └── creditcard_2023.csv        # Raw Kaggle Dataset
│   └── processed/
│       ├── train.csv                  # 70% Stratified Training set
│       ├── validation.csv             # 10% Stratified Validation set
│       └── test.csv                   # 20% Untouched Test set
│
├── models/
│   ├── fraud_detection_model.joblib   # Scikit-learn fitted pipeline
│   └── fraud_detection_model.onnx     # Optimized ONNX model artifact
│
├── scripts/
│   ├── benchmark_onnx.py              # ONNX vs Joblib latency benchmark
│   ├── test_object_storage.py         # S3 / iDrive E2 connection test
│   └── upload_model.py                # Standalone ONNX cloud upload script
│
├── src/
│   └── fraud_detection_mlops/
│       ├── __init__.py
│       ├── config.py                  # Centralized config & .env loader
│       ├── logger.py                  # Structured logging module
│       │
│       ├── api/                       # Inference REST Service
│       │   ├── __init__.py
│       │   ├── main.py                # FastAPI endpoints (ONNX Runtime)
│       │   └── schemas.py             # Pydantic request/response schemas
│       │
│       ├── data/                      # Data Ingestion & Auditing
│       │   ├── ingestion.py           # Raw dataset loader
│       │   ├── leakage.py             # Target leakage diagnostic audit
│       │   ├── profiling.py           # Dataset profiling report generator
│       │   ├── quality.py             # Completeness & domain checks
│       │   ├── split.py               # Reproducible stratified splitter
│       │   └── validation.py          # Pandera schema validator
│       │
│       ├── features/                  # Feature Engineering
│       │   └── preprocessing.py       # ColumnTransformer preprocessor
│       │
│       ├── model_conversion/          # ONNX Optimization
│       │   ├── __init__.py
│       │   ├── onnx_converter.py      # skl2onnx conversion utility
│       │   └── onnx_validator.py      # 100% Prediction agreement tester
│       │
│       ├── storage/                   # Cloud Storage Integration
│       │   ├── __init__.py
│       │   └── object_storage.py      # iDrive E2 / S3 Boto3 uploader
│       │
│       └── training/                  # Model Training & MLOps Pipeline
│           ├── cross_validation.py    # Stratified K-Fold CV evaluator
│           ├── cv_pipeline.py         # Multi-candidate CV runner
│           ├── evaluate.py            # Precision, Recall, PR-AUC metrics
│           ├── final_evaluation.py    # Final retraining & test evaluator
│           ├── model_selection.py     # Quality gates & dynamic ranking
│           ├── pipeline.py            # Orchestrated end-to-end entrypoint
│           ├── tracking.py            # MLflow logging & Registry manager
│           └── train.py               # Scikit-learn & XGBoost pipelines
│
├── tests/                             # Unit Test Suite
│   └── unit/
│       ├── test_api.py                # FastAPI endpoint tests
│       └── test_pipeline.py           # Quality gate & data check tests
│
├── .dockerignore
├── .env
├── .env.example                       # S3 credentials template
├── .gitignore
├── Dockerfile                         # Production Dockerfile
├── LICENSE
├── README.md
├── pyproject.toml                     # Project dependencies & tool configs
└── uv.lock                            # Deterministic dependency lock file
```

---

## 📈 Model Performance & Candidate Comparison

### 5-Fold Stratified Cross-Validation Benchmark

Candidate models are cross-validated on training data using 5-Fold Stratified K-Fold CV:

| Candidate Model | Precision (Mean) | Recall (Mean) | F1 Score (Mean) | ROC-AUC (Mean) | PR-AUC (Mean) | Quality Gate Status |
|---|---:|---:|---:|---:|---:|:---:|
| **Logistic Regression** | 0.9777 | 0.9518 | 0.9646 | 0.9936 | 0.9946 | ❌ Failed Recall Gate |
| **XGBoost** | 0.9989 | 1.0000 | 0.9995 | 1.0000 | 0.9999 | ✅ Passed Quality Gates |
| **Random Forest** ⭐ | **0.9997** | **1.0000** | **0.9999** | **1.0000** | **0.999997** | 🏆 **WINNER** |

### Policy Quality Gates

Model selection uses automated quality policy criteria (`model_selection.py`):

```text
Minimum Precision : >= 0.95
Minimum Recall    : >= 0.99
Primary Metric    : PR-AUC (Mean)
Winner Selected   : Random Forest
```

### Final Test Set Evaluation

The winning **Random Forest** model was retrained on combined `Train + Validation` data (`454,904` rows) and evaluated once on the untouched `Test` set (`113,726` rows):

```text
Precision: 0.9997
Recall:    1.0000
F1 Score:  0.9998
ROC-AUC:   1.0000
PR-AUC:    1.0000
```

#### Final Test Confusion Matrix

```text
                  Predicted Legitimate (0)    Predicted Fraud (1)
Actual Legitimate (0)      56,840                    23
Actual Fraud (1)                0                56,863
```

---

## ⚡ ONNX Model Conversion & Equivalence Validation

To optimize production latency, the model is converted from Scikit-Learn Joblib format to ONNX:

1. **Conversion**: `onnx_converter.py` uses `skl2onnx` to export named float feature inputs (`V1..V28`, `Amount`).
2. **Equivalence Validation**: `onnx_validator.py` compares Joblib predictions against ONNX predictions on 100,000+ test samples.
3. **Validation Result**: **100% Prediction Agreement (`label_agreement = 1.0`)**.

---

## ☁️ Cloud Object Storage Integration

Model artifacts are stored in cloud object storage via `storage/object_storage.py`:

- **Storage Provider**: iDrive E2 (S3-compatible Object Storage via `boto3`).
- **Target Key**: `models/fraud_detection_model.onnx`.
- **Fault-Tolerant Design**: Upload operations are wrapped in graceful exception handlers. If environment credentials (`.env`) are missing, the pipeline logs a warning and proceeds without breaking local execution.

---

## 📚 Experiment Tracking & MLflow Registry

- **MLflow Tracking**: Logs hyperparameters, metrics (Precision, Recall, F1, ROC-AUC, PR-AUC), and model artifacts to a local SQLite database (`mlflow.db`).
- **Model Registry**: Automatically registers approved models under registered name `fraud_detection_model` using explicit `run_id` references.

---

## 🌐 FastAPI Inference API & OpenAPI Schemas

The inference API loads the ONNX model into an `onnxruntime` CPU session at startup.

### Endpoints

| Method | Endpoint | Description |
|:---:|---|---|
| `GET` | `/` | Root service identification message |
| `GET` | `/health` | Health check & model metadata |
| `POST` | `/predict` | Real-time fraud prediction endpoint |

### Pydantic Request Schema (`FraudPredictionRequest`)

```python
class FraudPredictionRequest(BaseModel):
    V1: float
    V2: float
    # ... V3 through V28
    V28: float
    Amount: float = Field(ge=0, description="Transaction amount")
```

### Pydantic Response Schema (`FraudPredictionResponse`)

```python
class FraudPredictionResponse(BaseModel):
    prediction: int    # 0 = Legitimate, 1 = Fraudulent
    probability: float # Class 1 probability score
```

---

## 🧪 Testing & Code Quality

### Running Tests

Execute unit tests covering API schemas, endpoints, quality gates, and data checks:

```bash
uv run pytest -v
```

### Running Linting & Code Formatting

Enforce PEP 8 standards and code hygiene via `Ruff`:

```bash
# Check linter errors
uvx ruff check .

# Check code formatting
uvx ruff format --check .
```

### Continuous Integration (GitHub Actions)

The `.github/workflows/ci.yml` pipeline triggers on push and pull request events to `main` and `develop`:

1. Checks out repository.
2. Sets up Python 3.13 and installs `uv`.
3. Installs dependencies from `uv.lock`.
4. Runs `ruff check` and `ruff format --check`.
5. Runs unit tests via `pytest`.

---

## 🐳 Docker Deployment

Package and run the containerized FastAPI service:

```bash
# Build the Docker image
docker build -t fraud-detection-api .

# Run the containerized service
docker run --rm -p 8000:8000 fraud-detection-api
```

Service will be active at [http://localhost:8000](http://localhost:8000).

---

## 🔐 Environment Variables

Local configuration secrets are managed via `.env`. A template is provided in `.env.example`:

```env
IDRIVE_ENDPOINT_URL=https://s3.us-west-2.idrivee2.com
IDRIVE_REGION=us-west-2
IDRIVE_BUCKET=fraud-detection-mlops

AWS_ACCESS_KEY_ID=your_access_key
AWS_SECRET_ACCESS_KEY=your_secret_key
```

*Note: Environment variables are loaded automatically at runtime via `python-dotenv` in `config.py`.*

---

## 🧱 Current MLOps System Architecture Map

```text
               DATA LAYER
                   │
                   ▼
       Raw Kaggle Dataset CSV
                   │
                   ▼
       Pandera Schema Validation
                   │
                   ▼
         Data Quality & Leakage Audit
                   │
                   ▼
         Stratified 70/10/20 Split
                   │
                   ▼
         Feature Preprocessing
                   │
                   ▼
              MODEL LAYER
                   │
        ┌──────────┴──────────┐
        │ Candidate Models    │
        │ LogisticRegression  │
        │ Random Forest       │
        │ XGBoost             │
        └──────────┬──────────┘
                   │
                   ▼
        5-Fold Stratified CV
                   │
                   ▼
       Policy Quality Gates & Ranking
                   │
                   ▼
        Retrain Train+Val & Test Eval
                   │
                   ▼
           OPTIMIZATION LAYER
                   │
        ┌──────────┼──────────┐
        ▼          ▼          ▼
     Joblib     ONNX       MLflow
    Artifact  Converter   Registry
                   │
                   ▼
            ONNX Validator
                   │
                   ▼
         Cloud Object Storage (S3)
                   │
                   ▼
             SERVING LAYER
                   │
                   ▼
      FastAPI Service (ONNX Runtime)
                   │
                   ▼
          Docker Containerization
                   │
                   ▼
          GitHub Actions CI
```

---

## 📌 Important Dataset Limitation Notice

The dataset used in this project produces unusually high model performance metrics (ROC-AUC ~ 1.0). During data auditing, the raw `id` column was found to correlate strongly (`~0.864`) with the target class. Although `id` is explicitly dropped from features, the synthetic balance and high separability in the Kaggle 2023 dataset mean these metrics reflect dataset-specific traits. In real-world production, additional temporal splitting, cost-sensitive thresholds, and drift monitoring are required.

---

## 📜 License

This project is licensed under the terms of the MIT License included in this repository.

---

## 👨‍💻 Author Profile

<table align="center">
  <tr>
    <td align="center">
      <img src="https://github.com/Youssefx64.png" width="120px;" alt="Youssef Taha"/><br />
      <b>Youssef Taha</b><br />
      <sub>AI Engineer | Machine Learning | MLOps</sub><br />
      <a href="https://github.com/Youssefx64">GitHub Profile</a>
    </td>
  </tr>
</table>

*Built as an enterprise-grade MLOps portfolio project demonstrating reproducible ML pipelines, ONNX acceleration, cloud artifact persistence, containerization, and production REST API serving.*