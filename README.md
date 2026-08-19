# Production ML Fraud Detection System

An end-to-end Machine Learning and MLOps project for credit card fraud detection, designed with production-oriented practices across data ingestion, validation, preprocessing, model training, experiment tracking, model selection, API serving, testing, and containerization.

The goal of this project is not only to build a high-performing fraud detection model, but to demonstrate how to take an ML model from raw data to a reproducible, testable, containerized production service.

---

## 🚀 Project Overview

This project implements a complete ML workflow for detecting fraudulent credit card transactions.

The system currently includes:

- Data ingestion
- Data profiling and validation
- Config-driven data paths
- Reproducible train/validation/test splitting
- Leakage auditing
- Feature preprocessing
- Multiple ML models
- Cross-validation
- Automated model selection
- Quality gates
- Final test evaluation
- MLflow experiment tracking
- MLflow Model Registry
- Model persistence
- FastAPI inference API
- API testing with Pytest
- Docker containerization
- Dependency management with `uv`

The project is being developed incrementally toward a production-ready MLOps architecture.

---

## 🏗️ System Architecture

```mermaid
flowchart TD

    A[Raw Dataset] --> B[Data Ingestion]
    B --> C[Data Validation & Profiling]
    C --> D[Leakage Audit]

    D --> E[Train / Validation / Test Split]

    E --> F[Feature Preprocessing]

    F --> G[Model Training]

    G --> H[Cross Validation]

    H --> I[Model Selection & Quality Gates]

    I --> J[Validation Evaluation]

    J --> K[Final Test Evaluation]

    K --> L[Approved Model]

    L --> M[Model Persistence]
    L --> N[MLflow Tracking]
    N --> O[MLflow Model Registry]

    M --> P[FastAPI]
    O --> P

    P --> Q[Pytest]
    P --> R[Docker Container]
```

---

## 🧰 Tech Stack

### Machine Learning

- Python 3.13
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Joblib

### MLOps

- MLflow
- MLflow Model Registry
- Cross-validation
- Model selection
- Quality gates
- Reproducible configuration

### API

- FastAPI
- Uvicorn
- Pydantic

### Testing

- Pytest
- HTTPX

### Dev Environment

- `uv`
- Python virtual environment (`.venv`)

### Containerization

- Docker

### Configuration

- YAML

---

## 📂 Project Structure

```text
fraud-detection-mlops/
│
├── .github/
│   └── workflows/
│
├── configs/
│   └── config.yaml
│
├── data/
│   ├── raw/
│   │   └── creditcard_2023.csv
│   │
│   └── processed/
│       ├── train.csv
│       ├── validation.csv
│       └── test.csv
│
├── models/
    └── .gitkeep
│   └── fraud_detection_model.joblib
│
├── notebooks/
│
├── src/
│   └── fraud_detection_mlops/
│       │
│       ├── api/
│       │   ├── __init__.py
│       │   ├── main.py
│       │   └── schemas.py
│       │
│       ├── data/
│       │   ├── ingestion.py
│       │   ├── leakage.py
│       │   ├── split.py
│       │   └── validation.py
│       │
│       ├── features/
│       │   └── preprocessing.py
│       │
│       ├── training/
│       │   ├── train.py
│       │   ├── evaluate.py
│       │   ├── tracking.py
│       │   ├── pipeline.py
│       │   ├── cross_validation.py
│       │   ├── cv_pipeline.py
│       │   ├── model_selection.py
│       │   └── final_evaluation.py
│       │
│       ├── monitoring/
│       │
│       └── __init__.py
│
├── tests/
│   ├── unit/
│   │   └── test_api.py
│   │
│   └── integration/
│
├── .dockerignore
├── .env
├── .env.example
├── .gitignore
├── Dockerfile
├── LICENSE
├── README.md
├── pyproject.toml
└── uv.lock
```

---

# 📊 Dataset

The project uses the **Credit Card Fraud Detection Dataset 2023** from Kaggle.

Dataset characteristics:

- Rows: `568,630`
- Features: `V1` → `V28`
- Transaction amount: `Amount`
- Target: `Class`
- Identifier: `id`
- Classes: `0` and `1`

The dataset is balanced:

```text
Class 0 → 284,315
Class 1 → 284,315

Distribution:
Class 0 → 50%
Class 1 → 50%
```

The raw dataset is stored locally under:

```text
data/raw/
```

The raw dataset is intentionally kept separate from processed data.

---

# 🔍 Data Understanding

Initial analysis revealed:

### Feature Scaling

`V1` through `V28` are already standardized approximately around:

```text
mean ≈ 0
std  ≈ 1
```

Therefore, the project does not unnecessarily scale these features again.

`Amount` is scaled using `StandardScaler`.

### Identifier

The `id` column is excluded from model features.

During data auditing, the identifier showed a very strong relationship with the target. This indicates that the dataset construction contains a strong ordering pattern between `id` and `Class`.

For this reason:

```text
id → dropped
Class → target
V1-V28 → features
Amount → feature
```

The raw `id` column is preserved in the original dataset but never used as a predictive feature.

### Outliers

Several features contain extreme values.

These values are not automatically removed because extreme observations can potentially contain important fraud-related information.

---

# 🔐 Data Leakage Prevention

Data leakage is explicitly considered throughout the project.

The preprocessing strategy follows:

```text
Train
  ↓
Fit preprocessing
  ↓
Transform Train
Transform Validation
Transform Test
```

The validation and test sets are never used to fit preprocessing components.

The project also includes a dedicated leakage audit.

---

# ✂️ Data Splitting

The dataset is divided into:

```text
70% → Training
10% → Validation
20% → Test
```

Splitting is:

- Reproducible
- Stratified
- Config-driven

Example configuration:

```yaml
split:
  test_size: 0.2
  validation_size: 0.1
  random_state: 42
```

The test set remains untouched until final evaluation.

---

# ⚙️ Configuration

Important project settings are stored in:

```text
configs/config.yaml
```

Example:

```yaml
project:
  name: fraud-detection-mlops

data:
  raw_dir: data/raw
  processed_dir: data/processed
  dataset_filename: creditcard_2023.csv

split:
  test_size: 0.2
  validation_size: 0.1
  random_state: 42

preprocessing:
  target_column: Class
  id_column: id
  numerical_scaling: standard

mlflow:
  tracking_uri: sqlite:///mlflow.db
  experiment_name: fraud-detection

model:
  name: fraud_detection_model
  output_dir: models
```

This keeps important paths and parameters out of the application code.

---

# 🤖 Machine Learning Pipeline

The project currently evaluates three candidate models:

### 1. Logistic Regression

Used as the baseline model.

### 2. Random Forest

Used as a tree-based ensemble candidate.

### 3. XGBoost

Used as a gradient boosting candidate.

The models share the same preprocessing pipeline.

---

# 🔄 Preprocessing Pipeline

The preprocessing pipeline uses Scikit-learn `ColumnTransformer`.

Current strategy:

```text
id
 ↓
Dropped

Class
 ↓
Target

Amount
 ↓
StandardScaler

V1-V28
 ↓
Passthrough
```

The preprocessing and model are combined inside a Scikit-learn `Pipeline`.

This helps maintain consistency between training and inference.

---

# 📈 Model Evaluation

The project does not rely on Accuracy alone.

The following metrics are tracked:

- Precision
- Recall
- F1 Score
- ROC-AUC
- PR-AUC

For fraud detection, particular attention is given to:

```text
Recall
Precision
PR-AUC
```

because missing fraudulent transactions can be costly.

---

# 🧪 Cross Validation

Model comparison is performed using:

```text
5-Fold Stratified Cross Validation
```

with:

```python
StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
```

Current results:

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9777 | 0.9518 | 0.9646 | 0.9936 | 0.9946 |
| Random Forest | 0.9997 | 1.0000 | 0.9999 | 1.0000 | 1.0000 |
| XGBoost | 0.9989 | 1.0000 | 0.9995 | 1.0000 | 1.0000 |

Random Forest was selected as the current candidate based on the model selection policy.

---

# 🏆 Model Selection

Model selection is not performed manually.

The project uses quality gates.

Current policy:

```text
Primary Metric:
PR-AUC

Minimum Precision:
0.95

Minimum Recall:
0.99
```

A model must satisfy the quality gates before becoming an eligible candidate.

The eligible models are then ranked using the primary metric.

Current selection:

```text
Random Forest
```

---

# 🧪 Final Test Evaluation

The selected model is retrained using the training data and evaluated on the untouched test set.

Current final test results:

```text
Precision: 0.9996
Recall:    1.0000
F1 Score:  0.9998
ROC-AUC:   1.0000
PR-AUC:    1.0000
```

Confusion matrix:

```text
[[56840    23]
 [    0 56863]]
```

These results are reported as dataset-specific results and should not be interpreted as real-world fraud detection performance.

The dataset's strong `id`/target ordering pattern and unusually high separability are documented and treated as an important dataset limitation.

---

# 📚 Experiment Tracking

MLflow is used to track experiments.

Tracked information includes:

- Model parameters
- Model name
- Evaluation metrics
- Model artifacts
- Training runs

The local development setup uses SQLite:

```text
mlflow.db
```

MLflow UI can be started with:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then open:

```text
http://127.0.0.1:5000
```

---

# 🗂️ Model Registry

The selected model can be registered through MLflow Model Registry.

Current model:

```text
fraud_detection_model
```

Model lifecycle:

```text
Candidate
   ↓
Validated
   ↓
Registered
   ↓
Production
```

The goal is to maintain model versioning and reproducibility rather than relying only on local model files.

---

# 💾 Model Persistence

The approved model is persisted using Joblib:

```text
models/
└── fraud_detection_model.joblib
```

The model artifact is excluded from Git.

The repository stores the code and configuration required to reproduce the model rather than committing large binary model artifacts.

---

# 🌐 FastAPI Inference API

The trained model is exposed through FastAPI.

API endpoints:

```text
GET  /health
POST /predict
```

Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

---

## Health Check

Request:

```http
GET /health
```

Response:

```json
{
  "status": "healthy",
  "model": "fraud_detection_model"
}
```

---

## Prediction

Request:

```http
POST /predict
```

Example:

```json
{
  "V1": 0.1,
  "V2": -0.2,
  "V3": 0.3,
  "V4": -0.1,
  "V5": 0.2,
  "V6": -0.3,
  "V7": 0.1,
  "V8": 0.05,
  "V9": -0.2,
  "V10": 0.15,
  "V11": -0.1,
  "V12": 0.2,
  "V13": -0.15,
  "V14": 0.1,
  "V15": -0.05,
  "V16": 0.2,
  "V17": -0.1,
  "V18": 0.05,
  "V19": -0.2,
  "V20": 0.1,
  "V21": -0.15,
  "V22": 0.2,
  "V23": -0.1,
  "V24": 0.05,
  "V25": -0.2,
  "V26": 0.1,
  "V27": -0.15,
  "V28": 0.2,
  "Amount": 12000
}
```

Response:

```json
{
  "prediction": 0,
  "probability": 0.0234
}
```

The exact prediction and probability depend on the trained model.

---

# 🧪 Testing

The API is tested using Pytest and FastAPI's `TestClient`.

Current tests cover:

- Health endpoint
- Prediction endpoint
- Response structure
- Prediction value validation
- Probability range validation

Run tests with:

```bash
pytest -v
```

---

# 🐳 Docker

The FastAPI service is containerized using Docker.

Build the image:

```bash
docker build -t fraud-detection-api .
```

Run the container:

```bash
docker run --rm -p 8000:8000 fraud-detection-api
```

The API will then be available at:

```text
http://localhost:8000
```

Swagger:

```text
http://localhost:8000/docs
```

Health check:

```text
http://localhost:8000/health
```

---

# 🔧 Local Development

## 1. Clone the repository

```bash
git clone https://github.com/Youssefx64/fraud-detection-mlops
cd fraud-detection-mlops
```

## 2. Create the environment

The project uses `uv` with a local virtual environment.

```bash
uv sync
```

Activate the environment:

```bash
source .venv/bin/activate
```

Or run commands directly with:

```bash
uv run <command>
```

---

# 📦 Dependency Management

Dependencies are managed using:

```text
pyproject.toml
uv.lock
```

Add a dependency:

```bash
uv add <package>
```

Add a development dependency:

```bash
uv add --dev <package>
```

Synchronize the environment:

```bash
uv sync
```

The lock file is committed to Git to provide reproducible dependency resolution.

---

# ▶️ Running the Project

## Run Tests

```bash
pytest -v
```

## Run Training

```bash
python -c "from fraud_detection_mlops.training.pipeline import run_training; run_training()"
```

## Run Cross Validation

```bash
python -m fraud_detection_mlops.training.cv_pipeline
```

## Run Final Evaluation

```bash
python -m fraud_detection_mlops.training.final_evaluation
```

## Start FastAPI

```bash
uv run uvicorn fraud_detection_mlops.api.main:app --reload
```

## Start MLflow

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

---

# 🔐 Environment Variables

Environment-specific secrets and configuration should not be committed to Git.

Use:

```text
.env
```

for local development.

Provide an example through:

```text
.env.example
```

Never commit real secrets, API keys, credentials, or tokens.

---

# 🚫 Files Excluded From Git

The following are intentionally excluded:

```text
.venv/
__pycache__/
.pytest_cache/
mlruns/
mlflow.db
models/*.joblib
.env
```

Large generated artifacts and local runtime state should not be stored in the Git repository.

---

# 🧱 Current MLOps Architecture

The current system can be summarized as:

```text
                DATA LAYER
                    │
                    ▼
             Raw Dataset
                    │
                    ▼
        Data Ingestion & Validation
                    │
                    ▼
             Leakage Audit
                    │
                    ▼
          Train / Val / Test Split
                    │
                    ▼
          Feature Preprocessing
                    │
                    ▼
               MODEL LAYER
                    │
                    ▼
         ┌─────────────────────┐
         │ Candidate Models    │
         │                     │
         │ Logistic Regression │
         │ Random Forest       │
         │ XGBoost             │
         └──────────┬──────────┘
                    │
                    ▼
           Cross Validation
                    │
                    ▼
          Model Selection
                    │
                    ▼
             Quality Gates
                    │
                    ▼
           Final Test Set
                    │
                    ▼
             Best Model
                    │
          ┌─────────┴─────────┐
          ▼                   ▼
       MLflow             Joblib
       Registry            Artifact
          │                   │
          └─────────┬─────────┘
                    ▼
             FastAPI Service
                    │
                    ▼
                 Docker
```

---

# 🛣️ Roadmap

The project is being developed incrementally toward a complete production MLOps system.

### Completed

- [x] Project structure
- [x] Config-driven paths
- [x] Data ingestion
- [x] Data profiling
- [x] Data validation
- [x] Data leakage audit
- [x] Train/validation/test split
- [x] Feature preprocessing
- [x] Logistic Regression baseline
- [x] Random Forest
- [x] XGBoost
- [x] Cross-validation
- [x] Model selection
- [x] Quality gates
- [x] Final test evaluation
- [x] MLflow experiment tracking
- [x] MLflow Model Registry
- [x] Model persistence
- [x] FastAPI inference API
- [x] API tests
- [x] Docker containerization

### Next

- [ ] Production-ready training entry point
- [ ] Improve structured logging
- [ ] Docker Compose
- [ ] MLflow service architecture
- [ ] GitHub Actions CI
- [ ] Automated test execution
- [ ] Automated Docker build
- [ ] Code quality checks
- [ ] API integration tests
- [ ] Model monitoring
- [ ] Data drift detection
- [ ] Prediction monitoring
- [ ] Model performance monitoring
- [ ] Automated retraining workflow
- [ ] CI/CD pipeline
- [ ] Production deployment

---

# 🎯 MLOps Principles Demonstrated

This project focuses on practical MLOps concepts rather than only model training.

### Reproducibility

Configuration, dependency versions, random seeds, and data splits are controlled.

### Separation of Concerns

Data, features, training, evaluation, API, and monitoring are separated into dedicated modules.

### Data Leakage Prevention

Preprocessing is fitted only on training data.

### Experiment Tracking

MLflow tracks model parameters, metrics, and artifacts.

### Model Selection

Models are selected using explicit quality gates rather than manual decisions.

### Model Versioning

MLflow Model Registry provides model version management.

### Reproducible Inference

The preprocessing pipeline is stored together with the model.

### Testing

The API is covered by automated tests.

### Containerization

The inference service can be packaged and executed consistently using Docker.

---

# 📌 Important Dataset Limitation

The dataset used in this project produces unusually high model performance.

During data auditing, the `id` feature was found to have a very strong relationship with the target:

```text
ID / Target correlation ≈ 0.864
```

Furthermore, fraud rates change dramatically across ID ranges.

Because `id` behaves as an identifier rather than a legitimate predictive feature, it is explicitly excluded from the ML feature set.

The unusually high performance of tree-based models should therefore be interpreted in the context of the dataset construction and should not be generalized to real-world fraud detection systems.

In a real production environment, additional temporal validation, distribution-shift analysis, realistic fraud prevalence, cost-sensitive evaluation, and monitoring would be required.

---

# 📜 License

This project is licensed under the terms of the license included in this repository.

---

# 👨‍💻 Author

**Youssef Taha**

AI Engineer | Machine Learning | MLOps

This project was built as a practical MLOps learning project with a focus on taking a machine learning model from development to a reproducible, testable, and deployable service.