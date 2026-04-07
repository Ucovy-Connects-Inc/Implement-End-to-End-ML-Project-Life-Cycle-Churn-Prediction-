# End-to-End Machine Learning Lifecycle Project

## Overview
This project implements a complete machine learning workflow in a local environment using a 500-row extract of the Wisconsin Breast Cancer Diagnostic Dataset. The objective is to predict whether a tumor is **malignant** or **benign** from cell nucleus measurements.

## Business Problem
Manual screening support can be improved by building a fast, explainable classifier that helps flag malignant cases early.

## Success Metrics
- F1 score >= 0.95 on the holdout test set
- ROC-AUC >= 0.98
- Inference response from the local API in JSON format
- Basic monitoring with request logging and drift checks

## Dataset
- Source dataset: Wisconsin Breast Cancer Diagnostic Dataset
- Project dataset file: `data/cancer.csv`
- Total rows: 500
- Features: 30 numeric predictors
- Target mapping:
  - `0` = malignant
  - `1` = benign

## Project Structure
```text
ml_lifecycle_project/
|- app/
|  |- main.py
|- artifacts/
|  |- best_model.joblib
|- data/
|  |- cancer.csv
|  |- train_split.csv
|  |- test_split.csv
|  |- production_batch_sample.csv
|- docs/
|  |- ML_Project_Report.docx
|- monitoring/
|  |- drift_check.py
|- results/
|  |- model_comparison.csv
|  |- hyperparameter_tuning.csv
|  |- best_model_metrics.json
|  |- sample_predictions.csv
|  |- reference_feature_summary.csv
|  |- drift_report.csv
|  |- class_distribution.png
|  |- top_feature_correlations.png
|- src/
|  |- train.py
|  |- evaluate.py
|  |- utils.py
|- Dockerfile
|- docker-compose.yml
|- requirements.txt
|- README.md
```

## Model Results
Best model: **Logistic Regression**

Key holdout metrics:
- Accuracy: 0.9700
- Precision: 0.9833
- Recall: 0.9672
- F1: 0.9752
- ROC-AUC: 0.9941

Confusion matrix:
- True malignant predicted malignant: 38
- True malignant predicted benign: 1
- True benign predicted malignant: 2
- True benign predicted benign: 59

## Run Locally
### 1) Install dependencies
```bash
pip install -r requirements.txt
```

### 2) Train and evaluate
```bash
python src/train.py
python src/evaluate.py
```

### 3) Start the FastAPI service
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 4) Example prediction request
```bash
curl -X POST "http://localhost:8000/predict"   -H "Content-Type: application/json"   -d @sample_request.json
```

### 5) Run drift check
```bash
python monitoring/drift_check.py
```

## Docker
Build and run with Docker:
```bash
docker build -t ml-lifecycle-project .
docker run -p 8000:8000 ml-lifecycle-project
```

Or use Docker Compose:
```bash
docker compose up --build
```

## Monitoring
- API requests are written to `logs/api_requests.log`
- Drift is computed using PSI-style logic in `monitoring/drift_check.py`
- The sample drift report flags features with PSI > 0.20 for review

## Notes
This package includes source code, dataset, artifacts, evaluation outputs, and documentation so it can be submitted as a complete local ML project.
