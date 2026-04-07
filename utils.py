from pathlib import Path
import json
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
ARTIFACTS_DIR = ROOT / "artifacts"

TARGET_MAP = {0: "malignant", 1: "benign"}


def load_dataset() -> pd.DataFrame:
    # Load the 500-row project dataset.
    return pd.read_csv(DATA_DIR / "breast_cancer_500.csv")


def load_model():
    # Load the saved best model pipeline.
    return joblib.load(ARTIFACTS_DIR / "best_model.joblib")


def load_metrics() -> dict:
    # Load evaluation summary for reporting.
    with open(RESULTS_DIR / "best_model_metrics.json", "r", encoding="utf-8") as f:
        return json.load(f)
