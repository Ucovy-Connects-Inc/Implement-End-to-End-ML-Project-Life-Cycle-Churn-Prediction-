import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    # Population Stability Index style drift calculation.
    eps = 1e-6
    breaks = np.quantile(expected, np.linspace(0, 1, buckets + 1))
    breaks = np.unique(breaks)
    if len(breaks) < 3:
        return 0.0

    exp_counts, _ = np.histogram(expected, bins=breaks)
    act_counts, _ = np.histogram(actual, bins=breaks)
    exp_perc = np.where(exp_counts == 0, eps, exp_counts / len(expected))
    act_perc = np.where(act_counts == 0, eps, act_counts / len(actual))
    return float(np.sum((act_perc - exp_perc) * np.log(act_perc / exp_perc)))


def main() -> None:
    train_df = pd.read_csv(DATA_DIR / "train_split.csv")
    prod_df = pd.read_csv(DATA_DIR / "production_batch_sample.csv")
    feature_cols = [c for c in train_df.columns if c != "target_numeric"]

    rows = []
    for feature in feature_cols:
        score = psi(train_df[feature].values, prod_df[feature].values)
        rows.append({
            "feature": feature,
            "psi": round(float(score), 4),
            "drift_flag": "check" if score > 0.20 else "stable",
        })

    drift_df = pd.DataFrame(rows).sort_values("psi", ascending=False)
    drift_df.to_csv(RESULTS_DIR / "drift_report.csv", index=False)
    print(drift_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
