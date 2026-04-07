import json
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from utils import load_dataset, load_model, RESULTS_DIR


def main() -> None:
    df = load_dataset()
    feature_cols = [c for c in df.columns if c not in ["target_numeric", "target_label"]]

    # Reuse the saved split files to keep evaluation deterministic.
    test_df = pd.read_csv("data/test_split.csv")
    X_test = test_df[feature_cols]
    y_test = test_df["target_numeric"]

    model = load_model()
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    metrics = {
        "test_accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "test_precision": round(float(precision_score(y_test, preds)), 4),
        "test_recall": round(float(recall_score(y_test, preds)), 4),
        "test_f1": round(float(f1_score(y_test, preds)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
    }

    with open(RESULTS_DIR / "best_model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    sample = X_test.head(10).copy()
    sample["actual"] = y_test.head(10).values
    sample["predicted"] = preds[:10]
    sample["predicted_probability_benign"] = probs[:10]
    sample.to_csv(RESULTS_DIR / "sample_predictions.csv", index=False)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
