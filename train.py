from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from utils import load_dataset, DATA_DIR, RESULTS_DIR, ARTIFACTS_DIR


def main() -> None:
    df = load_dataset()
    feature_cols = [c for c in df.columns if c not in ["target_numeric", "target_label"]]
    X = df[feature_cols]
    y = df["target_numeric"]

    # Create reproducible train and test splits.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Persist split files for traceability.
    train_df = X_train.copy()
    train_df["target_numeric"] = y_train.values
    train_df.to_csv(DATA_DIR / "train_split.csv", index=False)

    test_df = X_test.copy()
    test_df["target_numeric"] = y_test.values
    test_df.to_csv(DATA_DIR / "test_split.csv", index=False)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "logistic_regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, solver="liblinear")),
        ]),
        "random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(random_state=42, n_estimators=200)),
        ]),
        "gradient_boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", GradientBoostingClassifier(random_state=42)),
        ]),
    }

    comparison_rows = []
    for name, pipe in models.items():
        # Cross-validate each candidate model.
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1")
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1]
        comparison_rows.append({
            "model": name,
            "cv_f1_mean": round(float(cv_scores.mean()), 4),
            "cv_f1_std": round(float(cv_scores.std()), 4),
            "test_accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "test_precision": round(float(precision_score(y_test, preds)), 4),
            "test_recall": round(float(recall_score(y_test, preds)), 4),
            "test_f1": round(float(f1_score(y_test, preds)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        })
    pd.DataFrame(comparison_rows).sort_values(
        by=["test_f1", "cv_f1_mean"], ascending=False
    ).to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    # Tune the top two candidate models.
    lr_grid = GridSearchCV(
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, solver="liblinear")),
        ]),
        {"model__C": [0.1, 1, 5], "model__penalty": ["l1", "l2"]},
        cv=cv,
        scoring="f1",
        n_jobs=1,
    )
    rf_grid = GridSearchCV(
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(random_state=42)),
        ]),
        {"model__n_estimators": [100, 200], "model__max_depth": [None, 10], "model__min_samples_split": [2, 5]},
        cv=cv,
        scoring="f1",
        n_jobs=1,
    )
    lr_grid.fit(X_train, y_train)
    rf_grid.fit(X_train, y_train)

    tuning_rows = []
    for name, grid in [("logistic_regression", lr_grid), ("random_forest", rf_grid)]:
        best = grid.best_estimator_
        preds = best.predict(X_test)
        probs = best.predict_proba(X_test)[:, 1]
        tuning_rows.append({
            "model": name,
            "best_params": json.dumps(grid.best_params_),
            "best_cv_f1": round(float(grid.best_score_), 4),
            "test_accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "test_precision": round(float(precision_score(y_test, preds)), 4),
            "test_recall": round(float(recall_score(y_test, preds)), 4),
            "test_f1": round(float(f1_score(y_test, preds)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        })

    tuning_df = pd.DataFrame(tuning_rows).sort_values(by=["test_f1", "best_cv_f1"], ascending=False)
    tuning_df.to_csv(RESULTS_DIR / "hyperparameter_tuning.csv", index=False)

    # Save the best model artifact.
    best_name = tuning_df.iloc[0]["model"]
    best_model = lr_grid.best_estimator_ if best_name == "logistic_regression" else rf_grid.best_estimator_
    best_model.fit(X_train, y_train)
    joblib.dump(best_model, ARTIFACTS_DIR / "best_model.joblib")

    print(f"Saved best model: {best_name}")


if __name__ == "__main__":
    main()
