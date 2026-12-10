import json
from pathlib import Path
from typing import Optional
import joblib
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

CATEGORICAL_COLS = ["State", "International plan", "Voice mail plan"]


def load_and_prepare_data(train_path: Path, test_path: Path):
    """Load train/test CSV splits, encode target and categoricals without test leakage."""
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)

    df_train["Churn"] = df_train["Churn"].astype(int)
    df_test["Churn"] = df_test["Churn"].astype(int)

    encoders = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df_train[col] = le.fit_transform(df_train[col].astype(str))
        df_test[col] = le.transform(df_test[col].astype(str))
        encoders[col] = le

    X_train = df_train.drop(columns=["Churn"])
    y_train = df_train["Churn"]
    X_test = df_test.drop(columns=["Churn"])
    y_test = df_test["Churn"]

    return X_train, y_train, X_test, y_test, encoders


def evaluate_model(name: str, model, X_train, y_train, X_test, y_test):
    """Fit a classifier and return the fitted model along with test evaluation metrics."""
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model": name,
        "train_accuracy": round(float(accuracy_score(y_train, model.predict(X_train)) * 100), 2),
        "test_accuracy": round(float(accuracy_score(y_test, y_pred) * 100), 2),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
    }
    return model, y_pred, metrics


def train_and_save_artifacts(
    base_dir: Optional[Path] = None,
    save_to_disk: bool = True,
    verbose: bool = True,
):
    """Train candidate models, select the top ROC-AUC model, and optionally save artifacts."""
    root = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent
    X_train, y_train, X_test, y_test, encoders = load_and_prepare_data(
        root / "churn-bigml-80.csv", root / "churn-bigml-20.csv"
    )

    total_rows = len(y_train) + len(y_test)
    total_churn = int(y_train.sum() + y_test.sum())
    churn_rate = round((total_churn / total_rows) * 100, 2)

    if verbose:
        print(
            f"Dataset Summary: {total_rows} rows "
            f"(Train: {len(y_train)}, Test: {len(y_test)}), "
            f"Churned: {total_churn} ({churn_rate:.2f}%)"
        )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    candidates = [
        ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42)),
        ("Random Forest", RandomForestClassifier(n_estimators=200, random_state=42)),
        ("AdaBoost", AdaBoostClassifier(random_state=42)),
        (
            "XGBoost",
            XGBClassifier(
                n_estimators=150,
                max_depth=5,
                learning_rate=0.08,
                random_state=42,
                eval_metric="logloss",
            ),
        ),
    ]

    results = []
    best_entry = None

    if verbose:
        print("\nModel Comparison (Test Set):")
        print(f"{'Model':<22} {'Train Acc':>10} {'Test Acc':>10} {'Precision':>10} {'Recall':>8} {'F1':>8} {'ROC-AUC':>9}")
        print("-" * 82)

    for name, estimator in candidates:
        fitted_model, y_pred, metrics = evaluate_model(
            name, estimator, X_train_scaled, y_train, X_test_scaled, y_test
        )
        results.append(metrics)
        if verbose:
            print(
                f"{metrics['model']:<22} "
                f"{metrics['train_accuracy']:>9.2f}% "
                f"{metrics['test_accuracy']:>9.2f}% "
                f"{metrics['precision']:>10.4f} "
                f"{metrics['recall']:>8.4f} "
                f"{metrics['f1_score']:>8.4f} "
                f"{metrics['roc_auc']:>9.4f}"
            )
        if best_entry is None or metrics["roc_auc"] > best_entry["metrics"]["roc_auc"]:
            best_entry = {"model": fitted_model, "y_pred": y_pred, "metrics": metrics}

    best_name = best_entry["metrics"]["model"]
    if verbose:
        print(f"\nBest Model Selected (by ROC-AUC): {best_name}")
        print("\nClassification Report:")
        print(classification_report(y_test, best_entry["y_pred"], target_names=["No Churn", "Churn"]))
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, best_entry["y_pred"]))

    feature_cols = X_train.columns.tolist()
    summary = {
        "dataset": {
            "total_rows": total_rows,
            "train_rows": len(y_train),
            "test_rows": len(y_test),
            "churn_count": total_churn,
            "churn_rate_pct": churn_rate,
        },
        "best_model": best_name,
        "models": results,
    }

    if save_to_disk:
        joblib.dump(best_entry["model"], root / "churn_model.pkl")
        joblib.dump(scaler, root / "scaler.pkl")
        joblib.dump(encoders, root / "encoders.pkl")
        joblib.dump(feature_cols, root / "feature_columns.pkl")
        with open(root / "model_metrics.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        if verbose:
            print("\nAll model artifacts and model_metrics.json saved successfully!")

    return best_entry["model"], scaler, encoders, feature_cols, summary


def main():
    """CLI entrypoint to train, benchmark, and persist production artifacts."""
    train_and_save_artifacts(save_to_disk=True, verbose=True)


if __name__ == "__main__":
    main()
