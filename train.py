import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "Telco-Customer-Churn.csv"
MODEL_DIR = ROOT / "model"

SERVICE_COLS = [
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def load_and_prepare(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    df["TotalChargesPerTenure"] = df["TotalCharges"] / (df["tenure"] + 1)
    df["ServiceCount"] = df[SERVICE_COLS].apply(lambda x: (x == "Yes").sum(), axis=1)

    df = df.drop(columns=["customerID"])
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    return df


def main() -> None:
    df = load_and_prepare(DATA_PATH)

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    num_cols = X_train.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X_train.select_dtypes(include=["object", "str"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), cat_cols),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", XGBClassifier(eval_metric="logloss", random_state=42)),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_probs = pipeline.predict_proba(X_test)[:, 1]
    test_auc = float(roc_auc_score(y_test, y_probs))
    print(f"Test ROC-AUC: {test_auc:.4f}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, MODEL_DIR / "churn_model.pkl")
    joblib.dump(pipeline.named_steps["preprocessor"], MODEL_DIR / "preprocessor.pkl")

    raw_input_cols = [c for c in X.columns if c not in ("TotalChargesPerTenure", "ServiceCount")]
    category_options = {}
    for col in cat_cols:
        category_options[col] = sorted(X_train[col].astype(str).unique().tolist())

    metadata = {
        "raw_input_columns": raw_input_cols,
        "numeric_columns": num_cols,
        "categorical_columns": cat_cols,
        "engineered_columns": ["TotalChargesPerTenure", "ServiceCount"],
        "all_feature_columns": X.columns.tolist(),
        "category_options": category_options,
        "test_roc_auc": test_auc,
        "target": "Churn",
        "positive_class": 1,
        "positive_label": "Yes (churn)",
    }
    with open(MODEL_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("Saved model/churn_model.pkl, model/preprocessor.pkl, model/metadata.json")


if __name__ == "__main__":
    main()
