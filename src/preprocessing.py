from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RAW_DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "diabetes_health_indicators.csv"
PROCESSED_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
TARGET_COL = "Diabetes_binary"

# Columns present in the BRFSS Diabetes Health Indicators dataset (2015 release)
NUMERIC_FEATURES = ["BMI", "MentHlth", "PhysHlth"]
ORDINAL_FEATURES = ["GenHlth", "Age", "Education", "Income"]
BINARY_FEATURES = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "DiffWalk",
    "Sex",
]

def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw BRFSS diabetes dataset from disk."""

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}. Download it before proceeding.")
    return pd.read_csv(path)


def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply lightweight cleaning such as stripping whitespace and coercing dtypes."""

    cleaned = df.copy()
    cleaned.columns = [col.strip() for col in cleaned.columns]
    return cleaned


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate features from the target column."""

    if TARGET_COL not in df.columns:
        raise KeyError(f"Target column '{TARGET_COL}' missing from dataframe.")
    X = df.drop(columns=TARGET_COL)
    y = df[TARGET_COL]
    return X, y


def build_preprocessing_pipeline() -> ColumnTransformer:
    """Create a ColumnTransformer that scales numeric/ordinal and passes binary columns."""

    numeric_pipeline: Pipeline = Pipeline(steps=[("scaler", StandardScaler())])
    ordinal_pipeline: Pipeline = Pipeline(steps=[("scaler", StandardScaler())])
    binary_pipeline = "passthrough"

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("ordinal", ordinal_pipeline, ORDINAL_FEATURES),
            ("binary", binary_pipeline, BINARY_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor


def stratified_train_val_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    val_size: float = 0.15,
    random_state: int = 42,
) -> Dict[str, Tuple[pd.DataFrame, pd.Series]]:
    """Split features/targets into stratified train/val/test sets."""

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    val_size_relative = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_size_relative,
        stratify=y_train_val,
        random_state=random_state,
    )

    return {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "test": (X_test, y_test),
    }


def save_artifacts(
    preprocessor: ColumnTransformer,
    splits: Dict[str, Tuple[pd.DataFrame, pd.Series]],
) -> None:
    """Save fitted preprocessor and transformed train/val/test splits to disk."""
    
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Save preprocessor
    preprocessor_path = MODELS_DIR / "preprocessor.joblib"
    joblib.dump(preprocessor, preprocessor_path)
    print(f"Saved preprocessor to {preprocessor_path}")

    # Transform and save each split
    for split_name, (X, y) in splits.items():
        X_transformed = preprocessor.transform(X)
        
        np.save(PROCESSED_DATA_DIR / f"X_{split_name}.npy", X_transformed)
        np.save(PROCESSED_DATA_DIR / f"y_{split_name}.npy", y.values)
        
        print(f"Saved {split_name} split: X shape {X_transformed.shape}, y shape {y.shape}")


def main() -> None:
    df = basic_clean(load_raw_data())
    X, y = split_features_target(df)
    splits = stratified_train_val_test_split(X, y)

    preprocessor = build_preprocessing_pipeline()
    X_train, y_train = splits["train"]
    preprocessor.fit(X_train, y_train)

    print("Dataset loaded and preprocessing pipeline fitted.")
    for split_name, (features, target) in splits.items():
        print(f"{split_name.capitalize()} split: {features.shape}, positives={target.sum()} ({target.mean():.3f} positive rate)")
    
    print("\nSaving artifacts...")
    save_artifacts(preprocessor, splits)
    print("All artifacts saved successfully.")


if __name__ == "__main__":
    main()