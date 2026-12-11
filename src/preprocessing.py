from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from data_injection import run_ingestion

from src.logger import get_logger

logger = get_logger(__name__)

# Constants & Feature Definitions
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PREPROCESSOR_PATH = ARTIFACTS_DIR / "preprocessor.joblib"

TARGET_COL = "Churn"
ID_COL = "customerID"
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_COLS = ["SeniorCitizen"]  # Already 0/1; passed through untouched
TEST_SIZE = 0.20
RANDOM_STATE = 42


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
  """Cleans the raw Telco DataFrame and separates features (X) and target (y).

  Steps:
  1. Drops duplicate rows if any exist.
  2. Drops the unique customerID identifier column.
  3. Converts TotalCharges to numeric and fills blank strings (' ') with 0.0.
  4. Maps Churn target ('Yes' -> 1, 'No' -> 0).
  """
  try:
    df = df.copy()

    # 1. Remove duplicates
    initial_rows = len(df)
    df = df.drop_duplicates()
    if len(df) < initial_rows:
      logger.info(f"Dropped {initial_rows - len(df)} duplicate rows.")

    # 2. Drop identifier column
    if ID_COL in df.columns:
      df = df.drop(columns=[ID_COL])

    # 3. Fix TotalCharges blank strings for tenure == 0 customers
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    ).fillna(0.0)

    # 4. Separate features and binary-encoded target
    if TARGET_COL not in df.columns:
      raise KeyError(f"Target column '{TARGET_COL}' missing from dataset.")

    y = df[TARGET_COL].map({"Yes": 1, "No": 0})
    if y.isna().any():
      raise ValueError(
          f"Unexpected values found in '{TARGET_COL}' column during mapping."
      )

    X = df.drop(columns=[TARGET_COL])

    logger.info(
        f"Data cleaned successfully. Features shape: {X.shape}, Target shape:"
        f" {y.shape}"
    )
    return X, y

  except Exception as e:
    logger.error(f"Error during data cleaning: {e}")
    raise


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
  """Splits features and target into stratified 80/20 train and test sets."""
  try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    logger.info(
        f"Stratified split completed: X_train={X_train.shape},"
        f" X_test={X_test.shape} | Train churn rate={y_train.mean():.2%},"
        f" Test churn rate={y_test.mean():.2%}"
    )
    return X_train, X_test, y_train, y_test

  except Exception as e:
    logger.error(f"Error during train-test split: {e}")
    raise


def build_preprocessor(cat_cols: list[str]) -> ColumnTransformer:
  """Builds a scikit-learn ColumnTransformer for scaling and encoding.

  - Scales continuous NUM_COLS with StandardScaler.
  - One-hot encodes categorical columns (drop='first',
  handle_unknown='ignore').
  - Passes BINARY_COLS (SeniorCitizen) through unchanged.
  """
  num_pipeline = Pipeline(steps=[("scaler", StandardScaler())])

  cat_pipeline = Pipeline(
      steps=[(
          "encoder",
          OneHotEncoder(
              drop="first", handle_unknown="ignore", sparse_output=False
          ),
      )]
  )

  preprocessor = ColumnTransformer(
      transformers=[
          ("num", num_pipeline, NUM_COLS),
          ("cat", cat_pipeline, cat_cols),
          ("bin", "passthrough", BINARY_COLS),
      ],
      remainder="drop",
  )
  return preprocessor


def run_preprocessing(
    df: pd.DataFrame, save_artifact: bool = True
) -> tuple[np.ndarray, np.ndarray, pd.Series, pd.Series]:
  """Pipeline Entry Point for Stage 2 (called by main.py).

  Cleans data, splits train/test, fits preprocessor ONLY on X_train,
  transforms both X_train and X_test, and saves preprocessor.joblib.
  """
  try:
    logger.info("--- Stage 2: Data Preprocessing Started ---")

    # 1. Clean data & separate target
    X, y = clean_data(df)

    # 2. Split BEFORE fitting transformers to prevent data leakage
    X_train, X_test, y_train, y_test = split_data(X, y)

    # 3. Identify categorical columns dynamically from X_train
    cat_cols = X_train.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()
    logger.info(f"Detected {len(cat_cols)} categorical columns: {cat_cols}")

    # 4. Fit on X_train, transform X_train and X_test
    preprocessor = build_preprocessor(cat_cols)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    logger.info(
        f"Transformation complete: X_train_processed={X_train_processed.shape}, "
        f"X_test_processed={X_test_processed.shape}"
    )

    # 5. Save fitted preprocessor for Phase 2 training & future inference
    if save_artifact:
      ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
      joblib.dump(preprocessor, PREPROCESSOR_PATH)
      logger.info(f"Saved fitted preprocessor artifact -> {PREPROCESSOR_PATH}")

    logger.info("--- Stage 2: Data Preprocessing Completed ---")
    return X_train_processed, X_test_processed, y_train, y_test

  except Exception as e:
    logger.error(f"Preprocessing pipeline failed: {e}")
    raise


if __name__ == "__main__":
  raw_df = run_ingestion()
  X_tr, X_te, y_tr, y_te = run_preprocessing(raw_df)
  print(f"Ready for modeling -> X_train: {X_tr.shape}, X_test: {X_te.shape}")
