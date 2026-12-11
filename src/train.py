from pathlib import Path
import joblib
from typing import Any 
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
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

from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from src.logger import get_logger

logger = get_logger(__name__)

# Paths & Constants
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PREPROCESSOR_PATH = ARTIFACTS_DIR / "preprocessor.joblib"
BEST_MODEL_PATH = ARTIFACTS_DIR / "best_model.joblib"
FULL_PIPELINE_PATH = ARTIFACTS_DIR / "churn_pipeline.joblib"
METRICS_REPORT_PATH = ARTIFACTS_DIR / "model_comparison.csv"

RANDOM_STATE = 42
CV_FOLDS = 5
PRIMARY_METRIC = "roc_auc"

def get_model_configs(y_train: pd.Series) -> dict[str, dict[str, Any]]:
  """Returns candidate models and exact hyperparameter grids validated in Phase 2."""
  neg_pos_ratio = round(float((y_train == 0).sum() / (y_train == 1).sum()), 2)

  return {
      "LogisticRegression": {
          "estimator": LogisticRegression(
              max_iter=1000, random_state=RANDOM_STATE
          ),
          "param_grid": {
              "C": [0.01, 0.1, 1, 10, 100],
              "class_weight": [None, "balanced"],
          },
      },
      "RandomForest": {
          "estimator": RandomForestClassifier(
              random_state=RANDOM_STATE, n_jobs=1
          ),
          "param_grid": {
              "n_estimators": [100, 200, 300],
              "max_depth": [None, 5, 10],
              "min_samples_split": [2, 5, 10],
              "class_weight": [None, "balanced"],
          },
      },
      "XGBoost": {
          "estimator": XGBClassifier(
              random_state=RANDOM_STATE,
              eval_metric="logloss",
              tree_method="hist",
              device="cpu",
              n_jobs=1,
          ),
          "param_grid": {
              "n_estimators": [100, 200, 300],
              "learning_rate": [0.01, 0.05, 0.1],
              "max_depth": [3, 4, 5],
              "scale_pos_weight": [1, neg_pos_ratio],
          },
      },
  }



def evaluate_classifier(
    name: str,
    model: Any,
    X_test: np.ndarray,
    y_test: pd.Series,
) -> dict[str, Any]:
  """Computes test metrics (Step 14) and logs them."""
  y_pred = model.predict(X_test)
  y_prob = model.predict_proba(X_test)[:, 1]

  metrics = {
      "Model": name,
      "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
      "Precision": round(float(precision_score(y_test, y_pred)), 4),
      "Recall": round(float(recall_score(y_test, y_pred)), 4),
      "F1-Score": round(float(f1_score(y_test, y_pred)), 4),
      "ROC-AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
  }

  logger.info(
      f"[{name}] Accuracy={metrics['Accuracy']:.4f} | "
      f"Precision={metrics['Precision']:.4f} | Recall={metrics['Recall']:.4f} | "
      f"F1={metrics['F1-Score']:.4f} | ROC-AUC={metrics['ROC-AUC']:.4f}"
  )
  return metrics



def train_and_select_best(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[str, Any, pd.DataFrame]:
  """Runs GridSearchCV across all candidates (Steps 10–13) and picks the winner."""
  configs = get_model_configs(y_train)
  results: list[dict[str, Any]] = []
  best_estimators: dict[str, Any] = {}

  for name, cfg in configs.items():
    logger.info(f"Training & tuning {name} ({CV_FOLDS}-fold CV)...")
    grid = GridSearchCV(
        estimator=cfg["estimator"],
        param_grid=cfg["param_grid"],
        cv=CV_FOLDS,
        scoring=PRIMARY_METRIC,
        n_jobs=1,
    )
    grid.fit(X_train, y_train)

    logger.info(f"Best {name} parameters: {grid.best_params_}")

    best_estimators[name] = grid.best_estimator_
    metrics = evaluate_classifier(name, grid.best_estimator_, X_test, y_test)
    metrics["Best_Params"] = str(grid.best_params_)
    results.append(metrics)

  comparison_df = (
      pd.DataFrame(results)
      .sort_values(by="ROC-AUC", ascending=False)
      .reset_index(drop=True)
  )

  best_model_name = comparison_df.loc[0, "Model"]
  best_model = best_estimators[best_model_name]
  best_auc = comparison_df.loc[0, "ROC-AUC"]

  # Step 15: Log confusion matrix and classification report for the best model
  y_pred_best = best_model.predict(X_test)
  cm = confusion_matrix(y_test, y_pred_best)
  report = classification_report(
      y_test, y_pred_best, target_names=["No Churn (0)", "Churn (1)"]
  )

  logger.info(
      f"Winning Model: {best_model_name} (Test ROC-AUC = {best_auc:.4f})"
  )
  logger.info(f"Confusion Matrix ({best_model_name}):\n{cm}")
  logger.info(f"Classification Report ({best_model_name}):\n{report}")

  return best_model_name, best_model, comparison_df


def save_artifacts(best_model: Any, comparison_df: pd.DataFrame) -> None:
  """Exports best_model.joblib, model_comparison.csv, and unified churn_pipeline.joblib."""
  ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

  # 1. Save standalone best classifier
  joblib.dump(best_model, BEST_MODEL_PATH)
  logger.info(f"Saved best model -> {BEST_MODEL_PATH}")

  # 2. Save comparison table CSV
  comparison_df.to_csv(METRICS_REPORT_PATH, index=False)
  logger.info(f"Saved evaluation summary -> {METRICS_REPORT_PATH}")

  # 3. Combine preprocessor.joblib + best_model into one end-to-end Pipeline
  if PREPROCESSOR_PATH.exists():
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    full_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", best_model),
        ]
    )
    joblib.dump(full_pipeline, FULL_PIPELINE_PATH)
    logger.info(f"Saved unified inference pipeline -> {FULL_PIPELINE_PATH}")
  else:
    logger.warning(
        f"Preprocessor not found at {PREPROCESSOR_PATH}; skipped unified"
        " pipeline export."
    )


def run_training(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: pd.Series,
    y_test: pd.Series,
) -> Any:
  """Pipeline Entry Point for Stage 3 (called by main.py)."""
  try:
    logger.info("--- Stage 3: Model Training & Evaluation Started ---")
    _, best_model, comparison_df = train_and_select_best(
        X_train, X_test, y_train, y_test
    )
    save_artifacts(best_model, comparison_df)
    logger.info("--- Stage 3: Model Training & Evaluation Completed ---")
    return best_model

  except Exception as e:
    logger.error(f"Model training pipeline failed: {e}")
    raise


if __name__ == "__main__":
  from data_injection import run_ingestion
  from preprocessing import run_preprocessing

  raw_df = run_ingestion()
  X_tr, X_te, y_tr, y_te = run_preprocessing(raw_df)
  run_training(X_tr, X_te, y_tr, y_te)