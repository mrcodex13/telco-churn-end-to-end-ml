"""
src/data_ingestion.py

Stage 1 of the ML Pipeline: Downloads and loads the IBM Telco Customer Churn dataset.
Designed to be called by main.py via run_ingestion().
"""

from pathlib import Path
import urllib.error
import urllib.request
import pandas as pd

from src.logger import get_logger

logger = get_logger(__name__)

# Constants
DATASET_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"


def download_data(
    url: str = DATASET_URL,
    destination: Path = RAW_DATA_PATH,
    force_download: bool = False,
) -> Path:
  """Downloads the raw CSV dataset if it does not already exist locally."""
  try:
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and not force_download:
      logger.info(f"Raw dataset already cached at: {destination}")
      return destination

    logger.info(f"Downloading dataset from {url}...")
    urllib.request.urlretrieve(url, destination)
    logger.info(f"Download completed successfully -> {destination}")
    return destination

  except urllib.error.URLError as e:
    logger.error(f"Network error while downloading dataset: {e}")
    raise
  except Exception as e:
    logger.error(f"Unexpected error during dataset download: {e}")
    raise


def load_data(file_path: Path = RAW_DATA_PATH) -> pd.DataFrame:
  """Loads the raw CSV into a Pandas DataFrame and validates non-emptiness."""
  try:
    if not file_path.exists():
      raise FileNotFoundError(
          f"Dataset not found at {file_path}. Ensure download_data() ran first."
      )

    df = pd.read_csv(file_path)

    if df.empty:
      raise ValueError("Loaded DataFrame is empty.")

    logger.info(
        f"Data loaded successfully: {df.shape[0]} rows x {df.shape[1]} columns."
    )
    return df

  except Exception as e:
    logger.error(f"Error loading dataset from {file_path}: {e}")
    raise


def run_ingestion(force_download: bool = False) -> pd.DataFrame:
  """Pipeline Entry Point for Stage 1 (called by main.py).

  Downloads (if needed), loads, and returns the raw DataFrame.
  """
  logger.info("--- Stage 1: Data Ingestion Started ---")
  csv_path = download_data(force_download=force_download)
  df = load_data(csv_path)
  logger.info("--- Stage 1: Data Ingestion Completed ---")
  return df


if __name__ == "__main__":
  # Standalone test for Stage 1
  raw_df = run_ingestion()
  print(raw_df.head(3))