from datetime import datetime
import logging
from pathlib import Path
import sys

# Resolve project root and create logs directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = PROJECT_ROOT / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Timestamped log filename (e.g., 2026_12_11_00_31_00.log)
LOG_FILE = f"{datetime.now().strftime('%Y_%m_%d_%H_%M_%S')}.log"
LOG_FILE_PATH = LOGS_DIR / LOG_FILE

# Configure logging once
logging.basicConfig(
    level=logging.INFO,
    format="[ %(asctime)s ] %(lineno)d %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE_PATH),  # Saves logs to logs/*.log
        logging.StreamHandler(sys.stdout),  # Prints logs to terminal
    ],
)


def get_logger(name: str) -> logging.Logger:
  """Returns a configured logger instance for the calling module."""
  return logging.getLogger(name)