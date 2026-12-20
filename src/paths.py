import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_DATA_DIR = Path(os.getenv("APP_DATA_DIR", str(PROJECT_ROOT))).expanduser()

DATA_DIR = APP_DATA_DIR / "data"
MODELS_DIR = APP_DATA_DIR / "models"
VECTORSTORE_DIR = APP_DATA_DIR / "vectorstore"
