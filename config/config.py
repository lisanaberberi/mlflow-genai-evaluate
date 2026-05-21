"""
Central configuration for the MLflow GenAI evaluation pipeline.

"""


from __future__ import annotations

import logging
import os

# Increase connection pool for MLflow tracking server
os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] = "5"
os.environ["MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR"] = "2"

# patch urllib3 default pool size before MLflow creates its session
import urllib3
urllib3.HTTPConnectionPool.QueueCls = type(
    urllib3.HTTPConnectionPool.QueueCls.__name__,
    (urllib3.HTTPConnectionPool.QueueCls,),
    {"maxsize": 50},
)

# ── Suppress urllib3 pool warnings globally (before any import uses it) ──
logging.getLogger("urllib3.connectionpool").setLevel(logging.ERROR)

# ── MLflow ──────────────────────────────────────────────────
TRACKING_URI: str = os.getenv("MLFLOW_TRACKING_URI", "https://mlflow-stage.dev.ai4eosc.eu")

EXPERIMENT_DEV: str = "squad_qa_evaluation"
EXPERIMENT_PROD: str = "squad_trace_production"

MODEL_NAME: str = "GenAISquadQAModel"
MODEL_ALIAS: str = "production"

# ── HuggingFace ─────────────────────────────────────────────
HF_DATASET_PATH: str = "rajpurkar/squad_v2"
HF_SPLIT_DEV: str = "validation"
HF_SPLIT_PROD: str = "validation"
N_SAMPLES_DEV: int = 15
N_SAMPLES_PROD: int = 15

# ── Prediction simulation ──────────────────────────────────
# Probability of returning malformed JSON (for realistic eval)
ERROR_RATE_MALFORMED: float = 0.08
# Probability of missing the 'answer' key
ERROR_RATE_MISSING_KEY: float = 0.07

# ── Logging ─────────────────────────────────────────────────
LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_LEVEL: int = logging.INFO


def get_logger(name: str) -> logging.Logger:
    """Return a consistently-configured logger."""
    logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
    return logging.getLogger(name)