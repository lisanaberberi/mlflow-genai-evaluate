"""
Central configuration for the MLflow GenAI evaluation pipeline.

All magic strings, URIs, and constants live here so that every
module imports from one place.
"""

# export MLFLOW_TRACKING_URI="https://mlflow-stage.dev.ai4eosc.eu"
# export MLFLOW_TRACKING_USERNAME="bd3f4848-aa5d-4d85-926d-cf1eaea24614"
# export MLFLOW_TRACKING_PASSWORD="cxN5VjEtdyx3rmGaF7JY25rU"

from __future__ import annotations

import logging
import os


# ── MLflow ──────────────────────────────────────────────────
TRACKING_URI: str = os.getenv("MLFLOW_TRACKING_URI", "https://mlflow-stage.dev.ai4eosc.eu")

EXPERIMENT_DEV: str = "squad_qa_evaluation"
EXPERIMENT_PROD: str = "squad_qa_production"
EXPERIMENT_SCORERS: str = "squad_qa_scorers"

MODEL_NAME: str = "GenAISquadQAModel"
MODEL_ALIAS: str = "production"

# ── HuggingFace ─────────────────────────────────────────────
HF_DATASET_PATH: str = "rajpurkar/squad_v2"
HF_SPLIT_DEV: str = "validation"
HF_SPLIT_PROD: str = "validation"
N_SAMPLES_DEV: int = 10
N_SAMPLES_PROD: int = 20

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