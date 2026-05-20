"""
Pipeline: Production Traffic Simulation

Simulates real user requests against the QA model, generating
MLflow traces that can later be evaluated by the monitoring pipeline.
"""

from __future__ import annotations
from datasets import load_from_disk

import os
import random


import mlflow
from datasets import load_dataset

from ..config.config import (
    EXPERIMENT_PROD,
    HF_DATASET_PATH,
    MODEL_NAME,
    N_SAMPLES_PROD,
    TRACKING_URI,
    get_logger,
)
from ..predict.predict import predict_baseline, predict_gpt_oss, predict_minimax

from pathlib import Path

DATASET_RAW_DIR = Path(__file__).resolve().parents[1] / "datasets" / "raw"
logger = get_logger(__name__)


@mlflow.trace
def handle_user_request(user_id: str, question: str, context: str) -> str:
    """
    Production endpoint with comprehensive MLflow tracing.

    Each invocation generates a trace visible in the MLflow UI with
    user context, environment tags, and error metadata.
    """
    logger.info(f"Processing request — user={user_id}")

    mlflow.update_current_trace(
        tags={
            "user_id": user_id,
            "environment": "production",
            "model_name": MODEL_NAME,
        }
    )

    models = [predict_baseline, predict_minimax, predict_gpt_oss]
    predict_fn = random.choice(models)

    try:
        response = predict_fn(question=question, context=context)
        mlflow.update_current_trace(
            tags={
                "response_length": str(len(response)),
                "processing_successful": "true",
            }
        )
        return response

    except Exception as e:
        logger.error(f"Error for user {user_id}: {e}")
        mlflow.update_current_trace(
            tags={
                "error": "true",
                "error_type": type(e).__name__,
                "error_message": str(e),
            }
        )
        raise


def simulate_production_traffic():
    """
    Load a slice of SQuAD v2 and replay it as production requests,
    creating traced predictions in the production experiment.
    """
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_PROD)
    logger.info(f"Production experiment: {EXPERIMENT_PROD}")

    # ── Load dataset ────────────────────────────────────────

    rand = random.random()

    ds = load_dataset(HF_DATASET_PATH, split="validation")
    ds = ds.shuffle(seed=random.randint(0, 10**9))
    ds = ds.select(range(N_SAMPLES_PROD))

   # ds = load_from_disk(str(DATASET_RAW_DIR / "squad_v2_validation_10"))
    logger.info(f"Simulating {len(ds)} production requests...")

    for i, row in enumerate(ds):
        user_id = f"user_{i:04d}"
        try:
            handle_user_request(
                user_id=user_id,
                question=row["question"],
                context=row["context"],
            )
            logger.info(f"  [{i + 1}/{len(ds)}] user={user_id} — OK")
        except Exception as e:
            logger.warning(f"  [{i + 1}/{len(ds)}] user={user_id} — FAILED: {e}")

    logger.info("Production traffic simulation complete!")