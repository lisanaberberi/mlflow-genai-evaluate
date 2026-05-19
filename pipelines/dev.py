"""
Pipeline: Development Evaluation

Loads SQuAD v2 from HuggingFace, logs dataset lineage, and runs
all custom scorers via mlflow.genai.evaluate().
"""

from __future__ import annotations

import mlflow

from ..config.config import (
    EXPERIMENT_DEV,
    HF_DATASET_PATH,
    N_SAMPLES_DEV,
    TRACKING_URI,
    get_logger,
)
from ..data_loader import load_squad, download_raw_dataset
from ..predict.predict import predict_fn
from ..scorers import ALL_SCORERS

logger = get_logger(__name__)


def run_development_evaluation():
    """
    Full development evaluation workflow:

    1. Configure MLflow experiment
    2. Load SQuAD v2 with HuggingFace dataset lineage
    3. Log dataset as an MLflow input
    4. Run ``mlflow.genai.evaluate()`` with all custom scorers
    """
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_DEV)
    logger.info(f"Experiment: {EXPERIMENT_DEV}")

    #Download + cache dataset locally FIRST
    hf_ds = download_raw_dataset(
        split="validation",
        n_samples=N_SAMPLES_DEV,
    )

    # ── Load dataset ────────────────────────────────────────
    hf_ds, mlflow_hf_dataset, eval_data = load_squad(
        split="validation",
        n_samples=N_SAMPLES_DEV,
    )

    # ── Log dataset lineage ─────────────────────────────────
    with mlflow.start_run(run_name="squad_v2_dataset_registration") as run:
        mlflow.log_input(mlflow_hf_dataset, context="evaluation")
        mlflow.set_tags(
            {
                "dataset_source": "huggingface",
                "dataset_path": HF_DATASET_PATH,
                "dataset_split": "validation",
                "n_samples": str(N_SAMPLES_DEV),
                "task_type": "extractive_qa",
            }
        )
        logger.info(f"Logged dataset lineage — run_id={run.info.run_id}")

    # ── Evaluate ────────────────────────────────────────────
    logger.info(
        f"Running mlflow.genai.evaluate() with {len(ALL_SCORERS)} scorers..."
    )
    results = mlflow.genai.evaluate(
        data=eval_data,
        predict_fn=predict_fn,
        scorers=ALL_SCORERS,
    )

    logger.info("Development evaluation complete!")
    logger.info(f"Results: {results}")
    return results