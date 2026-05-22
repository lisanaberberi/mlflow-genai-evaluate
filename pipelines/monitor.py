"""
Pipeline: Production Monitoring

Retrieves production traces from MLflow, then evaluates them
with the json_format_valid scorer (the one most suitable for
automated production monitoring without ground-truth labels).
"""

from __future__ import annotations
import os

import mlflow

from ..config.config import EXPERIMENT_PROD, TRACKING_URI, get_logger
from ..scorers import json_format_valid, answer_from_context, get_all_deepeval_scorers, LLM_JUDGE_SCORERS

logger = get_logger(__name__)


def run_production_monitoring():
    """
    Monitoring workflow:

    1. Connect to the production experiment
    2. Retrieve traces tagged ``environment=production``
    3. Run ``mlflow.genai.evaluate()`` on the traces
    """
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_PROD)


    # ── Retrieve production traces ──────────────────────────
    logger.info("Searching for production traces...")
    try:
        traces = mlflow.search_traces(
            filter_string="tags.environment = 'production'"
        )
        logger.info(f"Found {len(traces)} production traces")

        if not len(traces):
            logger.warning(
                "No production traces found — "
                "run `--mode traffic` first to generate them."
            )
            return None

    except Exception as e:
        logger.error(f"Failed to search traces: {e}")
        raise


    # ── Evaluate ────────────────────────────────────────────
    logger.info("Running monitoring evaluation on production traces...")
    mlflow.set_tags({
    "pipeline": "monitoring",
    "source": "production_traces",
    "judge_model": os.getenv("JUDGE_MODEL"),
    })

    results = mlflow.genai.evaluate(
        data=traces,
        scorers=[json_format_valid, *LLM_JUDGE_SCORERS],
    )

    logger.info("Production monitoring evaluation complete!")
    logger.info(f"Results: {results}")
    return results