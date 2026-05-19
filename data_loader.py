"""
Data loader for HuggingFace SQuAD v2 with MLflow dataset lineage tracking.

Responsibilities:
    • Download / cache SQuAD v2 via `datasets.load_dataset`
    • Wrap it in an `mlflow.data.HuggingFaceDataset` for lineage
    • Build the evaluation-ready list[dict] that mlflow.genai.evaluate() expects
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import mlflow
import mlflow.data
from datasets import Dataset as HFDataset
from datasets import load_dataset

from .config.config import HF_DATASET_PATH, N_SAMPLES_DEV, get_logger

from datasets import load_from_disk
import os

logger = get_logger(__name__)

DATASET_RAW_DIR = os.path.join(
    os.path.dirname(__file__),
    "datasets",
    "raw"
)

def load_squad(
    split: str = "validation",
    n_samples: int = N_SAMPLES_DEV,
) -> Tuple[HFDataset, Any, List[Dict[str, Any]]]:
    """
    Load SQuAD v2 and prepare it for MLflow evaluation.

    Args:
        split:     HuggingFace split name (e.g. "validation", "train").
        n_samples: Number of samples to load.

    Returns:
        hf_ds:             Raw HuggingFace Dataset object.
        mlflow_hf_dataset: mlflow.data.HuggingFaceDataset (for lineage logging).
        eval_data:         list[dict] compatible with mlflow.genai.evaluate().
    """
    logger.info(
        f"Loading SQuAD v2 — split={split}, n_samples={n_samples} "
        f"(path={HF_DATASET_PATH})"
    )
    hf_ds = load_dataset(HF_DATASET_PATH, split=f"{split}[:{n_samples}]")

    # ── MLflow HuggingFaceDataset for lineage ───────────────
    mlflow_hf_dataset = mlflow.data.from_huggingface(
        hf_ds,
        path=HF_DATASET_PATH,
        targets="answers",
        name="squad-v2-validation",
    )
    logger.info(
        f"MLflow HuggingFaceDataset created — "
        f"digest={mlflow_hf_dataset.digest}, name={mlflow_hf_dataset.name}"
    )

    # ── Build evaluation list ───────────────────────────────
    eval_data: List[Dict[str, Any]] = []
    for row in hf_ds:
        answer_texts: List[str] = row["answers"]["text"]
        answers_text = "|".join(answer_texts) # flatten list of answers into a single string for easier evaluation
        expected = answer_texts[0] if answer_texts else ""
        eval_data.append(
            {
                "inputs": {
                    "question": row["question"],
                    "context": row["context"],
                },
                "expectations": {
                    "expected_response": expected,
                    "all_valid_answers": answers_text,
                    "is_answerable": len(answer_texts) > 0,
                },
            }
        )

    answerable = sum(1 for e in eval_data if e["expectations"]["is_answerable"])
    logger.info(
        f"Prepared {len(eval_data)} evaluation samples "
        f"(answerable={answerable}, unanswerable={len(eval_data) - answerable})"
    )
    return hf_ds, mlflow_hf_dataset, eval_data


def download_raw_dataset(split: str, n_samples: int):
    """
    Downloads SQuAD dataset from HuggingFace and stores it locally
    as a raw HF snapshot (if not already cached).
    """

    os.makedirs(DATASET_RAW_DIR, exist_ok=True)

    snapshot_path = os.path.join(
        DATASET_RAW_DIR,
        f"squad_v2_{split}_{n_samples}"
    )

    # If already exists → just load it
    if os.path.exists(snapshot_path):
        logger.info(f"Loading RAW dataset from disk: {snapshot_path}")
        return load_from_disk(snapshot_path)

    # Otherwise download
    logger.info("Downloading dataset from HuggingFace...")
    hf_ds = load_dataset(
        HF_DATASET_PATH,
        split=f"{split}[:{n_samples}]"
    )

    logger.info(f"Saving RAW dataset → {snapshot_path}")
    hf_ds.save_to_disk(snapshot_path)

    return hf_ds