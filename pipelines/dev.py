"""
Pipeline: Development Evaluation

Loads SQuAD v2 from HuggingFace, logs dataset lineage, and runs
all custom scorers via mlflow.genai.evaluate().
"""

from __future__ import annotations
import os

import mlflow
import random

from datetime import datetime

from ..config.config import (
    EXPERIMENT_DEV,
    HF_DATASET_PATH,
    N_SAMPLES_DEV,
    TRACKING_URI,
    get_logger,
)
from ..data_loader import load_squad, download_raw_dataset
from ..predict.predict import (
    predict_baseline,
    predict_minimax,
    predict_gpt_oss
)
from ..scorers import ALL_SCORERS, get_all_deepeval_scorers, LLM_JUDGE_SCORERS


logger = get_logger(__name__)

mlflow.autolog(log_datasets=False)

def run_development_evaluation(scorer_mode: str = "code"):
    """
    Full development evaluation workflow:

    1. Configure MLflow experiment
    2. Load SQuAD v2 with HuggingFace dataset lineage
    3. Log dataset as an MLflow input
    4. Run ``mlflow.genai.evaluate()`` with all custom scorers
    Args:
        scorer_mode: "code" (default), "deepeval", or "all"
    """
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_DEV)
    logger.info(f"Experiment: {EXPERIMENT_DEV}")

    # ── Select scorers ────────────────────────────────────────
    if scorer_mode == "code":
        scorers = ALL_SCORERS
        logger.info(f"Using {len(scorers)} code-based scorers (no LLM cost)")
    elif scorer_mode == "deepeval":
        scorers = get_all_deepeval_scorers()
        logger.info(f"Using {len(scorers)} DeepEval LLM-judged scorers")
    elif scorer_mode == "custom":
        scorers = LLM_JUDGE_SCORERS
        logger.info(f"Using {len(scorers)} custom LLM-judged scorers")
    elif scorer_mode == "all":
        scorers = ALL_SCORERS + get_all_deepeval_scorers() + LLM_JUDGE_SCORERS
        logger.info(f"Using {len(scorers)} total scorers (code + DeepEval + LLM-Judge)")
    else:
        raise ValueError(
            f"Invalid scorer_mode='{scorer_mode}'. "
            f"Choose from: 'code', 'deepeval', 'custom', 'all'"
        )

    MODELS = {
    "baseline": predict_baseline,
    "minimax_229b": predict_minimax,
    "gpt_oss_120b": predict_gpt_oss,
    }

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

    rand = random.random()

    # Optional: Shuffle and select a subset for development evaluation
    hf_ds = hf_ds.shuffle(seed=random.randint(0, 10**9))
    hf_ds = hf_ds.select(range(N_SAMPLES_DEV))

    dt = datetime.now().strftime("%Y%m%d_%H%M%S")

    # ── Log dataset lineage ─────────────────────────────────
    # ── Parent run: Dataset registration ──────────────────────
    with mlflow.start_run(run_name=f"dataset_reg_{dt}") as parent_run:

        # Log dataset lineage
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

        logger.info(
            f"Logged dataset lineage — parent_run_id={parent_run.info.run_id}"
        )

        # ── Child run: Evaluation ──────────────────────────────
        with mlflow.start_run(
            run_name=f"evaluate_{dt}",
            nested=True,
        ) as child_run:

            logger.info(
                f"Running mlflow.genai.evaluate() with "
                f"{len(ALL_SCORERS)} scorers..."
            )

            all_results = {}

            for model_name, predict_fn in MODELS.items():

                logger.info(f"Running evaluation for model: {model_name}")
            
                with mlflow.start_run(
                    run_name=f"{model_name}_{dt}",
                    nested=True,
                ) as model_run:
                    
                    mlflow.set_tag("judge_model", os.getenv("JUDGE_MODEL"))
                    
                    results = mlflow.genai.evaluate(
                        data=eval_data,
                        predict_fn=predict_fn,
                        scorers=scorers,
                    )

                    # ── log metrics per model ──
                    mlflow.log_dict(
                        results.metrics,
                        f"metrics_{model_name}.json"
                    )

                    # ── optional: log full dataframe ──
                    mlflow.log_dict(
                        results.result_df.to_dict(orient="records"),
                        f"predictions_{model_name}.json"
                    )

                    all_results[model_name] = results.metrics
            
            mlflow.log_dict(all_results, "model_comparison.json")

            logger.info(
                f"Evaluation completed — child_run_id={child_run.info.run_id}"
            )
        # store 4 scoring values as artifact
        metrics = results.metrics
        mlflow.log_dict(metrics, "metrics/all_metrics.json")


    logger.info("Development evaluation complete!")
    logger.info(f"Results: {results}")
    return results