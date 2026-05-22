"""
CLI entry point.

Run with:
    python -m mlflow_genai_eval_squad --mode dev
    python -m mlflow_genai_eval_squad --mode dev --scorers deepeval  
    python -m mlflow_genai_eval_squad.main --mode dev --scorers custom  
    python -m mlflow_genai_eval_squad --mode dev --scorers all         
    python -m mlflow_genai_eval_squad --mode traffic
    python -m mlflow_genai_eval_squad --mode monitor
    python -m mlflow_genai_eval_squad --mode all
"""

from __future__ import annotations

import argparse

from .config.config import TRACKING_URI, get_logger
from .pipelines import (
    run_development_evaluation,
    run_production_monitoring,
    simulate_production_traffic,
)

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MLflow GenAI Evaluation Pipeline — SQuAD v2 (HuggingFace)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples
--------
  python -m mlflow_genai_eval_squad --mode dev         # Development evaluation, builtin scorers
  python -m mlflow_genai_eval_squad --mode dev --scorers deepeval      # DeepEval LLM judges (incurs API cost)
  python -m mlflow_genai_eval_squad.main --mode dev --scorers custom    # Custom LLM judges (no cost if using local LLM)
  python -m mlflow_genai_eval_squad --mode dev --scorers all           # Both combined
  python -m mlflow_genai_eval_squad --mode traffic      # Simulate production traffic
  python -m mlflow_genai_eval_squad --mode monitor      # Monitor production traces
  python -m mlflow_genai_eval_squad --mode all  --scorers all # Run the full pipeline
        """,
    )
    parser.add_argument(
        "--mode",
        choices=["dev", "traffic", "monitor", "all"],
        default="dev",
        help="Pipeline stage to run (default: dev)",
    )
    parser.add_argument(
        "--scorers",
        choices=["code", "deepeval", "custom","all"],
        default="code",
        help=(
            "Which scorers to use in dev evaluation. "
            "'code' = free custom scorers, "
            "'deepeval' = LLM-judged (requires API key), "
            "'custom' = your custom LLM-judged scorers, "
            "'all' = both combined. (default: code)"
        ),
    )
    parser.add_argument(
        "--tracking-uri",
        default=None,
        help=f"MLflow tracking server URI (default: {TRACKING_URI})",
    )
    args = parser.parse_args()

    # Allow runtime override of tracking URI
    if args.tracking_uri:
        import mlflow_genai_eval_squad.config as cfg

        cfg.TRACKING_URI = args.tracking_uri

    if args.mode in ("dev", "all"):
        logger.info("=" * 70)
        logger.info("STAGE 1 / 3 — DEVELOPMENT EVALUATION")
        logger.info("=" * 70)
        run_development_evaluation(scorer_mode=args.scorers)

    if args.mode in ("traffic", "all"):
        logger.info("=" * 70)
        logger.info("STAGE 2 / 3 — SIMULATE PRODUCTION TRAFFIC")
        logger.info("=" * 70)
        simulate_production_traffic()

    if args.mode in ("monitor", "all"):
        logger.info("=" * 70)
        logger.info("STAGE 3 / 3 — PRODUCTION MONITORING")
        logger.info("=" * 70)
        run_production_monitoring(scorer_mode=args.scorers)

    

    logger.info("Done! Open your MLflow UI to explore results.")


if __name__ == "__main__":
    main()