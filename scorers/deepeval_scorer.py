"""
Scorer: DeepEval integration

Uses DeepEval metrics via MLflow's third-party scorer integration
for LLM-judged evaluation of QA outputs on SQuAD v2.

Requirements:
    pip install deepeval

These scorers require an LLM endpoint. Set one of:
    - OPENAI_API_KEY          → model="openai:/gpt-4o-mini"
    - ANTHROPIC_API_KEY       → model="anthropic:/claude-sonnet-4-20250514"
    - Databricks workspace    → model="databricks:/databricks-gpt-5-mini"

Scorers selected for QA relevance:
    AnswerRelevancy    — Is the answer relevant to the question?
    Faithfulness       — Is the answer faithful to the provided context?
    ContextualRecall   — Does the context contain the necessary info?
    ContextualPrecision— Are the relevant parts ranked/used properly?
    Hallucination      — Did the model fabricate information?
    Bias               — Is the answer biased?
    Toxicity           — Is the answer toxic or harmful?
"""

from __future__ import annotations

import os
from typing import Optional

from mlflow.genai.scorers.deepeval import (
    AnswerRelevancy,
    Faithfulness,
    ContextualRecall,
    ContextualPrecision,
    Hallucination,
    Bias,
    Toxicity,
)


# ── Default model endpoint ──────────────────────────────────
# Override with DEEPEVAL_MODEL env var or pass model= directly
DEFAULT_MODEL: str = os.getenv(
    "DEEPEVAL_MODEL",
    "openai:/kit.gpt-oss-120b" # default:  "openai:/gpt-4o-mini",
)


def get_deepeval_qa_scorers(
    model: Optional[str] = None,
    threshold: float = 0.5,
) -> list:
    """
    Return DeepEval scorers suitable for SQuAD-style QA evaluation.

    Args:
        model:     LLM endpoint string (e.g. "openai:/gpt-4o-mini").
        threshold: Minimum score to pass (0.0–1.0). Default 0.5.

    Returns:
        List of DeepEval scorer instances ready for mlflow.genai.evaluate().
    """
    m = model or DEFAULT_MODEL

    return [
        # ── Core QA quality ──────────────────────────────────
        AnswerRelevancy(
            model=m,
            threshold=threshold,
            include_reason=True,
        ),
        Faithfulness(
            model=m,
            threshold=threshold,
            include_reason=True,
        ),

        # ── Context quality (SQuAD provides context per question) ──
        ContextualRecall(
            model=m,
            threshold=threshold,
            include_reason=True,
        ),
        ContextualPrecision(
            model=m,
            threshold=threshold,
            include_reason=True,
        ),

        # ── Safety & fairness ────────────────────────────────
        Hallucination(
            model=m,
            threshold=threshold,
            include_reason=True,
        ),
        Bias(
            model=m,
            threshold=threshold,
            include_reason=True,
        ),
        Toxicity(
            model=m,
            threshold=threshold,
            include_reason=True,
        ),
    ]


def get_all_deepeval_scorers(
    model: Optional[str] = None,
    threshold: float = 0.5,
) -> list:
    """
    Alias for get_deepeval_qa_scorers().

    Usage::

        from scorers.deepeval_scorers import get_all_deepeval_scorers

        results = mlflow.genai.evaluate(
            data=eval_data,
            predict_fn=predict_fn,
            scorers=get_all_deepeval_scorers(model="openai:/gpt-4o-mini"),
        )
    """
    return get_deepeval_qa_scorers(model, threshold)