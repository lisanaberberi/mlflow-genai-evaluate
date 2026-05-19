"""
Scorer: answer_from_context

Verifies the predicted answer overlaps with at least one valid SQuAD answer,
acting as a proxy for grounding (the model isn't hallucinating).
"""

from __future__ import annotations

from typing import Any, Dict, Union

from mlflow.entities import Feedback
from mlflow.genai.scorers import scorer

from ..utils import extract_answer, normalize_text


@scorer
def answer_from_context(
    outputs: Union[Dict, str],
    expectations: Dict[str, Any],
) -> Feedback:
    """Check that the predicted answer is grounded in the valid answers."""
    if not expectations.get("is_answerable", True):
        return Feedback(
            value="yes",
            rationale="Unanswerable question — skipped grounding check.",
        )

    predicted = extract_answer(outputs)
    norm_pred = normalize_text(predicted)

    if not norm_pred:
        return Feedback(
            value="no",
            rationale="Empty prediction for an answerable question.",
        )

    all_valid = expectations.get("all_valid_answers", [])
    for ans in all_valid:
        norm_ans = normalize_text(ans)
        if norm_ans in norm_pred or norm_pred in norm_ans:
            return Feedback(
                value="yes",
                rationale=f"Answer is grounded in valid answer: '{ans}'",
            )

    return Feedback(
        value="no",
        rationale=(
            f"Predicted '{predicted}' does not overlap with "
            f"valid answers: {all_valid}"
        ),
    )