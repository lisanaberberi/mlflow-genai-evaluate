"""
Scorer: exact_match

Normalized exact-match against all valid SQuAD answers.
"""

from __future__ import annotations

from typing import Any, Dict, Union

from mlflow.entities import Feedback
from mlflow.genai.scorers import scorer

from ..utils import extract_answer, normalize_text


@scorer
def exact_match(outputs: Union[Dict, str], expectations: Dict[str, Any]) -> Feedback:
    """Check if extracted answer exactly matches any valid answer (normalized)."""
    predicted = extract_answer(outputs)
    norm_predicted = normalize_text(predicted)

    all_valid = expectations.get("all_valid_answers", [])
    expected = expectations.get("expected_response", "")
    targets = all_valid if all_valid else ([expected] if expected else [])

    for target in targets:
        if normalize_text(target) == norm_predicted:
            return Feedback(value="yes", rationale=f"Exact match with: '{target}'")

    return Feedback(
        value="no",
        rationale=(
            f"No exact match. Predicted: '{predicted}' | "
            f"Valid answers: {targets}"
        ),
    )