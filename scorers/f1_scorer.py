"""
Scorer: token_f1_score

Computes the standard SQuAD token-level F1 between the predicted answer
and the best-matching gold answer.  Returns a numeric 0.0–1.0 score.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Union

from mlflow.entities import Feedback
from mlflow.genai.scorers import scorer

from ..utils import extract_answer, normalize_text


@scorer
def token_f1_score(outputs: Union[Dict, str], expectations: Dict[str, Any]) -> Feedback:
    """Compute max token-level F1 across all valid SQuAD answers."""
    predicted = extract_answer(outputs)

    all_valid = expectations.get("all_valid_answers", [])
    expected = expectations.get("expected_response", "")
    targets = all_valid if all_valid else ([expected] if expected else [])

    # Unanswerable question — score 1.0 if prediction is empty
    if not targets:
        is_correct = normalize_text(predicted) == ""
        return Feedback(
            value=1.0 if is_correct else 0.0,
            rationale=(
                "Unanswerable question — "
                + ("correctly returned empty" if is_correct else "should be empty")
            ),
        )

    pred_tokens = normalize_text(predicted).split()
    best_f1 = 0.0

    for target in targets:
        gold_tokens = normalize_text(target).split()
        common = Counter(pred_tokens) & Counter(gold_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        precision = num_same / len(pred_tokens) if pred_tokens else 0
        recall = num_same / len(gold_tokens) if gold_tokens else 0
        f1 = (
            (2 * precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0
        )
        best_f1 = max(best_f1, f1)

    return Feedback(
        value=round(best_f1, 4),
        rationale=f"Token-level F1={best_f1:.4f} (best across {len(targets)} valid answers)",
    )