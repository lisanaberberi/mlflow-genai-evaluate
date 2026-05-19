"""
Scorer: json_format_valid

Checks that the model output is valid JSON containing the required 'answer' key.
"""

from __future__ import annotations

import json
from typing import Dict, Union

from mlflow.entities import Feedback
from mlflow.genai.scorers import scorer


@scorer
def json_format_valid(outputs: Union[Dict, str]) -> Feedback:
    """Validate that output is parseable JSON with an 'answer' key."""
    try:
        if isinstance(outputs, dict):
            output_json = outputs
        elif isinstance(outputs, str):
            output_json = json.loads(outputs)
        else:
            raise ValueError(f"Unexpected type: {type(outputs)}")
    except Exception as e:
        return Feedback(value="no", rationale=f"Output is not valid JSON: {e}")

    if isinstance(output_json, dict) and "answer" in output_json:
        return Feedback(
            value="yes",
            rationale="Valid JSON with required 'answer' key.",
        )

    keys = list(output_json.keys()) if isinstance(output_json, dict) else "N/A"
    return Feedback(
        value="no",
        rationale=f"JSON missing required 'answer' key. Keys found: {keys}",
    )