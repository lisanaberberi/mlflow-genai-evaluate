"""
Shared text utilities for scorers.
"""

from __future__ import annotations

import re
import string


def normalize_text(text: str) -> str:
    """
    Normalize text for comparison:
    - lowercase
    - remove articles (a, an, the)
    - strip punctuation
    - collapse whitespace
    """
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = " ".join(text.split())
    return text


def extract_answer(outputs) -> str:
    """
    Best-effort extraction of the answer string from model output,
    whether it is a dict, a JSON string, or a plain string.
    """
    import json

    try:
        parsed = json.loads(outputs) if isinstance(outputs, str) else outputs
        return parsed.get("answer", str(outputs))
    except (json.JSONDecodeError, AttributeError):
        return str(outputs)