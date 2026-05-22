"""
Shared text utilities for scorers.
"""

from __future__ import annotations

import re
import string


def clean_think_blocks(text: str) -> str:
    """Remove <think>...</think> blocks from model output."""
    return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()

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
        text = outputs if isinstance(outputs, str) else str(outputs)
        text = clean_think_blocks(text)
        parsed = json.loads(text)
        return parsed.get("answer", str(outputs))
    except (json.JSONDecodeError, AttributeError):
        return str(outputs)