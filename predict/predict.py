"""
Prediction function for the QA pipeline.

Ships with a simple extractive heuristic + simulated errors.
To use a real LLM, replace `predict_fn` with an OpenAI / Anthropic call
(see the docstring inside for a ready-to-paste snippet).
"""

from __future__ import annotations

import json
import random
import re
import os

import mlflow
from openai import OpenAI

from ..config.config import ERROR_RATE_MALFORMED, ERROR_RATE_MISSING_KEY, get_logger

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────
# 1. Baseline heuristic model
# ─────────────────────────────────────────────────────────────

def predict_baseline(question: str, context: str) -> str:
    """
    Generate an answer for *question* given *context*.

    Returns a JSON string: ``{"answer": "...", "confidence": 0.XX}``

    """
    # ── Naive extractive heuristic ──────────────────────────
    sentences = re.split(r"(?<=[.!?])\s+", context)
    q_tokens = set(question.lower().split())

    best_score, best_sentence = -1, ""
    for sent in sentences:
        overlap = len(q_tokens & set(sent.lower().split()))
        if overlap > best_score:
            best_score = overlap
            best_sentence = sent

    answer = best_sentence.strip()[:200]

    # ── Simulate realistic error modes ──────────────────────
    rand = random.random()
    if rand < ERROR_RATE_MALFORMED:
        # Malformed — not valid JSON
        return f"The answer is: {answer}"

    if rand < ERROR_RATE_MALFORMED + ERROR_RATE_MISSING_KEY:
        # Valid JSON but missing the 'answer' key
        return json.dumps({"response": answer, "confidence": 0.5})

    confidence = round(min(best_score / max(len(q_tokens), 1), 1.0), 2)
    return json.dumps({"answer": answer, "confidence": confidence})



client = OpenAI(
    api_key=os.getenv("API_KEY"),
    base_url="https://ki-toolbox.scc.kit.edu/api"
)

# ─────────────────────────────────────────────────────────────
# 2. Minimax model (kit.minimax-m2.7-229b)
# ─────────────────────────────────────────────────────────────
def predict_minimax(question: str, context: str) -> str:
    """
    Make the API call to kit.minimax-m2.7-229b
    """

    response = client.chat.completions.create(
        model="kit.minimax-m2.7-229b",
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer the question using ONLY the context. "
                    'Return JSON: {"answer": "...", "confidence": 0.XX}. '
                    "If unanswerable, return "
                    '{"answer": "", "confidence": 0.0}.'
                ),
            },
            {
                "role": "user",
                "content": f"Context: {context}\\n\\nQuestion: {question}",
            },
        ],
    )
    return response.choices[0].message.content

# ─────────────────────────────────────────────────────────────
# 3. GPT OSS model (kit.gpt-oss-120b)
# ─────────────────────────────────────────────────────────────
def predict_gpt_oss(question: str, context: str) -> str:
    """
    Make the API call to kit.gpt-oss-120b
    """
    response = client.chat.completions.create(
        model="kit.gpt-oss-120b",
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer the question using ONLY the context. "
                    'Return JSON: {"answer": "...", "confidence": 0.XX}. '
                    "If unanswerable, return "
                    '{"answer": "", "confidence": 0.0}.'
                ),
            },
            {
                "role": "user",
                "content": f"Context: {context}\\n\\nQuestion: {question}",
            },
        ],
    )
    return response.choices[0].message.content