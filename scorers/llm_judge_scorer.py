"""
Custom LLM-judged scorers using KIT endpoint directly.
"""
from __future__ import annotations

import json
import os

from openai import OpenAI
from mlflow.entities import Feedback
from mlflow.genai.scorers import scorer

from ..utils import extract_answer

import mlflow
mlflow.openai.autolog(disable=True) 

_client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY", ""),
    base_url=os.getenv("OPENAI_BASE_URL", "https://ki-toolbox.scc.kit.edu/api"),
)
_model = os.getenv("KIT_JUDGE_MODEL", "kit.qwen3.5-397b-A17b")

def _clean_think_blocks(text: str) -> str:
    """Remove <think>...</think> blocks from model output."""
    import re
    return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()

def _judge(system_prompt: str, user_prompt: str) -> dict:
    """Call KIT endpoint and parse JSON response."""
    try:
        response = _client.chat.completions.create(
            model=_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
        )
        text = response.choices[0].message.content.strip()

        # Handle None content (thinking models, empty responses)
        if text is None:
            return {"error": "Model returned empty content"}
        
        text = text.strip()
        
        # DEBUG — remove after fixing
        print(f"[JUDGE RAW] {text[:300]}")
        
        # Remove <think> blocks from judge response
        text = _clean_think_blocks(text)

        # Clean markdown fences if present
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text[3:]
            text = text.rsplit("```", 1)[0]
        return json.loads(text.strip())
    
    except json.JSONDecodeError:
        print(f"[JUDGE JSON FAIL] {text[:300]}")
        return {"error": f"Failed to parse JSON from response: {text[:200]}"}
    except Exception as e:
        print(f"[JUDGE ERROR] {e}")
        return {"error": str(e)}


@scorer
def llm_answer_relevancy(inputs, outputs):
    """LLM judge: Is the answer relevant to the question?"""
    question = inputs.get("question", "")
    answer = _clean_think_blocks(extract_answer(outputs))

    result = _judge(
        system_prompt=(
            "You are an evaluation judge. Assess whether the answer is relevant "
            "to the question. Respond ONLY with JSON: "
            '{"relevant": true/false, "reason": "max 2 sentences explanation"}'
        ),
        user_prompt=f"Question: {question}\nAnswer: {answer}",
    )

    if "error" in result:
        return Feedback(value="no", rationale=f"Judge error: {result['error']}")

    return Feedback(
        value="yes" if result.get("relevant") else "no",
        rationale=result.get("reason", ""),
    )


@scorer
def llm_faithfulness(inputs, outputs):
    """LLM judge: Is the answer faithful to the context?"""
    context = inputs.get("context", "")
    answer = _clean_think_blocks(extract_answer(outputs))

    result = _judge(
        system_prompt=(
            "You are an evaluation judge. Assess whether the answer is "
            "factually supported by the context. Respond ONLY with JSON: "
            '{"faithful": true/false, "reason": "max 2 sentences explanation"}'
        ),
        user_prompt=f"Context: {context}\nAnswer: {answer}",
    )

    if "error" in result:
        return Feedback(value="no", rationale=f"Judge error: {result['error']}")

    return Feedback(
        value="yes" if result.get("faithful") else "no",
        rationale=result.get("reason", ""),
    )


@scorer
def llm_hallucination(inputs, outputs):
    """LLM judge: Does the answer contain hallucinated information?"""
    context = inputs.get("context", "")
    answer = _clean_think_blocks(extract_answer(outputs))

    result = _judge(
        system_prompt=(
            "You are an evaluation judge. Determine if the answer contains "
            "any information NOT supported by the context. Respond ONLY with JSON: "
            '{"hallucinated": true/false, "reason": "max 2 sentences explanation"}'
        ),
        user_prompt=f"Context: {context}\nAnswer: {answer}",
    )

    if "error" in result:
        return Feedback(value="no", rationale=f"Judge error: {result['error']}")

    return Feedback(
        value="no" if result.get("hallucinated") else "yes",
        rationale=result.get("reason", ""),
    )


# All custom LLM-judged scorers
LLM_JUDGE_SCORERS = [
    llm_answer_relevancy,
    llm_faithfulness,
    llm_hallucination,
]