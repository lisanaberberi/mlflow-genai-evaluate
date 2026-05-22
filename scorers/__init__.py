
"""
Custom MLflow GenAI scorers for evaluating QA model outputs.
 
Code-based scorers (free, no LLM needed):
    json_format_valid   — Validates JSON structure + required 'answer' key
    exact_match         — Normalized exact-match against valid SQuAD answers
    token_f1_score      — Standard SQuAD token-level F1 (0.0 – 1.0)
    answer_from_context — Checks if the answer is grounded (not hallucinated)

DeepEval LLM-judged scorers (requires LLM endpoint + `pip install deepeval`):
    get_deepeval_qa_scorers    — AnswerRelevancy, Faithfulness, Context*, Hallucination, Bias, Toxicity
    get_all_deepeval_scorers   — Same as above (convenience alias)

Custom LLM-judged scorers (requires LLM endpoint, may  use local LLMs.) — answer_relevancy, faithfulness, hallucination,
"""


from .format_scorer import json_format_valid
from .match_scorer import exact_match
from .f1_scorer import token_f1_score
from .grounding_scorer import answer_from_context

from .deepeval_scorer import (
    get_deepeval_qa_scorers,
    get_all_deepeval_scorers,
)
from .llm_judge_scorer import LLM_JUDGE_SCORERS
 


ALL_SCORERS = [
    json_format_valid,
    exact_match,
    token_f1_score,
    answer_from_context,
]

__all__ = [
    "json_format_valid",
    "exact_match",
    "token_f1_score",
    "answer_from_context",
    "get_deepeval_qa_scorers",
    "get_all_deepeval_scorers",
    "LLM_JUDGE_SCORERS",
    "ALL_SCORERS",
]
