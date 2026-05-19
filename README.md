# MLflow GenAI Evaluation — SQuAD v2 (HuggingFace)

A modular, production-ready evaluation pipeline for GenAI QA systems using
**MLflow's `mlflow.genai` module** and **HuggingFace's SQuAD v2** dataset.

Based on Joana Mesquita's
[Evaluating Generative AI with MLflow](https://medium.com/@joana.c.mesquita.f/evaluating-generative-ai-with-mlflow-monitoring-in-production-c3ec56a1a42c)
series — upgraded with a real dataset, modular architecture, and richer scorers.

---

## Project Structure

```
mlflow_genai_squad/
├── __init__.py            # Package metadata
├── __main__.py            # CLI entry point (python -m mlflow_genai_squad)
├── config.py              # Central configuration (URIs, constants)
├── data_loader.py         # HuggingFace SQuAD loading + MLflow lineage
├── predict.py             # QA prediction function (swap for real LLM)
├── scorers/
│   ├── __init__.py        # Exports ALL_SCORERS
│   ├── utils.py           # Shared normalize / extract helpers
│   ├── format_scorer.py   # json_format_valid
│   ├── match_scorer.py    # exact_match
│   ├── f1_scorer.py       # token_f1_score (standard SQuAD metric)
│   └── grounding_scorer.py# answer_from_context
└── pipelines/
    ├── __init__.py         # Exports all pipeline functions
    ├── dev.py              # Development evaluation
    ├── traffic.py          # Production traffic simulation + tracing
    └── monitor.py          # Production monitoring
```

---

## Setup

```bash
# 1. Install dependencies
pip install "mlflow[skinny]>=3.5" datasets

# 2. Start MLflow tracking server
mlflow server --host 0.0.0.0 --port 5000
```

---

## Usage

```bash
# Development evaluation (load SQuAD, run 4 scorers)
python -m mlflow_genai_squad --mode dev

# Simulate production traffic (creates traces in MLflow)
python -m mlflow_genai_squad --mode traffic

# Monitor production traces (evaluate with format scorer)
python -m mlflow_genai_squad --mode monitor

# Run all three stages sequentially
python -m mlflow_genai_squad --mode all

# Override tracking URI
python -m mlflow_genai_squad --mode dev --tracking-uri http://my-server:5000
```

Then open **http://localhost:5000** to explore results in the MLflow UI.

---

## Scorers

| Scorer                | What it checks                                         | Output      |
|-----------------------|--------------------------------------------------------|-------------|
| `json_format_valid`   | Valid JSON + required `answer` key                     | yes / no    |
| `exact_match`         | Normalized match against any valid SQuAD answer        | yes / no    |
| `token_f1_score`      | Standard SQuAD token-level F1                          | 0.0 – 1.0   |
| `answer_from_context` | Answer overlaps with gold (not hallucinated)           | yes / no    |

---

## Swapping the Prediction Function

The default `predict.py` uses a naive heuristic. To use a real LLM, edit
`predict.py` and replace the body of `predict_fn` — there's a ready-to-paste
OpenAI snippet in the docstring.

---

## Key Improvements over the Original Article

- **Real dataset** — SQuAD v2 from HuggingFace (answerable + unanswerable Qs)
- **MLflow dataset lineage** — `mlflow.data.from_huggingface()` with digest tracking
- **4 scorers** instead of 2 (format, exact-match, F1, grounding)
- **Modular package** — each concern in its own module, easy to extend
- **Realistic error injection** — simulated malformed JSON and missing keys
- **CLI with modes** — `dev`, `traffic`, `monitor`, `all`