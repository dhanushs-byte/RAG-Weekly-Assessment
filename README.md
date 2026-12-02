# Week 7 – RAG Weekly Assessment

A policy Q&A assistant implementing the four tasks in the Week 7 assessment.

## Features
- Indexing pipeline for 8 policy documents with stable chunk IDs and idempotent upserts
- Sentence Transformer embeddings and cosine vector search
- BM25, vector, hybrid retrieval and Reciprocal Rank Fusion
- Optional cross-encoder reranking and three-variant query rewriting merged with RRF\n- Department/year metadata filtering, including an archived 2022 policy demonstration
- Context token-budget selection and retrieval threshold fallback
- Grounded prompts, source citations and citation validation
- FastAPI `/ask` endpoint protected by an API key
- 15-question golden dataset and optional RAGAS evaluation
- Pytest unit tests

## 1. Setup (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

If Python 3.11 is not installed, install Python 3.11 or 3.12 and reopen VS Code. Select `.venv` using `Ctrl+Shift+P` → `Python: Select Interpreter`.

For first setup, the embedding and reranker models download from Hugging Face. The first run needs internet access.

## 2. Build the index

```powershell
python scripts/index_documents.py
python scripts/index_documents.py
```

Run twice. `chunks_after` should remain unchanged on the second run, demonstrating idempotency.

## 3. Run Task 1

```powershell
python -m evaluation.task1_evaluation
```

The script tests 6 answerable and 4 unanswerable questions with k = 2, 5, 10.

## 4. Run Task 2

```powershell
python -m evaluation.task2_evaluation
```

Compares BM25, vector, hybrid RRF and hybrid + cross-encoder reranking using hit@3. It prints correct-source rank before and after reranking for 10 questions. Actual scores depend on model versions and the supplied documents; example scores in the assessment are not guaranteed.

## 5. Run Task 3

```powershell
python -m evaluation.task3_evaluation
```

Compares basic, context-only and strict citation/refusal prompts. For a meaningful prompt comparison, configure `OPENAI_API_KEY` in `.env`. Without it, the offline extractive fallback is used. Manually inspect five answers and mark each factual claim as supported or unsupported.

## 6. Run Task 4

```powershell
python -m evaluation.task4_ragas
```

The script runs all 15 golden questions and saves `evaluation/ragas_results.json`. With an OpenAI API key and compatible RAGAS dependencies, it also calculates faithfulness, answer relevancy, context precision and context recall. Save scores and classify the three worst questions as retrieval or generation failures. Apply a targeted fix and rerun to create your before/after comparison.

## 7. Run tests

```powershell
pytest -v
```

## 8. Start the API

```powershell
uvicorn api.main:app --reload
```

Open `http://127.0.0.1:8000/docs`. Send `POST /ask` with:

```json
{
  "question": "How many casual leaves do employees receive?",
  "k": 4
}
```

Add request header `x-api-key` using the value of `API_KEY` in `.env`.

## 9. GitHub submission

```powershell
git init
git add .
git status
git commit -m "Complete Week 7 RAG assessment"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/Week7_RAG_Assessment.git
git push -u origin main
```

Never commit `.env`, API keys, passwords, model caches or virtual environments.

## Assessment notes / limitations
- The eight included policy files are synthetic demonstration documents. Replace them with the company-provided policies before presenting factual company answers.
- Text files are treated as page 1. If your source is a PDF, add a PDF parser and preserve its real page numbers.
- The offline generator is extractive and deterministic; it is not an LLM. Use an API key for genuine prompt-version and RAGAS evaluation.
- The cross-encoder model is downloaded separately on first use. If model download fails, the Task 2 / QA scripts fall back to the hybrid ranking.
- RAGAS is an LLM-judge evaluation. Its scores require a working evaluator model and should be reported as measured, never fabricated.
