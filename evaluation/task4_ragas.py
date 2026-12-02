import json
from pathlib import Path
from knowledge_assistant.qa import KnowledgeAssistant
from knowledge_assistant.config import OPENAI_API_KEY

BASE = Path(__file__).resolve().parents[1]
GOLDEN = BASE / "evaluation" / "golden.jsonl"

def load_golden():
    return [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line.strip()]

if __name__ == "__main__":
    rows = load_golden()
    assistant = KnowledgeAssistant()
    records = []
    for row in rows:
        result = assistant.answer(row["question"])
        records.append({
            "question": row["question"],
            "answer": result["answer"],
            "contexts": [c["text"] for c in result["retrieved"]],
            "ground_truth": row["answer"],
            "answerable": row["answerable"],
            "expected_source": row["source"],
            "actual_sources": [s["source"] for s in result["sources"]],
        })
    output = BASE / "evaluation" / "ragas_results.json"
    output.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Saved pipeline outputs for {len(records)} questions to {output}")

    if not OPENAI_API_KEY:
        print("OPENAI_API_KEY is not configured. RAGAS scoring needs an LLM judge;")
        print("pipeline run completed and saved. Add the key to .env, then rerun.")
        raise SystemExit(0)

    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
        from ragas.llms import LangchainLLMWrapper
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        from ragas.embeddings import LangchainEmbeddingsWrapper

        dataset = Dataset.from_list([{
            "question": r["question"], "answer": r["answer"], "contexts": r["contexts"],
            "ground_truth": r["ground_truth"]
        } for r in records if r["answerable"]])
        evaluator_llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini", temperature=0))
        evaluator_embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings())
        result = evaluate(dataset, metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
                          llm=evaluator_llm, embeddings=evaluator_embeddings)
        print(result)
        (BASE / "evaluation" / "ragas_scores.txt").write_text(str(result), encoding="utf-8")
    except Exception as exc:
        print("RAGAS could not run. Install compatible dependencies and check API quota.")
        print(f"Details: {exc}")
