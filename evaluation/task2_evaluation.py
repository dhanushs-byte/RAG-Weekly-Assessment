import time
from knowledge_assistant.indexing import load_index
from knowledge_assistant.retrieval import (bm25_search, vector_search, reciprocal_rank_fusion, rewritten_hybrid_search)
from knowledge_assistant.reranking import rerank

QUESTIONS = [
    ("casual leave entitlement", "leave_policy.txt"),
    ("unused casual leave carry forward", "leave_policy.txt"),
    ("attendance late arrival", "attendance_policy.txt"),
    ("work from home eligibility", "remote_work_policy.txt"),
    ("claiming expense repayment", "reimbursement_policy.txt"),
    ("business trip approval", "travel_policy.txt"),
    ("password security rules", "information_security.txt"),
    ("medical insurance benefits", "employee_benefits.txt"),
    ("annual performance review", "performance_policy.txt"),
    ("how to report a security incident", "information_security.txt"),
    ("employee health coverage", "employee_benefits.txt"),
    ("performance feedback cycle", "performance_policy.txt"),
]

def hit_at_k(results, expected, k=3):
    return int(any(r["source"] == expected for r in results[:k]))

if __name__ == "__main__":
    chunks = load_index().chunks
    methods = {"BM25": 0, "Vector": 0, "Hybrid": 0, "Hybrid+Rerank": 0, "QueryRewrite+RRF": 0}
    total = len(QUESTIONS)
    for question, expected in QUESTIONS:
        bm = bm25_search(question, chunks, 10)
        vec = vector_search(question, 10)
        hy = reciprocal_rank_fusion(bm, vec, limit=10)
        try:
            rr = rerank(question, hy[:50], top_n=5)
        except Exception:
            rr = hy[:5]
        methods["BM25"] += hit_at_k(bm, expected)
        methods["Vector"] += hit_at_k(vec, expected)
        methods["Hybrid"] += hit_at_k(hy, expected)
        methods["Hybrid+Rerank"] += hit_at_k(rr, expected)
        methods["QueryRewrite+RRF"] += hit_at_k(rewritten_hybrid_search(question, 10), expected)
    print("HIT@3 RESULTS")
    for name, hits in methods.items():
        print(f"{name}: {hits}/{total} = {hits/total:.2f}")

    print("\nRERANKING BEFORE/AFTER (10 questions)")
    for question, expected in QUESTIONS[:10]:
        start = time.perf_counter()
        hy = reciprocal_rank_fusion(bm25_search(question, chunks, 50),
                                    vector_search(question, 50), limit=50)
        before = next((i+1 for i, c in enumerate(hy) if c["source"] == expected), None)
        try:
            rr = rerank(question, hy, 5)
        except Exception:
            rr = hy[:5]
        after = next((i+1 for i, c in enumerate(rr) if c["source"] == expected), None)
        print(f"{question}: rank before={before}, after={after}, latency={time.perf_counter()-start:.3f}s")


    print("\\nQUERY REWRITING LATENCY (three alternatives + RRF)")
    for question, expected in QUESTIONS:
        start = time.perf_counter()
        results = rewritten_hybrid_search(question, 10)
        elapsed = time.perf_counter() - start
        print(f"{question}: hit@3={hit_at_k(results, expected)}, latency={elapsed:.3f}s")


    print("\\nMETADATA FILTER DEMONSTRATION")
    unfiltered = vector_search("remote work policy", k=10)
    filtered = vector_search("remote work policy", k=10, department="Operations", year=2026)
    print("Unfiltered sources:", [c["source"] for c in unfiltered])
    print("Filtered current Operations/2026 sources:", [c["source"] for c in filtered])
    print("Archived documents removed:", [c["source"] for c in unfiltered if c["year"] == 2022])
