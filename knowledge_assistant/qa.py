from .config import SIMILARITY_THRESHOLD, TOP_K, CONTEXT_TOKEN_BUDGET
from .embeddings import embed_texts
from .indexing import load_index
from .context_manager import fit_context
from .generation import generate_answer, FALLBACK
from .retrieval import hybrid_search
from .reranking import rerank
from .citations import sources_from_chunks, validate_citations

class KnowledgeAssistant:
    def __init__(self):
        self.store = load_index()

    def retrieve(self, question, k=TOP_K, advanced=True, department=None, year=None):
        if advanced:
            candidates = hybrid_search(question, k=50, department=department, year=year)
            try:
                return rerank(question, candidates, top_n=k)
            except Exception:
                return candidates[:k]
        qv = embed_texts([question])[0]
        return self.store.search(qv, k=k, department=department, year=year)

    def answer(self, question, k=TOP_K, budget=CONTEXT_TOKEN_BUDGET,
               threshold=SIMILARITY_THRESHOLD, prompt_version="strict",
               department=None, year=None):
        chunks = self.retrieve(question, k=max(k, 10), department=department, year=year)
        # Fallback before LLM call: use best available vector similarity.
        qv = embed_texts([question])[0]
        raw = self.store.search(qv, k=1, department=department, year=year)
        if not raw or raw[0]["score"] < threshold:
            return {"answer": FALLBACK, "sources": [], "retrieved": [],
                    "citation_validation": {"citations": [], "invalid": [], "valid": False}}
        selected = fit_context(chunks, budget)[:k]
        answer = generate_answer(question, selected, prompt_version=prompt_version)
        validation = validate_citations(answer, selected)
        return {"answer": answer, "sources": sources_from_chunks(selected),
                "retrieved": selected, "citation_validation": validation}
