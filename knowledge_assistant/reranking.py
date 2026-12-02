from sentence_transformers import CrossEncoder
from .config import RERANKER_MODEL

_reranker = None

def rerank(query, chunks, top_n=5):
    global _reranker
    if not chunks:
        return []
    if _reranker is None:
        _reranker = CrossEncoder(RERANKER_MODEL)
    pairs = [(query, c["text"]) for c in chunks]
    scores = _reranker.predict(pairs)
    ranked = sorted(zip(chunks, scores), key=lambda x: float(x[1]), reverse=True)
    out = []
    for chunk, score in ranked[:top_n]:
        item = dict(chunk)
        item["rerank_score"] = float(score)
        out.append(item)
    return out
