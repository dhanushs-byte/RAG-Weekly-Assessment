from rank_bm25 import BM25Okapi
from .embeddings import embed_texts
from .indexing import load_index

def _tokens(text):
    return text.lower().split()

def bm25_search(query, chunks, k=10):
    if not chunks:
        return []
    bm25 = BM25Okapi([_tokens(c["text"]) for c in chunks])
    scores = bm25.get_scores(_tokens(query))
    order = scores.argsort()[::-1][:k]
    out = []
    for i in order:
        item = dict(chunks[int(i)])
        item["bm25_score"] = float(scores[int(i)])
        out.append(item)
    return out

def vector_search(query, k=10, department=None, year=None):
    store = load_index()
    qv = embed_texts([query])[0]
    return store.search(qv, k=k, department=department, year=year)

def reciprocal_rank_fusion(*ranked_lists, k=60, limit=10):
    scores, items = {}, {}
    for results in ranked_lists:
        for rank, item in enumerate(results, start=1):
            cid = item["id"]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            items[cid] = item
    ordered = sorted(scores, key=scores.get, reverse=True)[:limit]
    output = []
    for cid in ordered:
        item = dict(items[cid])
        item["rrf_score"] = scores[cid]
        output.append(item)
    return output

def hybrid_search(query, k=10, department=None, year=None):
    store = load_index()
    all_chunks = store.chunks
    bm = bm25_search(query, all_chunks, k=max(k, 50))
    vec = vector_search(query, k=max(k, 50), department=department, year=year)
    if department or year:
        bm = [c for c in bm if (not department or c["department"].lower() == department.lower())
              and (not year or int(c["year"]) == int(year))]
    return reciprocal_rank_fusion(bm, vec, limit=k)


def rewrite_queries(query):
    """Create three lightweight alternative phrasings for query expansion."""
    q = query.strip()
    return [
        q,
        q.replace("How many", "What is the number of").replace("?", ""),
        q.replace("policy", "guidelines").replace("receive", "get"),
        " ".join(["employee", "company", q]),
    ]

def rewritten_hybrid_search(query, k=10):
    """Retrieve for original + three rewrites and merge rankings with RRF."""
    store = load_index()
    chunks = store.chunks
    rankings = []
    for rewritten in rewrite_queries(query):
        bm = bm25_search(rewritten, chunks, k=50)
        vec = vector_search(rewritten, k=50)
        rankings.extend([bm, vec])
    return reciprocal_rank_fusion(*rankings, limit=k)
