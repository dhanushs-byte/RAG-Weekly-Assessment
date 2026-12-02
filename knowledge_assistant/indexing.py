from .config import RAW_DIR, INDEX_FILE
from .document_loader import load_documents
from .chunking import make_chunks
from .embeddings import embed_texts
from .vector_store import VectorStore

def build_index(chunk_size=120, overlap=20):
    docs = load_documents(RAW_DIR)
    if len(docs) < 8:
        raise ValueError(f"Assessment requires at least 8 documents; found {len(docs)}")
    chunks = make_chunks(docs, chunk_size, overlap)
    vectors = embed_texts([c["text"] for c in chunks])
    store = VectorStore(INDEX_FILE)
    if INDEX_FILE.exists():
        store.load()
    before = len(store.chunks)
    store.upsert(chunks, vectors)
    return {"documents": len(docs), "chunks_added_or_updated": len(chunks),
            "chunks_before": before, "chunks_after": len(store.chunks)}

def load_index():
    return VectorStore(INDEX_FILE).load()
