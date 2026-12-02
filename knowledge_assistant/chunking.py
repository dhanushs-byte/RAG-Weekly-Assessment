import hashlib
from typing import Dict, List

def chunk_text(text: str, chunk_size: int = 120, overlap: int = 20) -> List[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")
    words = text.split()
    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        piece = words[start:start + chunk_size]
        if piece:
            chunks.append(" ".join(piece))
        if start + chunk_size >= len(words):
            break
    return chunks

def stable_chunk_id(source: str, page: int, text: str) -> str:
    raw = f"{source}|{page}|{text}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:20]

def make_chunks(documents: List[Dict], chunk_size: int = 120, overlap: int = 20) -> List[Dict]:
    output = []
    for doc in documents:
        parts = chunk_text(doc["text"], chunk_size, overlap)
        for i, part in enumerate(parts):
            output.append({
                "id": stable_chunk_id(doc["source"], 1, part),
                "text": part,
                "source": doc["source"],
                "page": 1,
                "department": doc["department"],
                "year": doc["year"],
                "chunk_index": i,
            })
    return output
