import pickle
from pathlib import Path
import numpy as np

class VectorStore:
    def __init__(self, path: Path):
        self.path = path
        self.chunks = []
        self.vectors = np.empty((0, 0), dtype=np.float32)

    def upsert(self, chunks, vectors):
        # Stable IDs make indexing idempotent: an existing ID is replaced, not duplicated.
        merged = {c["id"]: (c, v) for c, v in zip(self.chunks, self.vectors)}
        for chunk, vector in zip(chunks, vectors):
            merged[chunk["id"]] = (chunk, np.asarray(vector, dtype=np.float32))
        self.chunks = [item[0] for item in merged.values()]
        if merged:
            self.vectors = np.vstack([item[1] for item in merged.values()]).astype(np.float32)
        else:
            self.vectors = np.empty((0, 0), dtype=np.float32)
        self.save()

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("wb") as f:
            pickle.dump({"chunks": self.chunks, "vectors": self.vectors}, f)

    def load(self):
        if not self.path.exists():
            raise FileNotFoundError(f"Index not found: {self.path}. Run scripts/index_documents.py first.")
        with self.path.open("rb") as f:
            data = pickle.load(f)
        self.chunks = data["chunks"]
        self.vectors = data["vectors"]
        return self

    def search(self, query_vector, k=4, department=None, year=None):
        if not self.chunks:
            return []
        scores = self.vectors @ np.asarray(query_vector, dtype=np.float32)
        ranked = np.argsort(scores)[::-1]
        results = []
        for idx in ranked:
            chunk = self.chunks[int(idx)]
            if department and chunk["department"].lower() != department.lower():
                continue
            if year and int(chunk["year"]) != int(year):
                continue
            item = dict(chunk)
            item["score"] = float(scores[idx])
            results.append(item)
            if len(results) >= k:
                break
        return results
