import numpy as np
from sentence_transformers import SentenceTransformer
from .config import EMBEDDING_MODEL

_model = None

def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model

def embed_texts(texts):
    if not texts:
        return np.empty((0, 0), dtype=np.float32)
    vectors = get_model().encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    return np.asarray(vectors, dtype=np.float32)

def cosine_scores(query_vector, matrix):
    if matrix.size == 0:
        return np.array([])
    q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
    return matrix @ q
