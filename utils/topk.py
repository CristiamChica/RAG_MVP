import faiss
import numpy as np

def build_faiss_index(embeddings: np.ndarray):
    """Build a FAISS Inner Product index for ColBERT-X embeddings."""
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    return index

def retrieve_top_k(query: str, model, index, chunks, k: int = 5, sources=None):
    """Retrieve top-k chunks using ColBERT-X embeddings.
    
    If `sources` is provided, it must be a list aligned with `chunks`.
    Returns a list of (chunk, score, source) if sources is not None,
    otherwise (chunk, score).
    """
    query_emb = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    scores, idx = index.search(query_emb, k)
    results = []
    for i, score in zip(idx[0], scores[0]):
        if sources is not None:
            results.append((chunks[i], float(score), sources[i]))
        else:
            results.append((chunks[i], float(score)))

    return results


# def retrieve_top_k(query: str, model, index, chunks, k: int = 5):
#     """Retrieve top-k chunks using ColBERT-X embeddings."""
#     query_emb = model.encode([query], convert_to_numpy=True,
#         normalize_embeddings=True)

#     scores, idx = index.search(query_emb, k)
#     results = []
#     for i, score in zip(idx[0], scores[0]):
#         results.append((chunks[i], float(score)))

#     return results
