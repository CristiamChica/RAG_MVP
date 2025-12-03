from sentence_transformers import SentenceTransformer

def load_embedding_model(model_type: str = "general"):
    """Load a ColBERT-X embedding model via SentenceTransformers."""
    if "light" in model_type:
        model_name = "colbert-ir/colbert-x-distil"
    elif "academic" in model_type:
        model_name = "colbert-ir/colbertv2.0"
    else:
        model_name = "colbert-ir/colbert-x-distil"
    print(f"Loading embedding model: {model_name}")
    model = SentenceTransformer(model_name)
    return model

import numpy as np
from tqdm.auto import tqdm

def embed_chunks(model, chunks, batch_size: int = 32):
    """Embed chunks using a ColBERT-X style model."""
    embeddings = model.encode(chunks, batch_size=batch_size,
        convert_to_numpy=True, normalize_embeddings=True,
        show_progress_bar=True)
    return embeddings



