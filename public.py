from utils.pdf_reader import load_pdf, clean_text
from utils.chunks import chunk_by_paragraphs, chunk_text
from utils.colpali import load_embedding_model, embed_chunks
from utils.topk import build_faiss_index
from utils.api import chat_response
from pathlib import Path
import streamlit as st
import pickle
import os

# Global RAG components (set after main() initialization)
emb_model = None
index = None
chunks = None
sources = None

CACHE_DIR = Path("config/rag_cache")
CACHE_DIR.mkdir(exist_ok=True)

def _get_cache_path(pdf_paths_tuple, model_type, chunking_technique):
    """Generate a unique cache file name based on PDFs and model type."""
    pdf_names = "_".join([Path(p).stem for p in pdf_paths_tuple])
    cache_file = CACHE_DIR / f"rag_cache_{pdf_names}_{model_type}_{chunking_technique}.pkl"
    return cache_file

def _save_cache(emb_model, index, chunks, sources, cache_path):
    """Serialize and save RAG components to disk."""
    try:
        with open(cache_path, "wb") as f:
            pickle.dump((emb_model, index, chunks, sources), f)
        print(f"Cache saved to: {cache_path}")
    except Exception as e:
        print(f"Failed to save cache: {e}")

def _load_cache(cache_path):
    """Load cached RAG components from disk."""
    try:
        with open(cache_path, "rb") as f:
            emb_model, index, chunks, sources = pickle.load(f)
        print(f"Cache loaded from: {cache_path}")
        return emb_model, index, chunks, sources
    except Exception as e:
        print(f"Failed to load cache: {e}")
        return None

@st.cache_resource
def _build_rag_cached(pdf_paths_tuple, model_type, chunking_technique):
    """Internal cached builder - runs once per unique inputs."""
    cache_path = _get_cache_path(pdf_paths_tuple, model_type, chunking_technique)
    
    # Try to load from disk cache first
    if cache_path.exists():
        print(f"Found local cache, attempting to load...")
        cached_result = _load_cache(cache_path)
        if cached_result is not None:
            return cached_result
    
    print("Building RAG system from scratch...")
    all_chunks = []
    all_sources = []
    
    for pdf_path in pdf_paths_tuple:
        print(f"Loading PDF: {pdf_path}")
        raw_text = load_pdf(pdf_path)
        cleaned_text = clean_text(raw_text)
        
        print(f"Chunking text for: {pdf_path} using technique: {chunking_technique}")
        if chunking_technique == "by_paragraphs":
            doc_chunks = chunk_by_paragraphs(cleaned_text, max_chunk_size=900, overlap_paragraphs=0)
        elif chunking_technique == "fixed_size": 
            doc_chunks = chunk_text(cleaned_text, chunk_size=800, overlap=150)
        
        all_chunks.extend(doc_chunks)
        pdf_name = Path(pdf_path).name
        all_sources.extend([pdf_name] * len(doc_chunks))
    
    print(f"Total chunks across all PDFs: {len(all_chunks)}")
    
    # Load embedding model
    print("Loading embedding model...")
    emb_model = load_embedding_model(model_type)
    
    # Embed all chunks
    print("Embedding chunks...")
    embeddings = embed_chunks(emb_model, all_chunks)
    
    # Build FAISS index
    print("Building FAISS index...")
    index = build_faiss_index(embeddings)
    
    # Save to disk cache for future runs
    _save_cache(emb_model, index, all_chunks, all_sources, cache_path)
    
    return emb_model, index, all_chunks, all_sources

def main(pdf_paths=None, model_type="academic", chunking_technique="by_paragraphs"):
    """Initialize the RAG system by processing PDF, loading embedding model, and building FAISS index."""
    global emb_model, index, chunks, sources
    
    if pdf_paths is None:
        pdf_paths = []
    if isinstance(pdf_paths, str):
        pdf_paths = [pdf_paths]
    
    # Call cached builder with hashable tuple
    emb_model, index, chunks, sources = _build_rag_cached(tuple(pdf_paths), model_type, chunking_technique)
    
    print("Multi-document RAG system initialized and ready for queries!")


def query_rag(user_query, CACHE_FILE):
    """Process a user query using the initialized RAG system."""
    if emb_model is None or index is None or chunks is None:
        raise RuntimeError("RAG system not initialized. Call main() first.")
    
    response = chat_response(user_query, emb_model, index, chunks, sources, CACHE_FILE, k=5)
    return response.choices[0].message.content


# if __name__ == "__main__":
#     # Initialize the RAG system
#     main(pdf_paths="CristianChicaCVLong.pdf")
    
#     # Example queries
#     queries = [
#         "Where did this person do their PhD?",
#         "How many papers has this person published?"
#     ]
    
#     for q in queries:
#         print(f"\nQuery: {q}")
#         answer = query_rag(q)
#         print(f"Answer: {answer}\n")
#         print("-" * 80)