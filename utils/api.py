from openai import OpenAI
from dotenv import load_dotenv
import os
from groq import Groq

# local imports
from utils.topk import retrieve_top_k
from utils.masterprompt import build_rag_prompt

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
client = Groq(api_key=api_key)

def call_llm_groq(prompt, model="openai/gpt-oss-120b"):
    """Send a prompt to the Groq LLM API and return the response text."""
    response = client.chat.completions.create(model=model,
        messages=[{"role": "user", "content": prompt}])
    return response

def chat_response(query, emb_model, index, chunks, sources, CACHE_FILE, k: int = 5):
    """Given a user query, retrieve relevant chunks and generate an answer using the LLM."""
    results = retrieve_top_k(query, emb_model, index, chunks, k=k, sources=sources)
    context_chunks = [f"[Source: {source}]\n{chunk}" for (chunk, score, source) in results]
    # Comment if you want to see raw context chunks
    # for i, ctx in enumerate(context_chunks):
    #     print(f"--- Context Chunk {i+1} ---")
    #     print(ctx)
    #     print("-------------------------\n")
    prompt = build_rag_prompt(query, context_chunks, CACHE_FILE, history_limit=5)
    answer = call_llm_groq(prompt)
    return answer

# api_key = os.getenv("OPENAI_API_KEY")
# client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# def call_chatgpt(prompt, model="gpt-3.5-turbo"):
#     """Send a prompt to the ChatGPT API and return the response text."""
    
#     response = client.responses.create(model=model, input=prompt)
#     return response.output_text

