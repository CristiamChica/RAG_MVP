import streamlit as st
import json
from pathlib import Path

### TO DO: 

# ---------------------------------------
# CONFIG
# ---------------------------------------
CACHE_FILE = Path("config/query_cache.json")
from utils.cache import save_query_to_cache

# ---------------------------------------
# Load Model
# ---------------------------------------
import public
# public.main(pdf_paths=[
#     "documents/CristianChicaCVLong.pdf",
#     "documents/Stochastic_Games_with_BM_Paper.pdf",])
public.main(pdf_paths=[
    "documents/ABC_DerechodePeticion_cartilla.pdf",
    "documents/colombia91.pdf",
    "documents/DECRETO_2591_DE_1991.pdf"])


# ---------------------------------------
# Streamlit UI Setup
# ---------------------------------------
st.set_page_config(
    page_title="RAG Chat",
    page_icon="💬",
    layout="centered"
)

st.title("💬 Chatea con tus documentos de leyes")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ---------------------------------------
# Chat Input Box
# ---------------------------------------
user_query = st.chat_input("Ask something...")

if user_query:
    # Save message to UI history
    st.session_state.messages.append({"role": "user", "content": user_query})

    # Display user's message immediately
    with st.chat_message("user"):
        st.markdown(user_query)

    # RAG response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = public.query_rag(user_query, CACHE_FILE)
            st.markdown(answer)

    # Save query to cache file
    save_query_to_cache(user_query, answer, CACHE_FILE)

    # Save assistant response
    st.session_state.messages.append({"role": "assistant", "content": answer})
