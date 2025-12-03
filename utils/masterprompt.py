from utils.cache import load_query_cache

def build_rag_prompt(query, chunks, CACHE_FILE, history_limit=5):
    """Build a prompt that includes the user's query and the retrieved context."""
    
    history = load_query_cache(CACHE_FILE)
    history = history[-history_limit:]  # Use last history_limit interactions

     # Format history
    history_text = ""
    if history:
        history_text = "\n\n".join([f"Usuario: {h['query']}\n Asistente: {h['assistant_response']}" for h in history])

    # format context chunks
    context_text = "\n\n---\n\n".join(chunks)
    
    prompt = f""" Eres un asistente experto. Usa SOLO:
    1. Historia de la conversacion (para entender referencias anteriores)
    2. Contexto recuperado de documentos (para hechos autorizados)
    
    Si el contexto no contiene la respuesta, di "El documento proporcionado no contiene esta información."

    ### HISTORIA DE LA CONVERSACION:
    {history_text}

    ### CONTEXTO:
    {context_text}

    ### PREGUNTA DEL USUARIO:
    {query}

    ### INSTRUCCIONES PARA RESPONDER:
    - Primero considera la historia de la conversacion para continuidad.
    - Luego usa los chunks dados en el contexto para hechos factuales.
    - Al final, lista una sección de **Fuentes** extraída SOLO de los marcadores [Source:...].

    ### RESPUESTA:
    """
    # print(prompt)
    return prompt

