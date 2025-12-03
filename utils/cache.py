from datetime import datetime
import json

def save_query_to_cache(user_query, assistant_response, CACHE_FILE):
    entry = {
        "query": user_query,
        "assistant_response": assistant_response,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

    # Load existing data safely
    if CACHE_FILE.exists():
        try:
            raw = CACHE_FILE.read_text().strip()
            data = json.loads(raw) if raw else []
        except json.JSONDecodeError:
            data = []
    else:
        data = []

    # Append new entry
    data.append(entry)

    # Save back to file
    CACHE_FILE.write_text(json.dumps(data, indent=2))

def load_query_cache(CACHE_FILE):
    if CACHE_FILE.exists():
        try:
            raw = CACHE_FILE.read_text().strip()
            data = json.loads(raw) if raw else []
            return data
        except json.JSONDecodeError:
            return []
    return []