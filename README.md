# Cognitive AI Memory Assistant

A chat assistant with long-term memory and a mood. Gradio UI, MongoDB storage, Groq LLM.

## Setup (Windows PowerShell)

1. Get MongoDB: install MongoDB Community Server on your PC, or create a free
   MongoDB Atlas cluster and copy its connection string.
2. Install:

       python -m venv .venv
       .venv\Scripts\Activate.ps1
       pip install -r requirements.txt

3. `copy .env.example .env`, then put your `GROQ_API_KEY` and `MONGODB_URI` in `.env`.
4. Optional, to keep old memories: `python migrate_json.py path\to\memory.json`
5. `python app.py` and open the address it prints (normally http://127.0.0.1:7860).

The first start downloads the embedding model (about 90 MB) once.

## Files

| File | Job |
|---|---|
| `app.py` | Gradio interface |
| `assistant/core.py` | One chat turn |
| `assistant/memory.py` | Save, rank and forget memories |
| `assistant/llm.py` | Replies and fact extraction (Groq) |
| `assistant/emotion.py` | Mood (VADER) |
| `assistant/embeddings.py` | Sentence embeddings (fastembed) |
| `assistant/db.py` | MongoDB |
| `assistant/config.py` | Settings |

## Tests

    pip install pytest
    python -m pytest

## Limits

- One user. Everyone who can open the page shares the same memories.
- Each message makes two Groq calls (reply, then memory), which counts against rate limits.
- Similarity is computed in Python, fine for a few thousand memories.
- Mood scoring (VADER) works on English only.
- Your messages and recalled memories are sent to Groq.
