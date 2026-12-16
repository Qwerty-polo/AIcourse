# SaaS Support Assistant

A FastAPI demo that answers product questions from seven help articles, looks up a demo subscription and opens support tickets on request. It shows two ways to handle the same support conversation. A LangGraph workflow follows explicit routes. A LangChain agent selects tools and remembers previous turns.

## Try the four endpoints

Open [Swagger UI](http://127.0.0.1:8000/docs) after setup. All endpoints use POST. The examples are in Ukrainian, the assistant's response language.

| Endpoint | Example JSON body | What to check |
| --- | --- | --- |
| `/ask` | `{"question":"Скільки діє посилання для скидання пароля?"}` | The article says 30 minutes. Check the source IDs. If retrieval finds no match, the API flags the question for human review. |
| `/workflow` | `{"question":"Який у мене тариф?"}` | The billing route reads the demo Pro subscription and payment history. Product questions use document search instead. |
| `/agent` | `{"thread_id":42,"question":"Створи звернення: не надходить лист для скидання пароля."}` | The agent can save a PostgreSQL ticket and return its ID. Reuse the same thread ID for follow-up questions. |
| `/ask/stream` | `{"question":"Як змінити email?"}` | Read the answer as server-sent events followed by a `done` event. |

## How it works

- **Retrieval.** Gemini embeds each Markdown article as one vector. PostgreSQL uses pgvector with an HNSW index. Search keeps up to two results within the cosine distance threshold. The default threshold is 0.25.
- **Routing.** LangGraph classifies the question using a Pydantic schema, retrieves either documentation or demo billing data, and passes the result to the chat model.
- **Agent.** LangChain exposes tools for search, subscription lookup, payment history and ticket creation. Chat history is kept in memory per thread and resets on restart. Tickets persist in PostgreSQL.
- **Scope.** Billing data is simulated. There is no user authentication. Run the demo locally with sample data. The chat model runs in Ollama, while document and query text goes to the Gemini embedding API.

## Run locally

Use Python 3.14, Docker Compose, a running Ollama instance and a Gemini API key for embeddings. Run these commands from the repository root in PowerShell.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
ollama pull qwen3:1.7b
docker compose up -d db
```

Set `EMBEDDING_API_KEY` in the local `.env`. Wait for PostgreSQL to accept connections on port 55432, then run the following commands.

```powershell
python -m alembic upgrade head
python -m scripts.index_documents
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Indexing skips unchanged articles. Editing an article adds the new text and retains the old version. Use a fresh demo database when replacing the knowledge base. The root `main.py` is an earlier CLI experiment. The API entry point is `app.main:app`.

## Offline checks

```powershell
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

The checks use a stub model and an in-memory SQLite database. They cover billing routing, the no-match fallback, escalation to human review and repeat indexing. They do not measure model accuracy or exercise live PostgreSQL vector search.
