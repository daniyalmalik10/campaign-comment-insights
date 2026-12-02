# Configuration

Part of the [README](../README.md).

All settings are optional and go in `.env` (copy [.env.example](../.env.example)).

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `auto` | `auto` = Gemini, then Ollama; or a single provider |
| `GEMINI_API_KEY` | (none) | without one, `auto` uses Ollama only |
| `GEMINI_MODEL` | `gemini-3.5-flash` | model name |
| `GEMINI_BATCH_SIZE` | `80` | texts per request. The free tier caps requests (about 20 a day), not texts |
| `GEMINI_MAX_RETRIES` | `2` | retries per batch on 429 / 5xx / network errors (Google's `retryDelay` is honoured) |
| `GEMINI_COOLDOWN` | `300` | seconds Gemini is paused after a batch runs out of retries |
| `GEMINI_RPM` | `8` | requests per minute, below the free-tier limit |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server (from Docker: `http://host.docker.internal:11434`) |
| `OLLAMA_MODEL` | `qwen2.5:7b` | local model; must be pulled |
| `OLLAMA_BATCH_SIZE` | `1` | texts per request. Keep 1: in batches of 10 the local model mixed up comment ids |
| `LLM_CONCURRENCY` | `4` | batches in flight at once |
| `DATABASE_URL` | `sqlite:///insights.db` | any SQLAlchemy URL; PostgreSQL works too |
| `OPENFDA_OFFLINE` | off | no openFDA request; use stored data or the saved snapshot |
