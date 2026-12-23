# CacheMind — Dual-Layer Semantic LLM Caching Gateway

CacheMind is a containerized FastAPI + Redis 8 caching gateway designed to sit in front of LLM-powered applications (such as **Career AI Compass**). It intercepts repeat and semantically similar prompts to cut API latency, lower token usage, and protect rate-limited LLM quotas.

## Benchmark
- **Fresh LLM Call (Groq `openai/gpt-oss-20b`):** `3126.6 ms`
- **L1 Exact Cache Hit (Redis 8):** `0.8 ms` (~3,900× speedup)

## Architecture
- **L1 Exact Cache:** SHA-256 hash lookup (`tenant:model:prompt`) for instant exact-match hits.
- **L2 Semantic Cache:** Local `all-MiniLM-L6-v2` embeddings (via Hugging Face `transformers` + PyTorch) with cosine similarity matching and configurable thresholds.
- **Redis 8 + Graceful Fallback:** Persists cache entries with TTL expiration in Redis 8, with automatic in-memory fallback for lightweight local development.
- **LLM Fallback:** Calls Groq's OpenAI-compatible API (`openai/gpt-oss-20b`) only on cache misses.
- **Observability & Demo UI:** `/metrics` endpoint tracking hit rate and tokens saved, plus a minimal single-page UI displaying live cache-hit badges and latency.

## Project Structure
```text
cachemind/
├── app/
│   ├── main.py              # FastAPI routes (/v1/chat, /metrics, /healthz)
│   ├── cache.py             # L1 exact + L2 semantic caching engine
│   ├── llm.py               # Groq API wrapper
│   ├── config.py            # Environment & threshold settings
│   └── static/index.html    # Minimal demo chat UI
├── tests/
│   └── test_cache.py        # Pytest suite (exact, semantic, false-positive guard)
├── Dockerfile
├── docker-compose.yml       # FastAPI + Redis 8
└── Jenkinsfile              # Automated syntax check, pytest gate & Docker build