import time
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.cache import lookup, store, USE_REDIS
from app.config import GROQ_MODEL, DEFAULT_THRESHOLD, DEFAULT_TTL
from app.llm import call_groq

app = FastAPI(title="CacheMind API", version="0.1.0")

# Simple in-memory metrics for demo
stats = {
    "total_requests": 0,
    "exact_hits": 0,
    "semantic_hits": 0,
    "misses": 0,
    "tokens_saved": 0,
}


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    tenant_id: str = "default"
    model: str = GROQ_MODEL
    similarity_threshold: float = Field(default=DEFAULT_THRESHOLD, ge=0.5, le=1.0)
    ttl_seconds: int = Field(default=DEFAULT_TTL, ge=10)


@app.get("/healthz")
def healthz():
    return {"status": "ok", "redis_connected": USE_REDIS}


@app.get("/metrics")
def metrics():
    hits = stats["exact_hits"] + stats["semantic_hits"]
    total = stats["total_requests"] or 1
    return {**stats, "hit_rate_pct": round((hits / total) * 100, 1)}


@app.post("/v1/chat")
async def chat(req: ChatRequest):
    start = time.perf_counter()
    stats["total_requests"] += 1

    cached = lookup(req.tenant_id, req.model, req.prompt, req.similarity_threshold)
    if cached:
        latency_ms = round((time.perf_counter() - start) * 1000, 1)
        if cached["hit_type"] == "exact":
            stats["exact_hits"] += 1
        else:
            stats["semantic_hits"] += 1
        stats["tokens_saved"] += cached["tokens"]

        return {
            "response": cached["response"],
            "cache_meta": {
                "hit": True,
                "hit_type": cached["hit_type"],
                "similarity_score": cached["similarity_score"],
                "matched_prompt": cached.get("matched_prompt", req.prompt),
                "latency_ms": latency_ms,
                "tokens_saved": cached["tokens"],
            },
        }

    # Cache miss -> call Groq
    stats["misses"] += 1
    try:
        reply, tokens = await call_groq(req.prompt, req.model)
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))

    store(req.tenant_id, req.model, req.prompt, reply, tokens, req.ttl_seconds)
    latency_ms = round((time.perf_counter() - start) * 1000, 1)

    return {
        "response": reply,
        "cache_meta": {
            "hit": False,
            "hit_type": "miss",
            "similarity_score": 0.0,
            "matched_prompt": None,
            "latency_ms": latency_ms,
            "tokens_saved": 0,
        },
    }


app.mount("/", StaticFiles(directory="app/static", html=True), name="static")