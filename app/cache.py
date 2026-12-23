import hashlib
import json
import numpy as np
import redis
import torch
from transformers import AutoTokenizer, AutoModel

from app.config import REDIS_HOST, REDIS_PORT, EMBEDDING_MODEL

# Connects to Redis (falls back gracefully to in-memory if Redis isn't running yet)
try:
    r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)
    r.ping()
    USE_REDIS = True
except Exception:
    r = None
    USE_REDIS = False

_memory_exact: dict[str, dict] = {}
_memory_semantic: list[dict] = []

# Load embedding model directly via HuggingFace transformers (avoids sklearn DLL block on Windows)
MODEL_NAME = f"sentence-transformers/{EMBEDDING_MODEL}" if "/" not in EMBEDDING_MODEL else EMBEDDING_MODEL
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)
model.eval()


def _encode(text: str) -> np.ndarray:
    inputs = tokenizer(text, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    token_embeddings = outputs.last_hidden_state
    attention_mask = inputs["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
    summed = torch.sum(token_embeddings * attention_mask, dim=1)
    counts = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
    vec = (summed / counts)[0].numpy()
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def _hash_prompt(tenant: str, model_name: str, prompt: str) -> str:
    raw = f"{tenant}:{model_name}:{prompt.strip().lower()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def lookup(tenant: str, model_name: str, prompt: str, threshold: float) -> dict | None:
    """Checks L1 exact hash first, then L2 semantic similarity."""
    exact_key = f"cm:exact:{_hash_prompt(tenant, model_name, prompt)}"

    # L1: Exact match
    if USE_REDIS:
        cached = r.get(exact_key)
        if cached:
            entry = json.loads(cached)
            return {"hit_type": "exact", "similarity_score": 1.0, **entry}
    elif exact_key in _memory_exact:
        return {"hit_type": "exact", "similarity_score": 1.0, **_memory_exact[exact_key]}

    # L2: Semantic match
    query_vec = _encode(prompt)
    vec_prefix = f"cm:vec:{tenant}:{model_name}"

    candidates: list[dict] = []
    if USE_REDIS:
        items = r.lrange(vec_prefix, 0, -1)
        candidates = [json.loads(i) for i in items]
    else:
        candidates = [
            c for c in _memory_semantic if c["tenant"] == tenant and c["model"] == model_name
        ]

    best_score = -1.0
    best_entry = None
    for item in candidates:
        cand_vec = np.array(item["embedding"], dtype=np.float32)
        score = _cosine_similarity(query_vec, cand_vec)
        if score > best_score:
            best_score = score
            best_entry = item

    if best_entry and best_score >= threshold:
        return {
            "hit_type": "semantic",
            "similarity_score": round(best_score, 4),
            "matched_prompt": best_entry["prompt"],
            "response": best_entry["response"],
            "tokens": best_entry["tokens"],
        }

    return None


def store(tenant: str, model_name: str, prompt: str, response: str, tokens: int, ttl: int) -> None:
    """Saves response in both L1 exact and L2 semantic cache."""
    exact_key = f"cm:exact:{_hash_prompt(tenant, model_name, prompt)}"
    vec_prefix = f"cm:vec:{tenant}:{model_name}"

    exact_payload = {"prompt": prompt, "response": response, "tokens": tokens}
    vec = _encode(prompt).tolist()
    sem_payload = {
        "tenant": tenant,
        "model": model_name,
        "prompt": prompt,
        "response": response,
        "tokens": tokens,
        "embedding": vec,
    }

    if USE_REDIS:
        r.setex(exact_key, ttl, json.dumps(exact_payload))
        r.rpush(vec_prefix, json.dumps(sem_payload))
        r.expire(vec_prefix, ttl)
    else:
        _memory_exact[exact_key] = exact_payload
        _memory_semantic.append(sem_payload)