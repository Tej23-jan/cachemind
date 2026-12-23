import httpx
from app.config import GROQ_API_KEY, GROQ_MODEL, GROQ_URL


async def call_groq(prompt: str, model: str | None = None) -> tuple[str, int]:
    """Calls Groq chat completions API and returns (reply_text, total_tokens)."""
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is missing in your .env file.")

    target_model = model or GROQ_MODEL
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": target_model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        res = await client.post(GROQ_URL, headers=headers, json=payload)
        res.raise_for_status()
        data = res.json()

    text = data["choices"][0]["message"]["content"]
    tokens = data.get("usage", {}).get("total_tokens", 0)
    return text, tokens