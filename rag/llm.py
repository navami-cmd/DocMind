"""Pluggable LLM backend. Pick one with environment variables.

LLM_PROVIDER = ollama (default, free, local) | openai | anthropic | none

ollama     : OLLAMA_MODEL (default llama3.2), OLLAMA_HOST (default http://localhost:11434)
openai     : any OpenAI-compatible API (Groq, OpenRouter, Gemini, ...)
             LLM_API_KEY, LLM_MODEL, LLM_BASE_URL (default https://api.groq.com/openai/v1)
anthropic  : LLM_API_KEY, LLM_MODEL (default claude-haiku-5-5)
none       : no written answer, only the matching passages
"""
import os

import requests


def provider_name():
    return os.getenv("LLM_PROVIDER", "ollama").lower()


def generate(prompt):
    """Return the answer text, or None when no LLM is configured."""
    provider = provider_name()

    if provider == "none":
        return None

    if provider == "ollama":
        host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        r = requests.post(
            f"{host}/api/generate",
            json={"model": os.getenv("OLLAMA_MODEL", "llama3.2"), "prompt": prompt,
                  "stream": False, "options": {"temperature": 0.1}},
            timeout=300,
        )
        r.raise_for_status()
        return r.json()["response"].strip()

    if provider == "openai":
        base = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
        r = requests.post(
            f"{base}/chat/completions",
            headers={"Authorization": f"Bearer {os.environ['LLM_API_KEY']}"},
            json={"model": os.getenv("LLM_MODEL", "llama-3.1-8b-instant"),
                  "messages": [{"role": "user", "content": prompt}],
                  "temperature": 0.1, "max_tokens": 800},
            timeout=60,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()

    if provider == "anthropic":
        r = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": os.environ["LLM_API_KEY"],
                     "anthropic-version": "2023-06-01",
                     "content-type": "application/json"},
            json={"model": os.getenv("LLM_MODEL", "claude-haiku-5-5"),
                  "max_tokens": 800, "temperature": 0.1,
                  "messages": [{"role": "user", "content": prompt}]},
            timeout=60,
        )
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json()["content"]).strip()

    raise ValueError(f"Unknown LLM_PROVIDER: {provider}")
