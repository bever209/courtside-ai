"""Thin wrapper around the Gemini API (google-genai). Returns None when no key is set."""

from __future__ import annotations

from courtside import config


def generate(prompt: str, model: str | None = None) -> str | None:
    if not config.has_gemini_key():
        return None
    from google import genai

    client = genai.Client()
    resp = client.models.generate_content(model=model or config.gemini_model(), contents=prompt)
    return resp.text
