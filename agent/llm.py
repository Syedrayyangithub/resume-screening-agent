"""Thin wrapper around the Groq LLM API."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")


class LLMError(RuntimeError):
    """Raised when the LLM call fails or returns unusable content."""


def is_configured() -> bool:
    key = os.getenv("GROQ_API_KEY", "").strip()
    return bool(key) and key != "your_groq_api_key_here"


def chat(system: str, user: str, *, temperature: float = 0.2) -> str:
    """Send a system+user chat completion and return assistant text."""
    if not is_configured():
        raise LLMError(
            "GROQ_API_KEY is missing. Copy .env.example to .env and add your key "
            "from https://console.groq.com/keys"
        )

    try:
        from groq import Groq
    except ImportError as exc:
        raise LLMError("groq package not installed. Run: pip install -r requirements.txt") from exc

    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    response = client.chat.completions.create(
        model=DEFAULT_MODEL,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    content = response.choices[0].message.content
    if not content:
        raise LLMError("Empty response from Groq API")
    return content.strip()


def chat_json(system: str, user: str, *, temperature: float = 0.2) -> dict[str, Any]:
    """Call the LLM and parse a JSON object from the reply."""
    raw = chat(system, user, temperature=temperature)
    return parse_json_object(raw)


def parse_json_object(text: str) -> dict[str, Any]:
    """Extract the first JSON object from model output."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise LLMError(f"Could not parse JSON from model output: {text[:200]}")
    data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise LLMError("Model JSON was not an object")
    return data
