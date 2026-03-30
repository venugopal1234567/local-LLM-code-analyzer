"""Ollama LLM wrapper — streaming, non-streaming, with exponential-backoff retry."""

from __future__ import annotations

import logging
import time
from typing import Iterator, List, Optional

import ollama

logger = logging.getLogger(__name__)

_MAX_RETRIES = 3
_BACKOFF_BASE = 2.0  # seconds

# Generation options passed to every ollama.chat call
_OPTIONS = {
    "num_predict": 8192,   # max tokens to generate (default is often 128 or 512)
    "temperature": 0.7,
    "top_p": 0.9,
    "repeat_penalty": 1.1,
}


def _call(model: str, messages: List[dict], stream: bool, attempt: int = 0):
    try:
        return ollama.chat(
            model=model,
            messages=messages,
            stream=stream,
            options=_OPTIONS,
        )
    except Exception as exc:
        if attempt < _MAX_RETRIES - 1:
            wait = _BACKOFF_BASE**attempt
            logger.warning(
                "Ollama error (attempt %d/%d): %s — retrying in %.1fs",
                attempt + 1,
                _MAX_RETRIES,
                exc,
                wait,
            )
            time.sleep(wait)
            return _call(model, messages, stream, attempt + 1)
        raise


def stream_response(model: str, messages: List[dict]) -> Iterator[str]:
    """Yield token strings as they arrive from Ollama."""
    stream = _call(model, messages, stream=True)
    for chunk in stream:
        content = chunk.get("message", {}).get("content", "")
        if content:
            yield content


def complete(model: str, messages: List[dict]) -> str:
    """Blocking completion — returns full response string."""
    resp = _call(model, messages, stream=False)
    return resp.get("message", {}).get("content", "")
