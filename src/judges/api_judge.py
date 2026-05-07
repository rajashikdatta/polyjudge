"""API-based judge backend.

Uses the ``openai`` package by default (works for OpenAI and any OpenAI-compatible
endpoint).  If ``litellm`` is installed it will be used automatically when the
model name contains a provider prefix such as ``anthropic/`` or ``together_ai/``.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any

from src.judges.base import BaseJudge

logger = logging.getLogger(__name__)


class APIJudge(BaseJudge):
    """Judge that calls an OpenAI-compatible chat-completion API.

    Primary backend: ``openai`` (pip install openai).
    Multi-provider fallback: ``litellm`` when present and the model name
    contains a '/' provider prefix (e.g. ``anthropic/claude-3-opus``).

    Parameters
    ----------
    api_base:
        Custom base URL for OpenAI-compatible endpoints (Ollama, Together AI, etc.).
    api_key_env:
        Name of the environment variable that holds the API key.
    """

    def __init__(
        self,
        model_name: str,
        api_key_env: str = "OPENAI_API_KEY",
        api_base: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        top_p: float = 1.0,
        retry_attempts: int = 3,
        retry_delay_seconds: float = 2.0,
        timeout_seconds: int = 60,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_name, **kwargs)
        self.api_key_env = api_key_env
        self.api_base = api_base
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.retry_attempts = retry_attempts
        self.retry_delay = retry_delay_seconds
        self.timeout = timeout_seconds

        api_key = os.environ.get(api_key_env)
        if not api_key:
            logger.warning("Environment variable %s is not set", api_key_env)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _call_openai(self, messages: list[dict], **kwargs: Any) -> tuple[str, Any]:
        """Call via the openai package.  Returns (text, raw_response)."""
        import openai

        api_key = os.environ.get(self.api_key_env)
        client = openai.OpenAI(
            api_key=api_key,
            base_url=self.api_base or None,
            timeout=self.timeout,
        )
        response = client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=kwargs.get("temperature", self.temperature),
            max_tokens=kwargs.get("max_tokens", self.max_tokens),
            top_p=kwargs.get("top_p", self.top_p),
        )
        text = response.choices[0].message.content.strip()
        return text, response

    def _call_litellm(self, messages: list[dict], **kwargs: Any) -> tuple[str, Any]:
        """Call via litellm (must be installed separately)."""
        import litellm

        response = litellm.completion(
            model=self.model_name,
            messages=messages,
            temperature=kwargs.get("temperature", self.temperature),
            max_tokens=kwargs.get("max_tokens", self.max_tokens),
            top_p=kwargs.get("top_p", self.top_p),
            timeout=self.timeout,
        )
        text = response.choices[0].message.content.strip()
        return text, response

    def _has_litellm(self) -> bool:
        try:
            import litellm  # noqa: F401
            return True
        except ImportError:
            return False

    def _use_litellm(self) -> bool:
        """Use litellm when model name has a non-openai provider prefix."""
        if "/" not in self.model_name:
            return False
        provider = self.model_name.split("/")[0].lower()
        return provider != "openai" and self._has_litellm()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def generate(self, prompt: str, **kwargs: Any) -> dict:
        messages = [{"role": "user", "content": prompt}]
        last_err: Exception | None = None

        for attempt in range(1, self.retry_attempts + 1):
            try:
                t0 = time.time()
                if self._use_litellm():
                    text, raw = self._call_litellm(messages, **kwargs)
                else:
                    text, raw = self._call_openai(messages, **kwargs)
                latency = time.time() - t0
                return {"text": text, "raw": raw, "latency": latency}
            except Exception as e:
                last_err = e
                logger.warning(
                    "API call attempt %d/%d failed: %s", attempt, self.retry_attempts, e
                )
                if attempt < self.retry_attempts:
                    time.sleep(self.retry_delay * attempt)

        error_msg = f"API call failed after {self.retry_attempts} retries: {last_err}"
        logger.error(error_msg)
        return {"text": error_msg, "raw": None, "latency": 0.0}
