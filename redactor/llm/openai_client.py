"""OpenAI / OpenAI-compatible backend.

Mirrors the paper's configuration: GPT-4o at ``temperature = 0`` (Appendix
A.3). The same class also drives any OpenAI-compatible endpoint (vLLM, Ollama,
etc.) via ``base_url`` -- useful to reproduce the open-source ablation with
LLaMA-3.2-3B-Instruct (Section 4.7).

The ``openai`` package is imported lazily so the rest of RedactOR works without
it installed.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

from .base import LLMClient


class OpenAIClient(LLMClient):
    def __init__(
        self,
        model: str = "gpt-4o",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        request_timeout: float = 60.0,
        use_json_mode: bool = True,
    ):
        self.model = model
        self.base_url = base_url
        self.request_timeout = request_timeout
        self.use_json_mode = use_json_mode
        self._api_key = api_key or os.getenv("OPENAI_API_KEY")
        self._client = None  # lazily constructed

    def _ensure_client(self):
        if self._client is not None:
            return
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - import guard
            raise ImportError(
                "The 'openai' package is required for OpenAIClient. Install it "
                "with: pip install 'redactor[openai]' (or: pip install openai)."
            ) from exc
        if not self._api_key and not self.base_url:
            raise ValueError(
                "No API key provided. Set OPENAI_API_KEY or pass api_key=..., "
                "or point base_url at a local OpenAI-compatible server."
            )
        self._client = OpenAI(
            api_key=self._api_key or "not-needed",
            base_url=self.base_url,
            timeout=self.request_timeout,
        )

    def complete(
        self,
        prompt: str,
        *,
        temperature: float = 0.0,
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> str:
        self._ensure_client()
        kwargs = dict(
            model=self.model,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        # Most constrained format first; fall back if the server rejects it.
        formats = []
        if json_schema is not None:
            formats.append({
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": json_schema},
            })
        if self.use_json_mode or json_schema is not None:
            formats.append({"type": "json_object"})
        formats.append(None)

        last_exc: Optional[Exception] = None
        for fmt in formats:
            if fmt is None:
                kwargs.pop("response_format", None)
            else:
                kwargs["response_format"] = fmt
            try:
                resp = self._client.chat.completions.create(**kwargs)
                return resp.choices[0].message.content or ""
            except Exception as exc:
                # Some OpenAI-compatible servers reject response_format;
                # retry with a looser one.
                last_exc = exc
        raise last_exc  # type: ignore[misc]
