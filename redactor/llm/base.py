"""LLM backend interface.

Auto De-ID treats entity extraction as a single text-in / JSON-out call
(Algorithm 1, line 4: ``R_i <- M(c_i, E)``). Any backend implementing
:meth:`LLMClient.complete` can be plugged in: a hosted model (GPT-4o), a local
OpenAI-compatible server (vLLM/Ollama), or the offline rule-based engine.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class LLMClient(ABC):
    """Abstract entity-extraction backend."""

    @abstractmethod
    def complete(self, prompt: str, *, temperature: float = 0.0) -> str:
        """Return the model's raw text response for ``prompt``.

        The response is expected to be a JSON object mapping entity types to
        lists of extracted spans (see :func:`redactor.prompts.parse_entity_json`).
        """
        raise NotImplementedError
