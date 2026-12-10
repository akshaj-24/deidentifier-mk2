"""A dependency-free HTTP server exposing the RedactOR De-ID pipeline.

Endpoints:
    GET  /                     -> the single-page UI.
    GET  /api/v1/config        -> server defaults + available models (gemma picked).
    POST /api/v1/deidentify    -> run the pipeline (with full trace) on posted text.
    POST /api/v2/deidentify    -> v2 person-centric De-ID: people graph + redaction.

All API routes are versioned under ``/api/<version>/``; see ``API_V1_PREFIX``.

Run via the CLI: ``redactor serve`` (defaults to vLLM on
http://localhost:11436/v1 and auto-selects the gemma model id).
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import List, Optional

from ..config import RedactORConfig
from ..entities import get_profile
from ..llm.deterministic import DeterministicDeIDEngine
from ..llm.openai_client import OpenAIClient
from ..pipeline import RedactOR
from ..v2 import OfflinePersonEngine, PersonDeID, V2Config

_STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

API_V1_PREFIX = "/api/v1"
API_V2_PREFIX = "/api/v2"


@dataclass
class ServerConfig:
    backend: str = "vllm"  # vllm | openai | offline
    base_url: str = "http://localhost:11436/v1"
    model: Optional[str] = None  # auto-detected for vllm/openai if None
    api_key: Optional[str] = None
    profile: str = "clinical"
    max_passes: int = 2
    max_words: int = 256
    temperature: float = 0.0
    parallel_chunks: bool = False
    filter_spans: bool = True
    mask_value_only: bool = True


def list_models(base_url: str, timeout: float = 5.0) -> List[str]:
    """Return the model ids advertised by an OpenAI-compatible ``/models``."""
    url = base_url.rstrip("/") + "/models"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return []
    return [m.get("id") for m in data.get("data", []) if m.get("id")]


def pick_gemma(models: List[str]) -> Optional[str]:
    """Pick the gemma model id (prefer 'gemma4'/'gemma-4'), else first model."""
    if not models:
        return None
    for needle in ("gemma-4", "gemma4", "gemma"):
        for m in models:
            if needle in m.lower():
                return m
    return models[0]


def _build_pipeline(cfg: ServerConfig, overrides: dict) -> RedactOR:
    backend = overrides.get("backend", cfg.backend)
    profile = overrides.get("profile", cfg.profile)
    registry = get_profile(profile)
    model = overrides.get("model") or cfg.model or "gpt-4o"

    config = RedactORConfig(
        max_words=int(overrides.get("max_words", cfg.max_words)),
        max_passes=int(overrides.get("passes", cfg.max_passes)),
        temperature=float(overrides.get("temperature", cfg.temperature)),
        entity_profile=profile,
        model=model,
        parallel_chunks=bool(overrides.get("parallel", cfg.parallel_chunks)),
        filter_spans=bool(overrides.get("filter_spans", cfg.filter_spans)),
        mask_value_only=bool(overrides.get("mask_value_only", cfg.mask_value_only)),
    )

    if backend == "offline":
        client = DeterministicDeIDEngine(registry)
    else:  # vllm / openai (OpenAI-compatible)
        client = OpenAIClient(
            model=model,
            api_key=overrides.get("api_key") or cfg.api_key or "not-needed",
            base_url=overrides.get("base_url") or cfg.base_url,
        )
    return RedactOR(client=client, config=config, registry=registry)


def _build_v2_pipeline(cfg: ServerConfig, overrides: dict) -> PersonDeID:
    backend = overrides.get("backend", cfg.backend)
    config = V2Config(
        max_words=int(overrides.get("max_words", cfg.max_words)),
        max_passes=int(overrides.get("passes", cfg.max_passes)),
        temperature=float(overrides.get("temperature", cfg.temperature)),
        placeholder_style=overrides.get("placeholder_style", "person"),
    )
    if backend == "offline":
        client = OfflinePersonEngine()
    else:  # vllm / openai (OpenAI-compatible)
        client = OpenAIClient(
            model=overrides.get("model") or cfg.model or "gpt-4o",
            api_key=overrides.get("api_key") or cfg.api_key or "not-needed",
            base_url=overrides.get("base_url") or cfg.base_url,
            request_timeout=240.0,
        )
    return PersonDeID(client, config)


class _Handler(BaseHTTPRequestHandler):
    server_config: ServerConfig  # set on the server instance

    def log_message(self, fmt, *args):  # quieter logs
        return

    # -- helpers -------------------------------------------------------------
    def _send_json(self, obj, status=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path, content_type):
        try:
            with open(path, "rb") as fh:
                body = fh.read()
        except OSError:
            self.send_error(404, "Not found")
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _route(self):
        """Request path without query string or trailing slash."""
        return self.path.split("?", 1)[0].rstrip("/") or "/"

    # -- routes --------------------------------------------------------------
    def do_GET(self):
        path = self._route()
        if path in ("/", "/index.html"):
            self._send_file(os.path.join(_STATIC_DIR, "index.html"), "text/html; charset=utf-8")
        elif path == f"{API_V1_PREFIX}/config":
            self._v1_config()
        else:
            self.send_error(404, "Not found")

    def do_POST(self):
        path = self._route()
        if path == f"{API_V1_PREFIX}/deidentify":
            self._v1_deidentify()
        elif path == f"{API_V2_PREFIX}/deidentify":
            self._v2_deidentify()
        else:
            self.send_error(404, "Not found")

    # -- v1 handlers ---------------------------------------------------------
    def _v1_config(self):
        cfg = self.server.server_config
        models = list_models(cfg.base_url) if cfg.backend != "offline" else []
        self._send_json({
            "backend": cfg.backend,
            "base_url": cfg.base_url,
            "model": cfg.model or pick_gemma(models),
            "models": models,
            "profile": cfg.profile,
            "max_passes": cfg.max_passes,
            "max_words": cfg.max_words,
            "temperature": cfg.temperature,
            "parallel": cfg.parallel_chunks,
            "filter_spans": cfg.filter_spans,
            "mask_value_only": cfg.mask_value_only,
        })

    def _read_text_payload(self):
        """Parse a ``{"text": ...}`` JSON body; send a 400 and return None if invalid."""
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        except (ValueError, json.JSONDecodeError):
            self._send_json({"error": "Invalid JSON body"}, status=400)
            return None
        text = payload.get("text", "") if isinstance(payload, dict) else ""
        if not isinstance(text, str) or not text.strip():
            self._send_json({"error": "No transcript text provided"}, status=400)
            return None
        return payload

    def _v1_deidentify(self):
        payload = self._read_text_payload()
        if payload is None:
            return
        text = payload["text"]
        try:
            pipeline = _build_pipeline(self.server.server_config, payload)
            result = pipeline.deidentify_text(text, trace=True)
            self._send_json(result.to_dict())
        except Exception as exc:  # surface backend/connection errors to the UI
            self._send_json({"error": f"{type(exc).__name__}: {exc}"}, status=500)

    # -- v2 handlers ---------------------------------------------------------
    def _v2_deidentify(self):
        payload = self._read_text_payload()
        if payload is None:
            return
        try:
            pipeline = _build_v2_pipeline(self.server.server_config, payload)
            result = pipeline.deidentify(payload["text"], trace=bool(payload.get("trace", False)))
            self._send_json(result.to_dict())
        except Exception as exc:  # surface backend/connection errors
            self._send_json({"error": f"{type(exc).__name__}: {exc}"}, status=500)


def create_server(host: str, port: int, cfg: ServerConfig) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), _Handler)
    httpd.server_config = cfg  # type: ignore[attr-defined]
    return httpd


def serve(host: str = "127.0.0.1", port: int = 8000, cfg: Optional[ServerConfig] = None) -> None:
    cfg = cfg or ServerConfig()
    # Auto-detect the model id for vllm/openai backends.
    if cfg.backend != "offline" and not cfg.model:
        models = list_models(cfg.base_url)
        cfg.model = pick_gemma(models)
        if cfg.model:
            print(f"[redactor] Using model: {cfg.model}")
        else:
            print(f"[redactor] WARNING: no models found at {cfg.base_url}")
    httpd = create_server(host, port, cfg)
    print(f"[redactor] De-ID web UI on http://{host}:{port}  (backend={cfg.backend})")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[redactor] shutting down")
        httpd.shutdown()
