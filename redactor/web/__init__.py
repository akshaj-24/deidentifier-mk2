"""Web module: upload a transcript and inspect every De-ID pipeline state."""

from .server import create_server, list_models, pick_gemma, serve

__all__ = ["create_server", "serve", "list_models", "pick_gemma"]
