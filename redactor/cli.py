"""Command-line interface for RedactOR text De-ID.

Examples:
    # De-identify a note from a file (offline rule-based engine):
    redactor text --input note.txt

    # De-identify from stdin with GPT-4o:
    cat note.txt | redactor text --backend openai --model gpt-4o

    # De-identify a structured record with an inline schema definition:
    redactor record --record record.json --schema schema.json
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Optional

from .config import RedactORConfig
from .entities import get_profile
from .llm.base import LLMClient
from .llm.deterministic import DeterministicDeIDEngine
from .llm.openai_client import OpenAIClient
from .pipeline import RedactOR


def _build_client(args, registry) -> LLMClient:
    if args.backend == "deterministic":
        return DeterministicDeIDEngine(registry)
    if args.backend in ("openai", "local"):
        return OpenAIClient(
            model=args.model,
            api_key=args.api_key,
            base_url=args.base_url,
        )
    raise ValueError(f"Unknown backend: {args.backend}")


def _build_pipeline(args) -> RedactOR:
    config = RedactORConfig(
        max_words=args.max_words,
        max_passes=args.passes,
        temperature=args.temperature,
        entity_profile=args.profile,
        model=args.model,
        parallel_chunks=args.parallel,
        filter_spans=not args.no_filter,
        mask_value_only=not args.mask_full_span,
    )
    registry = get_profile(args.profile)
    client = _build_client(args, registry)
    return RedactOR(client=client, config=config, registry=registry)


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--backend", default="deterministic",
                        choices=["deterministic", "openai", "local"],
                        help="Extraction backend (default: deterministic/offline).")
    parser.add_argument("--model", default="gpt-4o",
                        help="Model name for openai/local backends.")
    parser.add_argument("--api-key", default=None, help="API key (or $OPENAI_API_KEY).")
    parser.add_argument("--base-url", default=None,
                        help="Base URL for a local OpenAI-compatible server.")
    parser.add_argument("--profile", default="clinical",
                        choices=["clinical", "production"],
                        help="PHI/PII entity taxonomy (default: clinical).")
    parser.add_argument("--passes", type=int, default=2, help="Passes p (default: 2).")
    parser.add_argument("--max-words", type=int, default=256,
                        help="Chunk size omega (default: 256).")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="LLM temperature (default: 0).")


def _add_v1_flags(parser: argparse.ArgumentParser) -> None:
    """Options that only affect the v1 Auto De-ID pipeline."""
    parser.add_argument("--parallel", action="store_true",
                        help="Send a note's chunks to the model concurrently.")
    parser.add_argument("--no-filter", action="store_true",
                        help="Keep DATE spans with no calendar date and short "
                             "phone codes (paper behaviour).")
    parser.add_argument("--mask-full-span", action="store_true",
                        help="Mask the whole extracted span, label words "
                             "included (paper behaviour).")


def _read_input(path: Optional[str]) -> str:
    if path and path != "-":
        with open(path, "r", encoding="utf-8") as fh:
            return fh.read()
    return sys.stdin.read()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="redactor",
        description="RedactOR: clinical/psychiatry text de-identification.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_text = sub.add_parser("text", help="De-identify unstructured text.")
    p_text.add_argument("--input", "-i", default="-",
                        help="Input file (default: stdin).")
    p_text.add_argument("--json", action="store_true",
                        help="Emit JSON with redacted text and entities.")
    _add_common(p_text)
    _add_v1_flags(p_text)

    p_rec = sub.add_parser("record", help="De-identify a structured JSON record.")
    p_rec.add_argument("--record", required=True, help="Path to record JSON.")
    p_rec.add_argument("--schema", required=True,
                       help="Path to A.9.1-style schema definition JSON.")
    _add_common(p_rec)
    _add_v1_flags(p_rec)

    p_v2 = sub.add_parser("v2", help="v2 person-centric De-ID (people graph + redaction).")
    p_v2.add_argument("--input", "-i", default="-", help="Input file (default: stdin).")
    p_v2.add_argument("--json", action="store_true",
                      help="Emit the full result (people, mentions, stats) as JSON.")
    p_v2.add_argument("--plain", action="store_true",
                      help="Use [TYPE] masks instead of [TYPE:P#].")
    _add_common(p_v2)

    p_serve = sub.add_parser("serve", help="Launch the De-ID web UI.")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--backend", default="vllm",
                         choices=["vllm", "openai", "offline"],
                         help="Default backend (default: vllm).")
    p_serve.add_argument("--base-url", default="http://localhost:11436/v1",
                         help="OpenAI-compatible base URL (default: vLLM on :11436).")
    p_serve.add_argument("--model", default=None,
                         help="Model id. If omitted, auto-detected from /v1/models "
                              "(prefers a gemma model).")
    p_serve.add_argument("--api-key", default=None)
    p_serve.add_argument("--profile", default="clinical",
                         choices=["clinical", "production"])
    p_serve.add_argument("--passes", type=int, default=2)
    p_serve.add_argument("--max-words", type=int, default=256)
    p_serve.add_argument("--temperature", type=float, default=0.0)
    _add_v1_flags(p_serve)

    args = parser.parse_args(argv)

    if args.command == "serve":
        from .web.server import ServerConfig, serve
        serve(args.host, args.port, ServerConfig(
            backend=args.backend, base_url=args.base_url, model=args.model,
            api_key=args.api_key, profile=args.profile, max_passes=args.passes,
            max_words=args.max_words, temperature=args.temperature,
            parallel_chunks=args.parallel, filter_spans=not args.no_filter,
            mask_value_only=not args.mask_full_span,
        ))
        return 0

    if args.command == "v2":
        from .v2 import OfflinePersonEngine, PersonDeID, V2Config
        client = (OfflinePersonEngine() if args.backend == "deterministic"
                  else OpenAIClient(model=args.model, api_key=args.api_key,
                                    base_url=args.base_url, request_timeout=240.0))
        v2 = PersonDeID(client, V2Config(
            max_words=args.max_words, max_passes=args.passes,
            temperature=args.temperature,
            placeholder_style="plain" if args.plain else "person",
        ))
        result = v2.deidentify(_read_input(args.input))
        if args.json:
            print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(result.redacted_text)
        return 0

    pipeline = _build_pipeline(args)

    if args.command == "text":
        text = _read_input(args.input)
        result = pipeline.deidentify_text(text)
        if args.json:
            print(json.dumps({
                "redacted_text": result.redacted_text,
                "entities": result.entities,
                "num_chunks": result.num_chunks,
                "num_passes": result.num_passes,
                "timing": result.timing,
            }, indent=2))
        else:
            print(result.redacted_text)
        return 0

    if args.command == "record":
        with open(args.record, "r", encoding="utf-8") as fh:
            record = json.load(fh)
        with open(args.schema, "r", encoding="utf-8") as fh:
            definition = json.load(fh)
        schema = pipeline.register_schema(definition)
        result = pipeline.deidentify_record(record, schema=schema)
        print(json.dumps({
            "record": result.record,
            "field_modes": result.field_modes,
            "entities": result.entities,
        }, indent=2))
        return 0

    parser.error("No command given")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
