"""Runnable demo of the RedactOR text De-ID pipeline.

Runs fully offline with the deterministic engine (no API key). To use GPT-4o:

    from redactor import RedactOR, OpenAIClient
    pipeline = RedactOR(client=OpenAIClient(model="gpt-4o"))

Usage:
    python examples/run_demo.py
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from redactor import RedactOR  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def demo_structured_record() -> None:
    print("=" * 72)
    print("DEMO 1: Structured record (reproduces paper Appendix A.9)")
    print("=" * 72)
    with open(os.path.join(HERE, "paper_a9_schema.json"), encoding="utf-8") as fh:
        schema_def = json.load(fh)
    with open(os.path.join(HERE, "paper_a9_record.json"), encoding="utf-8") as fh:
        record = json.load(fh)

    pipeline = RedactOR()
    pipeline.register_schema(schema_def)
    result = pipeline.deidentify_record(record)

    print("\nField processing modes:")
    for field, mode in result.field_modes.items():
        print(f"  {field:12s} -> {mode}")
    print("\nDe-identified record:")
    print(json.dumps(result.record, indent=2))


def demo_free_text() -> None:
    print("\n" + "=" * 72)
    print("DEMO 2: Unstructured psychiatry intake note")
    print("=" * 72)
    with open(os.path.join(HERE, "psychiatry_note.txt"), encoding="utf-8") as fh:
        text = fh.read()

    pipeline = RedactOR()
    result = pipeline.deidentify_text(text)

    print(f"\nChunks: {result.num_chunks}  |  Passes: {result.num_passes}")
    print("\nExtracted entities:")
    print(json.dumps(result.entities, indent=2))
    print("\nRedacted note:\n")
    print(result.redacted_text)


if __name__ == "__main__":
    demo_structured_record()
    demo_free_text()
