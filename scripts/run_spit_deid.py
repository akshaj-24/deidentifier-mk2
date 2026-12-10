"""Split SPIT DM transcripts on <STOP>, run RedactOR De-ID, then audit leftovers.

Conversations are the text before the first ``<STOP>``. Identifier notes are the
text after it (a closing ``<STOP>`` is removed). Transcripts with no ``<STOP>``
are rejected. The JSON files in the source folder are the same interviews as
the ``.txt`` files, so each interview is processed once from the text rendering.

De-ID uses the local OpenAI-compatible server (De-ID only; no anonymizer).
After that, de-identified conversations are checked for specific identifying
details that are still written out. Notes are not sent through that check.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from redactor.chunking import chunk_text
from redactor.config import RedactORConfig
from redactor.entities import I2B2_CATEGORIES, get_profile
from redactor.llm.openai_client import OpenAIClient
from redactor.prompts import build_auto_deid_prompt, parse_entity_json
from redactor.replacer import apply_redaction, locate_spans
from redactor.web.server import list_models, pick_gemma

ROOT = Path("/home/akshajs/redactOR")
SRC = Path(
    "/home/akshajs/SPIT_Generation/transcript_generation/transcripts/llama3.3/DM"
)
OUT = ROOT / "SPIT_data"
STOP = "<STOP>"

BASE_URL = "http://localhost:11436/v1"
WORKERS = 24
MAX_WORDS = 256
OVERLAP = 32
PASSES = 2
TEMPERATURE = 0.0
PROFILE = "clinical"

# Residual audit chunks stay well under the server context, including the prompt.
AUDIT_WORDS = 3500
AUDIT_OVERLAP = 150
_LOG_LOCK = threading.Lock()

AUDIT_INSTRUCTIONS = """You are checking a de-identified interview transcript for specific identifying details that are still written out in the words.

Count a detail only when a concrete identifier is still visible. Report that specific leftover information, not a category name and not a vague fact about the person's life.

These count, when the specific value is still written and has not been replaced by a [BRACKET] mask:
- A person's name that is still spelled out. "My brother's name is Mark" counts if Mark is still there. "Dr. Shalu" counts if that name is still there.
- A specific calendar date or date of birth that is still written, such as "December 9, 1968" or "May 16".
- A specific age that is still written as a number, such as "54 years old".
- A specific place that is still named: a street address, city, town, neighbourhood, region, or country used as where someone lives, works, or was born.
- A named school, employer, clinic, hospital, or other organization that is still written.
- A phone number, email address, URL, account number, or record number that is still written.

These do not count:
- Generic facts that name nobody and no specific place, date, or number. "I have a brother", "I am married", "I have two children", "I live with my parents", and "I used to work" do not count.
- A relationship or job with no proper name attached. "My brother", "my wife", and "production engineer" do not count. Only the name, place, date, age, or number that is still attached to that fact counts.
- Diagnoses, symptoms, medications, dosages, treatments, and other clinical content.
- Money amounts, benefit amounts, and durations, such as "$1,200 a month" or "for 10 years".
- Names of laws, regulations, statutes, or policies, such as "BC Protection of Privacy". A regulation is not a person, place, or record.
- Generic wording with no proper name, such as "the medical clinic", "a manufacturing plant", or "the outpatient program".
- Text that is already masked, such as [PERSON], [DATE], [AGE], [LOCATION], or [ORGANIZATION].
- Pronouns and bare role words ("she", "the doctor", "the patient") when no name remains.

Return only a JSON object of this exact shape and nothing else:
{"items": ["leftover specific detail as written", "another leftover specific detail"]}

Each list entry is one distinct leftover detail, copied from the transcript. Do not add entries that fail the rules above. If nothing specific remains, return {"items": []}.
Do not return a count. Do not explain. Do not use markdown."""


def log(message: str) -> None:
    line = time.strftime("%H:%M:%S") + " " + message
    with _LOG_LOCK:
        print(line, flush=True)
        path = OUT / "run.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def percentile(values: List[float], p: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (len(ordered) - 1) * p
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    weight = rank - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def render_json_transcript(messages: list) -> str:
    parts = []
    for message in messages:
        role = str(message.get("role", "")).capitalize()
        content = message.get("content", "")
        parts.append(f"{role}: {content}")
    return "\n\n".join(parts)


def split_one(text: str) -> Optional[Tuple[str, str]]:
    """Return (conversation, note) or None when <STOP> is absent."""
    index = text.find(STOP)
    if index < 0:
        return None
    conversation = text[:index].strip()
    note = text[index + len(STOP):].strip()
    if note.endswith(STOP):
        note = note[: -len(STOP)].strip()
    return conversation, note


def discover(limit: int = 0, only: Optional[List[str]] = None) -> dict:
    """Pair txt/json twins, reject transcripts with no STOP, write the two sets."""
    txt_files = sorted(SRC.glob("*.txt"))
    rejected = []
    mismatches = []
    records = []
    empty_notes = []

    conv_dir = OUT / "conversation"
    note_dir = OUT / "note"
    conv_dir.mkdir(parents=True, exist_ok=True)
    note_dir.mkdir(parents=True, exist_ok=True)

    for txt_path in txt_files:
        stem = txt_path.stem
        raw = txt_path.read_text(encoding="utf-8")
        json_path = txt_path.with_suffix(".json")
        json_same = None
        if json_path.exists():
            try:
                rendered = render_json_transcript(
                    json.loads(json_path.read_text(encoding="utf-8"))
                )
                json_same = rendered == raw
            except (json.JSONDecodeError, OSError, TypeError, AttributeError):
                json_same = False
            if json_same is False:
                mismatches.append(stem)

        parts = split_one(raw)
        if parts is None:
            rejected.append({"id": stem, "source": str(txt_path), "reason": "no <STOP> token"})
            continue
        conversation, note = parts
        (conv_dir / f"{stem}.txt").write_text(conversation + "\n", encoding="utf-8")
        (note_dir / f"{stem}.txt").write_text(
            (note + "\n") if note else "", encoding="utf-8"
        )
        if not note.split():
            empty_notes.append(stem)
        records.append(
            {
                "id": stem,
                "source_txt": str(txt_path),
                "source_json": str(json_path) if json_path.exists() else None,
                "json_matches_txt": json_same,
                "conversation_words": len(conversation.split()),
                "note_words": len(note.split()),
            }
        )

    if only:
        wanted = set(only)
        records = [row for row in records if row["id"] in wanted]
        missing = wanted - {row["id"] for row in records}
        if missing:
            raise SystemExit(f"Unknown or rejected interview ids: {sorted(missing)}")
    if limit:
        records = records[:limit]

    manifest = {
        "source_dir": str(SRC),
        "txt_files": len(txt_files),
        "unique_interviews_with_stop": len(records) if not limit else "limited",
        "rejected": rejected,
        "empty_notes": empty_notes,
        "json_txt_mismatches": mismatches,
        "processed_ids": [row["id"] for row in records],
        "note": (
            "Each interview is stored once. The .json twin is the same dialogue "
            "as the .txt rendering (role labels plus message text), so running "
            "both would double-count the same transcript."
        ),
    }
    # When limited, still record the full reject/mismatch scan but only keep
    # the selected interviews in processed_ids. empty_notes stays the full list
    # from the scan; filter it to the selected ids below.
    if limit or only:
        selected = {row["id"] for row in records}
        manifest["empty_notes"] = [stem for stem in empty_notes if stem in selected]
        manifest["unique_interviews_selected"] = len(records)
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    (OUT / "rejected.json").write_text(
        json.dumps(rejected, indent=2) + "\n", encoding="utf-8"
    )
    log(
        f"split interviews={len(records)} rejected={len(rejected)} "
        f"empty_notes={len(manifest['empty_notes'])} json_mismatches={len(mismatches)}"
    )
    return {"records": records, "manifest": manifest}


def make_client(model: str) -> OpenAIClient:
    return OpenAIClient(
        model=model,
        api_key="not-needed",
        base_url=BASE_URL,
        request_timeout=240.0,
        use_json_mode=True,
    )


def extract_chunk(client: OpenAIClient, registry, text: str) -> Dict[str, List[str]]:
    """Run the paper's multi-pass extraction on one chunk. Chunks are independent."""
    working = text
    found_all: Dict[str, List[str]] = {}
    last_error: Optional[BaseException] = None
    for pass_index in range(PASSES):
        prompt = build_auto_deid_prompt(working, registry, pass_index=pass_index)
        raw = None
        for attempt in range(4):
            try:
                raw = client.complete(prompt, temperature=TEMPERATURE)
            except Exception as exc:  # network / server blips on the SSH tunnel
                last_error = exc
                time.sleep(min(20, 2 ** attempt))
                continue
            if raw and "{" in raw and "}" in raw:
                last_error = None
                break
            last_error = RuntimeError("model response was not a JSON object")
            time.sleep(min(20, 2 ** attempt))
            raw = None
        if raw is None:
            raise RuntimeError(f"chunk extraction failed: {last_error}")

        parsed = parse_entity_json(raw)
        found: Dict[str, List[str]] = {}
        for etype, spans in parsed.items():
            if registry.has(etype) and spans:
                found[etype] = spans
                bucket = found_all.setdefault(etype, [])
                for span in spans:
                    if span not in bucket:
                        bucket.append(span)
        if not found or pass_index + 1 >= PASSES:
            break
        working = apply_redaction(working, found, registry)
    return found_all


def merge_found(parts: Iterable[Dict[str, List[str]]]) -> Dict[str, List[str]]:
    merged: Dict[str, List[str]] = {}
    for part in parts:
        for etype, spans in part.items():
            bucket = merged.setdefault(etype, [])
            for span in spans:
                if span not in bucket:
                    bucket.append(span)
    return merged


def entity_summary(entities: Dict[str, List[str]], registry) -> dict:
    type_counts = {etype: len(spans) for etype, spans in entities.items()}
    categories: Dict[str, int] = {name: 0 for name in I2B2_CATEGORIES}
    categories["OTHER"] = 0
    for etype, count in type_counts.items():
        category = registry.eval_category(etype) or "OTHER"
        categories[category] = categories.get(category, 0) + count
    return {
        "type_counts": type_counts,
        "category_counts": {key: value for key, value in categories.items() if value},
        "span_strings": sum(type_counts.values()),
    }


def deidentify_set(
    kind: str,
    records: List[dict],
    client: OpenAIClient,
    registry,
    workers: int,
) -> None:
    out_dir = OUT / "deid" / kind
    out_dir.mkdir(parents=True, exist_ok=True)
    src_dir = OUT / kind

    pending = []
    for record in records:
        text = (src_dir / f"{record['id']}.txt").read_text(encoding="utf-8")
        if kind == "note" and not text.split():
            continue
        dest = out_dir / f"{record['id']}.json"
        if dest.exists():
            continue
        pending.append({"id": record["id"], "text": text, "words": len(text.split())})

    log(f"deid {kind}: pending={len(pending)} workers={workers}")
    if not pending:
        return

    errors_path = OUT / "deid_errors.jsonl"
    started = time.time()
    chunks_done = 0
    docs_done = 0

    def finalize(state: dict) -> None:
        nonlocal docs_done, chunks_done
        item = state["item"]
        if state.get("error"):
            payload = {
                "id": item["id"],
                "set": kind,
                "error": state["error"],
            }
            with errors_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload) + "\n")
            log(f"deid FAIL {kind} {item['id']}: {state['error']}")
            return

        entities = merge_found(part for part in state["found"] if part)
        redacted = apply_redaction(item["text"], entities, registry)
        spans = locate_spans(item["text"], entities, registry)
        covered = sum(span["end"] - span["start"] for span in spans)
        chars = max(len(item["text"]), 1)
        summary = entity_summary(entities, registry)
        payload = {
            "id": item["id"],
            "set": kind,
            "model": client.model,
            "profile": PROFILE,
            "max_passes": PASSES,
            "max_words": MAX_WORDS,
            "words_in": item["words"],
            "words_out": len(redacted.split()),
            "chars_in": len(item["text"]),
            "num_chunks": state["n"],
            "span_count": len(spans),
            "span_chars": covered,
            "char_coverage": covered / chars,
            **summary,
            "elapsed_sec": round(time.time() - state["t0"], 2),
            "entities": entities,
        }
        (out_dir / f"{item['id']}.txt").write_text(redacted, encoding="utf-8")
        (out_dir / f"{item['id']}.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        docs_done += 1
        chunks_done += state["n"]
        rate = chunks_done / max(time.time() - started, 0.1)
        log(
            f"deid {kind} {docs_done}/{len(pending)} {item['id']} "
            f"chunks={state['n']} spans={len(spans)} "
            f"chunk_rate={rate:.2f}/s"
        )

    executor = ThreadPoolExecutor(max_workers=workers)
    inflight = {}
    queue: List[Tuple[dict, int, str]] = []
    next_doc = 0

    def enqueue_until(target: int) -> None:
        nonlocal next_doc
        while next_doc < len(pending) and len(queue) + len(inflight) < target:
            item = pending[next_doc]
            next_doc += 1
            pieces = chunk_text(item["text"], MAX_WORDS, OVERLAP) if item["text"].strip() else []
            state = {
                "item": item,
                "n": len(pieces),
                "found": [None] * len(pieces),
                "done": 0,
                "t0": time.time(),
                "error": None,
            }
            if not pieces:
                finalize(state)
                continue
            for index, chunk in enumerate(pieces):
                queue.append((state, index, chunk.text))

    def submit_more() -> None:
        while queue and len(inflight) < workers:
            state, index, text = queue.pop(0)
            future = executor.submit(extract_chunk, client, registry, text)
            inflight[future] = (state, index)

    try:
        enqueue_until(workers * 2)
        submit_more()
        while inflight or queue or next_doc < len(pending):
            if not inflight:
                enqueue_until(workers * 2)
                submit_more()
                if not inflight:
                    break
            finished, _ = wait(set(inflight), return_when=FIRST_COMPLETED)
            for future in finished:
                state, index = inflight.pop(future)
                try:
                    state["found"][index] = future.result()
                except Exception as exc:
                    state["error"] = f"{type(exc).__name__}: {exc}"
                    state["found"][index] = {}
                state["done"] += 1
                if state["done"] == state["n"]:
                    finalize(state)
            enqueue_until(workers * 2)
            submit_more()
    finally:
        executor.shutdown(wait=True, cancel_futures=False)

    log(f"deid {kind} finished in {time.time() - started:.0f}s docs={docs_done}")


def parse_audit_items(raw: str) -> Optional[List[str]]:
    """Parse the audit list. Returns None when the response is not that list."""
    if not raw:
        return None
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    data = None
    if start != -1 and end > start:
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            data = None
    if data is None:
        list_start = text.find("[")
        list_end = text.rfind("]")
        if list_start != -1 and list_end > list_start:
            try:
                data = json.loads(text[list_start : list_end + 1])
            except json.JSONDecodeError:
                return None
        else:
            return None
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        items = data.get("items")
        if items is None:
            return None
    else:
        return None
    if not isinstance(items, list):
        return None
    cleaned = []
    for item in items:
        if isinstance(item, str):
            value = item.strip()
        elif isinstance(item, (int, float)):
            value = str(item)
        else:
            return None
        if value:
            cleaned.append(value)
    return cleaned


def audit_text(model: str, text: str) -> Tuple[List[str], int]:
    """Ask Gemma for leftover specific identifiers. Count is len(items)."""
    from openai import OpenAI

    client = OpenAI(base_url=BASE_URL, api_key="not-needed", timeout=300)
    chunks = chunk_text(text, AUDIT_WORDS, AUDIT_OVERLAP) if text.strip() else []
    if not chunks:
        return [], 1
    pieces = [chunk.text for chunk in chunks]
    merged: List[str] = []
    seen = set()
    calls = 0
    for piece in pieces:
        user = (
            "De-identified transcript:\n\n=== TRANSCRIPT ===\n"
            f"{piece}\n=== END TRANSCRIPT ===\n\n"
            "Return the JSON object now."
        )
        parsed = None
        last_error: Optional[BaseException] = None
        for attempt in range(3):
            try:
                response = client.chat.completions.create(
                    model=model,
                    temperature=0,
                    max_tokens=2048,
                    messages=[
                        {"role": "system", "content": AUDIT_INSTRUCTIONS},
                        {"role": "user", "content": user},
                    ],
                )
                raw = response.choices[0].message.content or ""
            except Exception as exc:
                last_error = exc
                time.sleep(min(20, 2 ** attempt))
                continue
            parsed = parse_audit_items(raw)
            if parsed is not None:
                last_error = None
                break
            last_error = RuntimeError("could not parse an items list")
            time.sleep(min(20, 2 ** attempt))
        calls += 1
        if parsed is None:
            raise RuntimeError(f"audit failed: {last_error}")
        # Exact-string dedupe only across chunks. A single response keeps its
        # own length; overlap between chunks would otherwise double-count.
        if len(pieces) == 1:
            merged.extend(parsed)
        else:
            for item in parsed:
                if item not in seen:
                    seen.add(item)
                    merged.append(item)
    return merged, calls


def audit_conversations(records: List[dict], model: str, workers: int) -> None:
    out_dir = OUT / "residual"
    deid_dir = OUT / "deid" / "conversation"
    out_dir.mkdir(parents=True, exist_ok=True)

    pending = []
    for record in records:
        dest = out_dir / f"{record['id']}.json"
        src = deid_dir / f"{record['id']}.txt"
        if dest.exists() or not src.exists():
            continue
        pending.append((record["id"], src.read_text(encoding="utf-8")))

    log(f"residual audit pending={len(pending)} workers={min(workers, 8)}")
    if not pending:
        return

    # Audit calls emit longer, less regular text than De-ID JSON, so keep the
    # batch smaller than the extraction pool.
    pool_size = min(8, workers)
    started = time.time()
    done = 0
    errors_path = OUT / "residual_errors.jsonl"

    def run_one(item: Tuple[str, str]) -> None:
        doc_id, text = item
        try:
            items, calls = audit_text(model, text)
            payload = {
                "id": doc_id,
                "model": model,
                "words": len(text.split()),
                "audit_calls": calls,
                "items": items,
                "count": len(items),
            }
            (out_dir / f"{doc_id}.json").write_text(
                json.dumps(payload, indent=2) + "\n", encoding="utf-8"
            )
        except Exception as exc:
            with errors_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "id": doc_id,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    + "\n"
                )
            log(f"residual FAIL {doc_id}: {exc}")

    with ThreadPoolExecutor(max_workers=pool_size) as executor:
        futures = [executor.submit(run_one, item) for item in pending]
        for future in as_completed(futures):
            future.result()
            done += 1
            if done % 10 == 0 or done == len(pending):
                log(f"residual {done}/{len(pending)} elapsed={time.time() - started:.0f}s")


def _load_jsons(directory: Path) -> List[dict]:
    rows = []
    if not directory.exists():
        return rows
    for path in sorted(directory.glob("*.json")):
        try:
            rows.append(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue
    return rows


def summarize_deid(records: List[dict]) -> dict:
    wanted = {row["id"] for row in records}
    report = {"sets": {}}
    for kind in ("conversation", "note"):
        rows = _load_jsons(OUT / "deid" / kind)
        rows = [row for row in rows if row.get("id") in wanted and "span_count" in row]
        type_totals: Dict[str, int] = {}
        category_totals: Dict[str, int] = {}
        span_counts = []
        coverages = []
        per_1k = []
        words = []
        for row in rows:
            span_counts.append(row["span_count"])
            coverages.append(row["char_coverage"])
            words.append(row["words_in"])
            if row["words_in"]:
                per_1k.append(1000 * row["span_count"] / row["words_in"])
            for etype, count in row.get("type_counts", {}).items():
                type_totals[etype] = type_totals.get(etype, 0) + count
            for category, count in row.get("category_counts", {}).items():
                category_totals[category] = category_totals.get(category, 0) + count
        selected = [row for row in records if kind == "conversation" or row["note_words"] > 0]
        report["sets"][kind] = {
            "documents_expected": len(selected) if kind == "note" else len(records),
            "documents_deidentified": len(rows),
            "words": sum(words),
            "spans_total": sum(span_counts),
            "spans_per_document": _dist(span_counts),
            "spans_per_1000_words": _dist(per_1k),
            "char_coverage": _dist(coverages),
            "documents_with_zero_spans": sum(1 for value in span_counts if value == 0),
            "type_counts": dict(sorted(type_totals.items(), key=lambda kv: -kv[1])),
            "category_counts": dict(
                sorted(category_totals.items(), key=lambda kv: -kv[1])
            ),
        }
    return report


def _dist(values: List[float]) -> dict:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "total": round(sum(values), 4) if not all(isinstance(v, int) for v in values) else sum(values),
        "mean": round(statistics.fmean(values), 4),
        "median": round(statistics.median(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "p90": round(percentile(values, 0.9), 4),
    }


def summarize_residual(records: List[dict]) -> dict:
    wanted = {row["id"] for row in records}
    rows = _load_jsons(OUT / "residual")
    rows = [row for row in rows if row.get("id") in wanted and isinstance(row.get("count"), int)]
    counts = [row["count"] for row in rows]
    rates = [
        1000 * row["count"] / row["words"]
        for row in rows
        if row.get("words")
    ]
    buckets = {"0": 0, "1": 0, "2-3": 0, "4-7": 0, "8-15": 0, "16+": 0}
    for count in counts:
        if count == 0:
            buckets["0"] += 1
        elif count == 1:
            buckets["1"] += 1
        elif count <= 3:
            buckets["2-3"] += 1
        elif count <= 7:
            buckets["4-7"] += 1
        elif count <= 15:
            buckets["8-15"] += 1
        else:
            buckets["16+"] += 1
    zero = sum(1 for count in counts if count == 0)
    return {
        "transcripts_in_set": len(records),
        "transcripts_audited": len(rows),
        "transcripts_with_a_parsed_list": len(rows),
        "total_leftover_items": sum(counts),
        "count_per_transcript": _dist(counts),
        "leftovers_per_1000_words": _dist(rates),
        "transcripts_with_zero_leftovers": zero,
        "share_with_zero_leftovers": round(zero / len(rows), 4) if rows else None,
        "histogram": buckets,
        "per_transcript_counts": [
            {"id": row["id"], "count": row["count"], "words": row.get("words")}
            for row in sorted(rows, key=lambda row: -row["count"])
        ],
    }


def write_metrics(records: List[dict], model: str, manifest: dict) -> dict:
    metrics = {
        "model": model,
        "base_url": BASE_URL,
        "profile": PROFILE,
        "max_passes": PASSES,
        "max_words": MAX_WORDS,
        "chunk_overlap_words": OVERLAP,
        "temperature": TEMPERATURE,
        "anonymize": False,
        "interviews_selected": len(records),
        "rejected_no_stop": len(manifest.get("rejected", [])),
        "empty_notes": len(manifest.get("empty_notes", [])),
        "json_txt_mismatches": manifest.get("json_txt_mismatches", []),
        "deid": summarize_deid(records),
        "residual_identifiable_information": summarize_residual(records),
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def resolve_model() -> str:
    models = list_models(BASE_URL, timeout=10)
    model = pick_gemma(models)
    if not model:
        raise SystemExit(f"No model advertised at {BASE_URL}/models")
    log(f"model={model} advertised={models}")
    return model


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="SPIT DM De-ID run plus leftover audit.")
    parser.add_argument("--limit", type=int, default=0, help="Process only the first N interviews.")
    parser.add_argument("--ids", nargs="*", default=None, help="Process only these interview stems.")
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--skip-deid", action="store_true")
    parser.add_argument("--skip-residual", action="store_true")
    args = parser.parse_args(argv)

    OUT.mkdir(parents=True, exist_ok=True)
    model = resolve_model()
    discovered = discover(limit=args.limit, only=args.ids)
    records = discovered["records"]
    registry = get_profile(PROFILE)
    client = make_client(model)
    # Build the HTTP client once before worker threads start.
    try:
        client.complete('Reply with the JSON object {"ok": true}', temperature=0)
    except Exception as exc:
        log(f"warmup request failed (continuing): {exc}")

    if not args.skip_deid:
        deidentify_set("note", records, client, registry, args.workers)
        deidentify_set("conversation", records, client, registry, args.workers)
        write_metrics(records, model, discovered["manifest"])
        log("wrote de-identification metrics")
    if not args.skip_residual:
        audit_conversations(records, model, args.workers)
    metrics = write_metrics(records, model, discovered["manifest"])
    residual = metrics["residual_identifiable_information"]
    log(
        "metrics interviews="
        f"{metrics['interviews_selected']} residual_audited="
        f"{residual['transcripts_audited']} leftover_items="
        f"{residual['total_leftover_items']}"
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
