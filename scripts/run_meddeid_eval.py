"""Run RedactOR v1 over the MedDeID English synthetic corpus and score it.

Corpus: https://huggingface.co/datasets/stighellemans/meddeid-english-synthetic-corpus
(CC BY 4.0). Gold spans are half-open code-point offsets with labels such as
``Name:Patient`` or ``Contactdetails``.

Phase 1 (``run``) de-identifies each document with the v1 pipeline against the
local OpenAI-compatible server and appends one JSON line per document to
``predictions.jsonl`` (resumable: finished ids are skipped).

Phase 2 (``score``) compares predicted character spans with gold spans:

* Binary token-level P/R/F1: did redaction cover the PHI tokens, type ignored.
  This is the number that matters for privacy.
* Gold-entity leak rate: a gold span is "fully" redacted only if every token in
  it is covered, "partial" if some are, "missed" if none are.
* Type-aware token-level P/R/F1 per i2b2-style category, after mapping both
  taxonomies onto NAME / ID / DATE / AGE / CONTACT / LOCATION / PROFESSION.
* Timing: seconds per note (mean / median / p90 / p95 / max), per 100 words and
  by chunk count, model calls per note, and wall-clock throughput from
  ``run_segments.json`` (one entry per ``run`` invocation).

Flags: ``--parallel`` sends each note's chunks to the model concurrently;
``--no-filter`` and ``--mask-full-span`` restore the original v1 behaviour.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from redactor import RedactOR
from redactor.config import RedactORConfig
from redactor.llm.openai_client import OpenAIClient
from redactor.web.server import list_models, pick_gemma

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("/home/akshajs/meddeid-english-synthetic-corpus/data/train.jsonl")
OUT = ROOT / "MedDeID_data"
BASE_URL = "http://localhost:11436/v1"

# Gold label -> eval category.
GOLD_CAT = {
    "Name": "NAME",
    "ID": "ID",
    "Date": "DATE",
    "Age_Birthdate": "AGE",  # ages *and* birth dates; see AGE_OR_DATE below
    "Contactdetails": "CONTACT",
    "Address_Location": "LOCATION",
    "Organization": "LOCATION",
    "Profession": "PROFESSION",
}

_TOKEN = re.compile(r"\w+", re.UNICODE)


def gold_category(span: dict) -> str:
    return GOLD_CAT[span["label"].split(":", 1)[0]]


def load_docs(limit: int, seed: int) -> List[dict]:
    rows = [json.loads(line) for line in DATA.open(encoding="utf-8")]
    if limit and limit < len(rows):
        # Stratify by locale so en-GB / en-US stay balanced.
        rng = random.Random(seed)
        gb = [r for r in rows if r["document_id"].startswith("en-gb")]
        us = [r for r in rows if r["document_id"].startswith("en-us")]
        rng.shuffle(gb)
        rng.shuffle(us)
        rows = gb[: limit // 2] + us[: limit - limit // 2]
    return rows


# --------------------------------------------------------------------------- run
def run(args) -> None:
    docs = load_docs(args.limit, args.seed)
    pred_path = OUT / args.tag / "predictions.jsonl"
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    done: Set[str] = set()
    if pred_path.exists():
        for line in pred_path.open(encoding="utf-8"):
            rec = json.loads(line)
            if not rec.get("error"):
                done.add(rec["document_id"])
    todo = [d for d in docs if d["document_id"] not in done]

    model = args.model or pick_gemma(list_models(BASE_URL, timeout=10))
    if not model:
        raise SystemExit(f"No model advertised at {BASE_URL}/models")
    cfg = RedactORConfig(model=model, entity_profile=args.profile,
                         max_passes=args.passes, max_words=args.max_words,
                         parallel_chunks=args.parallel,
                         filter_spans=not args.no_filter,
                         mask_value_only=not args.mask_full_span)
    run_config = {
        "model": model, "base_url": BASE_URL, "profile": args.profile,
        "max_passes": args.passes, "max_words": args.max_words,
        "chunk_overlap_words": cfg.chunk_overlap_words,
        "temperature": cfg.temperature, "limit": args.limit, "seed": args.seed,
        "n_docs": len(docs), "parallel_chunks": cfg.parallel_chunks,
        "filter_spans": cfg.filter_spans, "mask_value_only": cfg.mask_value_only,
    }
    cfg_path = pred_path.parent / "run_config.json"
    if done and cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        changed = {k: (old.get(k), v) for k, v in run_config.items() if old.get(k) != v}
        if changed:
            raise SystemExit(
                f"{pred_path} already holds results from different settings "
                f"{changed}; use a new --tag.")
    cfg_path.write_text(json.dumps(run_config, indent=2) + "\n")

    local = threading.local()

    def pipeline() -> RedactOR:
        if not hasattr(local, "p"):
            client = OpenAIClient(model=model, api_key="not-needed",
                                  base_url=BASE_URL, request_timeout=240.0)
            local.p = RedactOR(client=client, config=cfg)
        return local.p

    def work(doc: dict) -> dict:
        t0 = time.time()
        last = None
        for attempt in range(3):
            try:
                res = pipeline().deidentify_text(doc["text"])
                return {
                    "document_id": doc["document_id"],
                    "spans": [{"start": s["start"], "end": s["end"],
                               "type": s["type"], "text": s["text"]}
                              for s in res.spans],
                    "redacted_text": res.redacted_text,
                    # wall time including any retries
                    "seconds": round(time.time() - t0, 2),
                    # time for the successful De-ID attempt
                    "deid_seconds": res.timing["seconds"],
                    "llm_calls": res.timing["llm_calls"],
                    "llm_seconds": res.timing["llm_seconds"],
                    "chunk_seconds": res.timing["chunk_seconds"],
                    "num_chunks": res.num_chunks,
                    "words": len(doc["text"].split()),
                    "attempts": attempt + 1,
                }
            except Exception as exc:  # noqa: BLE001 - logged and retried
                last = exc
                time.sleep(2 * (attempt + 1))
        return {"document_id": doc["document_id"], "error": repr(last)}

    print(f"model={model} docs={len(docs)} todo={len(todo)} workers={args.workers} "
          f"parallel_chunks={cfg.parallel_chunks}", flush=True)
    lock = threading.Lock()
    t0 = time.time()
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    n = errors = 0
    with pred_path.open("a", encoding="utf-8") as fh, \
            ThreadPoolExecutor(args.workers) as pool:
        for fut in as_completed([pool.submit(work, d) for d in todo]):
            rec = fut.result()
            with lock:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                n += 1
                errors += bool(rec.get("error"))
                if n % 50 == 0 or n == len(todo):
                    rate = n / (time.time() - t0)
                    eta = (len(todo) - n) / rate if rate else 0
                    print(f"{n}/{len(todo)} errors={errors} {rate:.2f} doc/s "
                          f"eta={eta / 60:.1f} min", flush=True)

    # One entry per invocation, so resumed runs keep every segment's wall time.
    seg_path = pred_path.parent / "run_segments.json"
    segments = json.loads(seg_path.read_text()) if seg_path.exists() else []
    segments.append({"started": started,
                     "ended": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                     "wall_seconds": round(time.time() - t0, 1),
                     "notes": n, "errors": errors, "workers": args.workers})
    seg_path.write_text(json.dumps(segments, indent=2) + "\n")


# ------------------------------------------------------------------------ timing
def _pct(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def _summary(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"n": 0}
    return {"n": len(values),
            "mean": round(sum(values) / len(values), 2),
            "median": round(_pct(values, 0.5), 2),
            "p90": round(_pct(values, 0.9), 2),
            "p95": round(_pct(values, 0.95), 2),
            "max": round(max(values), 2)}


def timing_report(preds: Dict[str, dict], docs: List[dict], out_dir: Path) -> dict:
    """Per-note De-ID time, by chunk count, plus wall-clock throughput."""
    words = {d["document_id"]: len(d["text"].split()) for d in docs}
    secs, per100, calls = [], [], []
    by_chunks: Dict[int, List[float]] = defaultdict(list)
    for doc_id, rec in preds.items():
        # Older runs only stored "seconds" (wall time incl. retries).
        sec = rec.get("deid_seconds", rec.get("seconds"))
        if sec is None:
            continue
        secs.append(sec)
        per100.append(100 * sec / max(1, words.get(doc_id, 1)))
        if "llm_calls" in rec:
            calls.append(rec["llm_calls"])
        if "num_chunks" in rec:
            by_chunks[rec["num_chunks"]].append(sec)
    report = {
        "seconds_per_note": _summary(secs),
        "seconds_per_100_words": _summary(per100),
        "seconds_per_note_by_chunks": {str(k): _summary(v)
                                       for k, v in sorted(by_chunks.items())},
        "llm_calls_per_note": _summary(calls) if calls else None,
    }
    seg_path = out_dir / "run_segments.json"
    if seg_path.exists():
        segments = json.loads(seg_path.read_text())
        wall = sum(s["wall_seconds"] for s in segments)
        notes = sum(s["notes"] for s in segments)
        report["wall_clock"] = {
            "segments": len(segments), "wall_seconds": round(wall, 1),
            "notes": notes,
            "notes_per_second": round(notes / wall, 3) if wall else None,
            "effective_seconds_per_note": round(wall / notes, 2) if notes else None,
            "workers": sorted({s["workers"] for s in segments}),
        }
    return report


# ------------------------------------------------------------------------- score
def tokens(text: str) -> List[Tuple[int, int]]:
    return [(m.start(), m.end()) for m in _TOKEN.finditer(text)]


def covered(tok: Tuple[int, int], spans: List[Tuple[int, int]]) -> bool:
    s, e = tok
    return any(s < pe and e > ps for ps, pe in spans)


def prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
            "tp": tp, "fp": fp, "fn": fn}


def score(args) -> None:
    from redactor.entities import get_profile

    registry = get_profile(args.profile)
    out_dir = OUT / args.tag
    preds: Dict[str, dict] = {}
    for line in (out_dir / "predictions.jsonl").open(encoding="utf-8"):
        rec = json.loads(line)
        if not rec.get("error"):
            preds[rec["document_id"]] = rec
    docs = [d for d in load_docs(0, 0) if d["document_id"] in preds]

    bin_c = Counter()
    cat_c: Dict[str, Counter] = defaultdict(Counter)
    ent = defaultdict(Counter)  # gold label -> full/partial/missed
    pred_unmapped = Counter()
    fp_examples: Counter = Counter()
    miss_examples: Dict[str, Counter] = defaultdict(Counter)
    locale = defaultdict(Counter)

    for doc in docs:
        text = doc["text"]
        gold = [(s["begin"], s["end"], gold_category(s), s) for s in doc["spans"]]
        pred_all = preds[doc["document_id"]]["spans"]
        pred = []
        for p in pred_all:
            cat = registry.eval_category(p["type"])
            if cat is None:
                pred_unmapped[p["type"]] += 1
            # BIRTH_DATE_TIME vs gold Age_Birthdate: put birth dates under AGE.
            if p["type"] == "BIRTH_DATE_TIME":
                cat = "AGE"
            pred.append((p["start"], p["end"], cat, p))
        pred_spans = [(s, e) for s, e, _, _ in pred]
        gold_spans = [(s, e) for s, e, _, _ in gold]
        loc = "en-GB" if doc["document_id"].startswith("en-gb") else "en-US"

        for tok in tokens(text):
            g = [c for s, e, c, _ in gold if tok[0] < e and tok[1] > s]
            p = [c for s, e, c, _ in pred if tok[0] < e and tok[1] > s]
            ig, ip = bool(g), bool(p)
            key = "tp" if ig and ip else "fp" if ip else "fn" if ig else None
            if key:
                bin_c[key] += 1
                locale[loc][key] += 1
            for c in set(g) | {c for c in p if c}:
                if c in g and c in p:
                    cat_c[c]["tp"] += 1
                elif c in p:
                    cat_c[c]["fp"] += 1
                else:
                    cat_c[c]["fn"] += 1

        for s, e, _c, gs in gold:
            toks = [t for t in tokens(text[s:e])]
            toks = [(s + a, s + b) for a, b in toks]
            hit = sum(covered(t, pred_spans) for t in toks)
            status = ("full" if toks and hit == len(toks)
                      else "partial" if hit else "missed")
            ent[gs["label"]][status] += 1
            if status != "full":
                miss_examples[gs["label"]][gs["text"]] += 1

        for s, e, c, p in pred:
            if not any(s < ge and e > gs_ for gs_, ge in gold_spans):
                fp_examples[f"{p['type']}: {p['text']}"] += 1

    total_ent = Counter()
    for c in ent.values():
        total_ent.update(c)
    n_ent = sum(total_ent.values())

    report = {
        "n_docs": len(docs),
        "binary_token": prf(bin_c["tp"], bin_c["fp"], bin_c["fn"]),
        "binary_token_by_locale": {k: prf(v["tp"], v["fp"], v["fn"])
                                   for k, v in sorted(locale.items())},
        "gold_entities": {
            "total": n_ent,
            "fully_redacted": round(total_ent["full"] / n_ent, 4),
            "partially_redacted": round(total_ent["partial"] / n_ent, 4),
            "missed": round(total_ent["missed"] / n_ent, 4),
        },
        "gold_entities_by_label": {
            lab: {"n": sum(c.values()),
                  "full": round(c["full"] / sum(c.values()), 4),
                  "partial": round(c["partial"] / sum(c.values()), 4),
                  "missed": round(c["missed"] / sum(c.values()), 4)}
            for lab, c in sorted(ent.items(), key=lambda kv: -sum(kv[1].values()))
        },
        "typed_token_by_category": {c: prf(v["tp"], v["fp"], v["fn"])
                                    for c, v in sorted(cat_c.items())},
        "pred_types_without_eval_category": dict(pred_unmapped),
        "top_false_positive_spans": fp_examples.most_common(40),
        "top_leaks_by_label": {lab: c.most_common(8)
                               for lab, c in miss_examples.items()},
        "timing": timing_report(preds, docs, out_dir),
    }
    (out_dir / "scores.json").write_text(json.dumps(report, indent=2,
                                                    ensure_ascii=False) + "\n")
    print(json.dumps({k: report[k] for k in
                      ("n_docs", "binary_token", "binary_token_by_locale",
                       "gold_entities", "gold_entities_by_label",
                       "typed_token_by_category", "timing")}, indent=2))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("phase", choices=["run", "score", "both"])
    ap.add_argument("--limit", type=int, default=0, help="0 = all 6,700 docs")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--tag", default="v1", help="output subfolder")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--model", default=None)
    ap.add_argument("--profile", default="clinical")
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--max-words", type=int, default=256)
    ap.add_argument("--parallel", action="store_true",
                    help="send each note's chunks to the model concurrently")
    ap.add_argument("--no-filter", action="store_true",
                    help="keep DATE spans with no calendar date and short phone "
                         "codes (original v1 behaviour)")
    ap.add_argument("--mask-full-span", action="store_true",
                    help="mask whole extracted spans, label words included "
                         "(original v1 behaviour)")
    args = ap.parse_args(argv)
    if args.phase in ("run", "both"):
        run(args)
    if args.phase in ("score", "both"):
        score(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
