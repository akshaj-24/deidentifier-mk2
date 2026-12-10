"""Run v2 person-centric De-ID on the SPIT conversations and compare with v1.

Reads the conversations v1 already split out (SPIT_data/conversation/*.txt),
runs v2, audits the redacted text with v1's exact leftover-identifier audit,
and writes a v1-vs-v2 comparison. Resumable: finished documents are skipped.

Outputs (SPIT_data/v2/, or --out DIR):
    deid/<id>.json      people, mentions, stats, both redactions
    deid/<id>.txt       redaction with plain [TYPE] masks (what the audit reads)
    residual/<id>.json  leftover audit, same shape as v1's
    compare.json        v1 vs v2 summary
    run.log, errors.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_spit_deid import BASE_URL, audit_text, percentile  # noqa: E402  (v1's audit, unchanged)

from redactor.llm.openai_client import OpenAIClient  # noqa: E402
from redactor.v2 import PersonDeID, V2Config  # noqa: E402
from redactor.web.server import list_models, pick_gemma  # noqa: E402

ROOT = Path("/home/akshajs/redactOR")
SPIT = ROOT / "SPIT_data"
SRC = SPIT / "conversation"
V1_DEID = SPIT / "deid" / "conversation"
V1_RESIDUAL = SPIT / "residual"
OUT = SPIT / "v2"
DEID = OUT / "deid"
RESIDUAL = OUT / "residual"

_LOCK = threading.Lock()


def log(msg: str) -> None:
    line = time.strftime("%H:%M:%S") + " " + msg
    with _LOCK:
        print(line, flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / "run.log").open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def record_error(doc_id: str, stage: str, exc: BaseException) -> None:
    with _LOCK, (OUT / "errors.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"id": doc_id, "stage": stage, "error": f"{type(exc).__name__}: {exc}"}) + "\n")
    log(f"{stage} FAIL {doc_id}: {exc}")


def plain_redaction(text: str, mentions: List[dict]) -> str:
    out, pos = [], 0
    for m in sorted(mentions, key=lambda m: m["start"]):
        out.append(text[pos:m["start"]])
        out.append(f"[{m['type']}]")
        pos = m["end"]
    out.append(text[pos:])
    return "".join(out)


# --------------------------------------------------------------------- De-ID
def deid_all(ids: List[str], model: str, workers: int) -> None:
    DEID.mkdir(parents=True, exist_ok=True)
    pending = [i for i in ids if not (DEID / f"{i}.json").exists()]
    log(f"v2 deid pending={len(pending)} of {len(ids)} workers={workers}")
    if not pending:
        return
    client = OpenAIClient(model=model, api_key="not-needed", base_url=BASE_URL, request_timeout=300.0)
    client._ensure_client()  # build the HTTP client once, before threads start
    started, done = time.time(), 0

    def run_one(doc_id: str) -> None:
        text = (SRC / f"{doc_id}.txt").read_text(encoding="utf-8")
        t0 = time.time()
        res = PersonDeID(client, V2Config(max_retries=3)).deidentify(text)
        d = res.to_dict()
        payload = {
            "id": doc_id,
            "model": model,
            "words": len(text.split()),
            "elapsed_sec": round(time.time() - t0, 1),
            "stats": d["stats"],
            "config": d["config"],
            "people": d["people"],
            "mentions": d["mentions"],
            "redacted_person": d["redacted_text"],
        }
        plain = plain_redaction(text, d["mentions"])
        (DEID / f"{doc_id}.txt").write_text(plain, encoding="utf-8")
        (DEID / f"{doc_id}.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(run_one, i): i for i in pending}
        for fut in as_completed(futures):
            try:
                fut.result()
            except Exception as exc:
                record_error(futures[fut], "deid", exc)
            done += 1
            if done % 10 == 0 or done == len(pending):
                el = time.time() - started
                eta = el / done * (len(pending) - done)
                log(f"deid {done}/{len(pending)} elapsed={el:.0f}s eta={eta:.0f}s")


# --------------------------------------------------------------------- audit
def audit_all(ids: List[str], model: str, workers: int) -> None:
    RESIDUAL.mkdir(parents=True, exist_ok=True)
    pending = [i for i in ids if (DEID / f"{i}.txt").exists() and not (RESIDUAL / f"{i}.json").exists()]
    log(f"v2 residual audit pending={len(pending)} workers={workers}")
    started, done = time.time(), 0

    def run_one(doc_id: str) -> None:
        text = (DEID / f"{doc_id}.txt").read_text(encoding="utf-8")
        items, calls = audit_text(model, text)
        (RESIDUAL / f"{doc_id}.json").write_text(json.dumps({
            "id": doc_id, "model": model, "words": len(text.split()),
            "audit_calls": calls, "items": items, "count": len(items),
        }, indent=2) + "\n", encoding="utf-8")

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(run_one, i): i for i in pending}
        for fut in as_completed(futures):
            try:
                fut.result()
            except Exception as exc:
                record_error(futures[fut], "audit", exc)
            done += 1
            if done % 20 == 0 or done == len(pending):
                log(f"audit {done}/{len(pending)} elapsed={time.time() - started:.0f}s")


# ------------------------------------------------------------------- compare
def _dist(values: List[float]) -> Optional[dict]:
    if not values:
        return None
    return {"n": len(values), "total": round(sum(values), 3), "mean": round(statistics.mean(values), 3),
            "median": round(statistics.median(values), 3), "p90": round(percentile(values, 0.9), 3),
            "min": min(values), "max": max(values)}


def _visible(span: str, text: str) -> bool:
    pre = r"(?<![A-Za-z0-9_])" if span[:1].isalnum() else ""
    post = r"(?![A-Za-z0-9_])" if span[-1:].isalnum() else ""
    return re.search(pre + re.escape(span) + post, text) is not None


def compare(ids: List[str]) -> dict:
    v1_left, v2_left, v1_items, v2_items = [], [], {}, {}
    v1_spans, v2_spans, elapsed = [], [], []
    v1_only_by_type, v2_only_by_type = Counter(), Counter()
    v1_only_examples, v2_only_examples = Counter(), Counter()
    people, roles, origins, unattached, subj_named = [], Counter(), Counter(), [], 0
    stat_totals = Counter()
    both = 0
    for i in ids:
        p1, p2 = V1_RESIDUAL / f"{i}.json", RESIDUAL / f"{i}.json"
        d1, d2 = V1_DEID / f"{i}.json", DEID / f"{i}.json"
        if not (p1.exists() and p2.exists() and d1.exists() and d2.exists()):
            continue
        both += 1
        r1, r2 = json.loads(p1.read_text()), json.loads(p2.read_text())
        v1_left.append(r1["count"]); v2_left.append(r2["count"])
        v1_items[i], v2_items[i] = r1["items"], r2["items"]
        j1, j2 = json.loads(d1.read_text()), json.loads(d2.read_text())
        v1_spans.append(j1["span_count"]); v2_spans.append(len(j2["mentions"]))
        elapsed.append(j2["elapsed_sec"])
        for k in ("llm_calls", "failed_calls", "unparseable_responses", "unknown_person_ids", "dropped_not_in_text"):
            stat_totals[k] += j2["stats"].get(k, 0)
        # Cross-check: spans each version found that are still visible in the other's output.
        t1 = (V1_DEID / f"{i}.txt").read_text(encoding="utf-8")
        t2 = (DEID / f"{i}.txt").read_text(encoding="utf-8")
        for etype, spans in j1["entities"].items():
            for s in set(spans):
                if s.strip() and _visible(s, t2):
                    v1_only_by_type[etype] += 1
                    v1_only_examples[s.lower()] += 1
        for s, t in {(m["text"], m["type"]) for m in j2["mentions"]}:
            if _visible(s, t1):
                v2_only_by_type[t] += 1
                v2_only_examples[s.lower()] += 1
        # People graph
        people.append(len(j2["people"]))
        for p in j2["people"]:
            roles[p["role"]] += 1
            origins[p["origin"]] += 1
            if p["role"] == "subject" and p["names"]:
                subj_named += 1
        n = len(j2["mentions"])
        unattached.append(sum(1 for m in j2["mentions"] if not m["person_id"]) / n if n else 0.0)

    result = {
        "documents_compared": both,
        "leftovers": {
            "v1": {"total": sum(v1_left), "docs_with_zero": sum(1 for x in v1_left if x == 0)},
            "v2": {"total": sum(v2_left), "docs_with_zero": sum(1 for x in v2_left if x == 0)},
            "v2_better_docs": sum(1 for a, b in zip(v1_left, v2_left) if b < a),
            "v2_worse_docs": sum(1 for a, b in zip(v1_left, v2_left) if b > a),
            "v1_items": {k: v for k, v in v1_items.items() if v},
            "v2_items": {k: v for k, v in v2_items.items() if v},
        },
        "spans_per_doc": {"v1": _dist(v1_spans), "v2_mentions": _dist(v2_spans)},
        "found_by_v1_still_visible_in_v2": {"by_v1_type": dict(v1_only_by_type.most_common()),
                                            "top": v1_only_examples.most_common(40)},
        "found_by_v2_still_visible_in_v1": {"by_v2_type": dict(v2_only_by_type.most_common()),
                                            "top": v2_only_examples.most_common(40)},
        "people_graph": {
            "people_per_doc": _dist(people),
            "roles": dict(roles),
            "origins": dict(origins),
            "subject_named_docs": subj_named,
            "unattached_share_per_doc": _dist(unattached),
        },
        "v2_llm": dict(stat_totals),
        "v2_elapsed_sec_per_doc": _dist(elapsed),
    }
    (OUT / "compare.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main(argv: Optional[List[str]] = None) -> int:
    global OUT, DEID, RESIDUAL
    ap = argparse.ArgumentParser(description="v2 SPIT run + v1 comparison")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--audit-workers", type=int, default=8)
    ap.add_argument("--compare-only", action="store_true")
    ap.add_argument("--out", default=str(OUT), help="Output directory (default: SPIT_data/v2).")
    args = ap.parse_args(argv)

    OUT = Path(args.out)
    DEID, RESIDUAL = OUT / "deid", OUT / "residual"

    ids = sorted(p.stem for p in SRC.glob("*.txt"))
    if args.limit:
        ids = ids[: args.limit]
    if not args.compare_only:
        model = pick_gemma(list_models(BASE_URL, timeout=10))
        if not model:
            raise SystemExit(f"No model at {BASE_URL}")
        log(f"model={model} docs={len(ids)}")
        deid_all(ids, model, args.workers)
        audit_all(ids, model, args.audit_workers)
    res = compare(ids)
    log("compare: docs={documents_compared} v1_leftovers={v1} v2_leftovers={v2}".format(
        documents_compared=res["documents_compared"],
        v1=res["leftovers"]["v1"]["total"], v2=res["leftovers"]["v2"]["total"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
