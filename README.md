# RedactOR — Clinical / Psychiatry Text De-Identification

A faithful, open reimplementation of the **text de-identification (De-ID)**
part of:

> **RedactOR: An LLM-Powered Framework for Automatic Clinical Data
> De-Identification** — Singh, Dzialo, Kim, Srivatsa, Bulu, Gadde,
> Kenthapadi (Oracle Health & AI), [arXiv:2505.18380](https://arxiv.org/abs/2505.18380).

The paper's source code is not released; this project reconstructs the
**Auto De-ID** methodology from the paper's algorithms, prompt templates, and
worked examples, targeting clinical and psychiatry notes.

> Scope: this package implements **Part 1 — De-identification** only.
> The **Audio De-ID** component (Algorithm 2) is intentionally omitted, and the
> **Auto Relexicalizer** (Algorithm 3, "anonymize") is planned as Part 2.

## What is implemented (and where it lives)

| Paper component | Section | Module |
| --- | --- | --- |
| Schema Identifier | §3.2 | `redactor/schema.py` (`SchemaIdentifier`) |
| Schema Registry | §3.2 | `redactor/schema.py` (`SchemaRegistry`) |
| Data Processor + rule flags (`passThrough`, `shouldMask`, `shouldHash`, `autoDeID`) | §3.2, A.9 | `redactor/processor.py` |
| Auto De-ID — chunking (ω) | A.4 "Choice of Chunk Size" | `redactor/chunking.py` |
| Auto De-ID — Algorithm 1 (multi-chunk × multi-pass extraction) | A.4 | `redactor/extractor.py` |
| Context-aware prompt template | B.1 | `redactor/prompts.py` |
| Regex-based replacer → `[ENTITY]` masks | §3.2, A.4 | `redactor/replacer.py` |
| 33 production entity types / 7 i2b2 eval categories | App. C, §4.1 | `redactor/entities.py` |
| End-to-end pipeline | §3 | `redactor/pipeline.py` (`RedactOR`) |

### Algorithm 1 (Auto De-ID), as implemented

```
Require: Text T, chunk size ω, model M, entity types E, passes p
1: split T into m = ⌈|T|/ω⌉ chunks            # chunking.py
2: for each chunk c_i:
3:   for j = 0 .. p-1:
4:     R_i ← M(c_i, E)                          # LLM backend, JSON out
5:     D ← D ∪ R_i                              # FactDictionary
       (mask found spans in c_i before next pass)   # multi-pass refinement
8: replace detected spans in T with placeholders  # replacer.py
```

**Multi-pass refinement (A.4):** pass 0 extracts the easy entities; each later
pass receives the chunk with already-found entities masked as `[TYPE]`, so the
model focuses on previously-missed PHI/PII. Spans from all passes/chunks are
unioned.

**Context-aware extraction (A.4 "Handling Context in Redaction"):** the model
extracts each entity *with surrounding context* (e.g. `76 years old`, not a bare
`76`), so a dosage like `76 mg` is not mis-redacted. The regex replacer then
masks the exact extracted span, longest-first and at token boundaries.

Default hyperparameters match the paper (Appendix A.3):
`max_passes = 2`, `max_words (ω) = 256`, `temperature = 0`.

## Install

```bash
pip install -e .            # core (no third-party deps)
pip install -e ".[openai]"  # add the OpenAI backend
```

## Quick start

### Offline (no API key) — rule-based engine

```python
from redactor import RedactOR

pipeline = RedactOR()  # deterministic offline backend by default
result = pipeline.deidentify_text(
    "Mr. John Smith, aged 76, called (415) 555-9087 on 01/02/2024."
)
print(result.redacted_text)
# [PERSON], [AGE], called [TELEPHONE_NUMBER] on [DATE].
```

### Paper-faithful — GPT-4o

```python
from redactor import RedactOR, OpenAIClient
pipeline = RedactOR(client=OpenAIClient(model="gpt-4o"))  # needs OPENAI_API_KEY
print(pipeline.deidentify_text(note).redacted_text)
```

Point a local, OpenAI-compatible server (vLLM / Ollama) via `base_url=` to run
the open-source ablation (e.g. LLaMA-3.2-3B-Instruct, §4.7).

### Structured records (reproduces Appendix A.9)

```python
import json
from redactor import RedactOR

pipeline = RedactOR()
pipeline.register_schema(json.load(open("examples/paper_a9_schema.json")))
res = pipeline.deidentify_record(json.load(open("examples/paper_a9_record.json")))
print(json.dumps(res.record, indent=2))
```

### CLI

```bash
redactor text --input note.txt                       # offline
cat note.txt | redactor text --backend openai --json # GPT-4o
redactor record --record rec.json --schema schema.json
```

v1 options for `text`, `record` and `serve`:

| Flag | Effect |
| --- | --- |
| `--parallel` | Send a note's chunks to the model at the same time (the paper does this; the default sends them one after another). Results are identical either way. |
| `--no-filter` | Keep DATE spans with no calendar date (`3 days`, `today`, `08:15`) and phone numbers of 4 digits or fewer (`911`). By default these are dropped (`redactor/postfilter.py`). |
| `--mask-full-span` | Mask the whole extracted span, label words included (`[MEDICAL_RECORD_NUMBER]`). By default only the value is masked (`NHS number [MEDICAL_RECORD_NUMBER]`, `DOB: [DATE]`, `aged [AGE]`). |

`--no-filter --mask-full-span` gives the paper's behaviour. `--json` output and
the API response include `timing`: total seconds, model calls, seconds spent in
model calls, and seconds per chunk.

The prompt puts all fixed instructions first and only the pass note and the
chunk text at the end, so a server with prefix caching (vLLM) can reuse the
fixed part across chunks, passes and notes.

## Web UI & HTTP API

`redactor serve` starts a dependency-free HTTP server: a single-page UI at `/`
to upload a transcript and inspect every De-ID stage, plus a JSON API.

```bash
redactor serve                                   # vLLM at http://localhost:11436/v1, model auto-detected (prefers gemma)
redactor serve --backend offline --port 8000     # no LLM needed
redactor serve --backend openai --base-url https://api.openai.com/v1 --model gpt-4o --api-key $OPENAI_API_KEY
```

Other flags: `--host` (default `127.0.0.1`), `--profile clinical|production`,
`--passes`, `--max-words`, `--temperature`, plus the v1 options above. API
requests can override them per call with `parallel`, `filter_spans` and
`mask_value_only`.

### API v1

All endpoints are versioned under `/api/v1/`.

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/v1/config` | Server defaults and the models available at `base_url` |
| `POST` | `/api/v1/deidentify` | Run the pipeline (with full trace) on posted text |

**`GET /api/v1/config`** returns `backend`, `base_url`, `model`, `models`,
`profile`, `max_passes`, `max_words`, `temperature`.

**`POST /api/v1/deidentify`**: the JSON body needs `text`. Any of the other
fields override the server defaults for that request only:

| Field | Type | Default |
| --- | --- | --- |
| `text` | string (required) | — |
| `backend` | `vllm` \| `openai` \| `offline` | server `--backend` |
| `profile` | `clinical` \| `production` | server `--profile` |
| `model` | string | server `--model` / auto-detected |
| `base_url` | string | server `--base-url` |
| `api_key` | string | server `--api-key` |
| `passes` | int | server `--passes` |
| `max_words` | int | server `--max-words` |
| `temperature` | float | server `--temperature` |

```bash
curl -s http://127.0.0.1:8000/api/v1/deidentify \
  -H 'Content-Type: application/json' \
  -d '{"text": "Mr. John Smith, aged 76, called (415) 555-9087 on 01/02/2024.", "backend": "offline"}'
```

The response has `original_text`, `redacted_text`, `entities`,
`entity_categories`, `num_chunks`, `num_passes`, `spans`, `config` and
`trace`, which records each chunk and pass. Errors come back as
`{"error": "..."}`: `400` for invalid JSON or empty `text`, and `500` for
backend or connection failures.

## v2: person-centric De-ID (`redactor/v2/`)

v2 is a separate pipeline that tracks **who** each identifier is about. It
builds a graph of the people in a document and redacts every identifying
mention, attached to a person or not.

| Step | Done by | What happens |
| --- | --- | --- |
| 1. Roster | LLM, whole document | List the people: the subject, clinicians, family, others (named or not) |
| 2. Mentions | LLM, per chunk × pass | Copy each identifying span verbatim, with its type and `about`: `P#`, `NEW: <description>` or `NONE` |
| 3. Locate | code | Exact offsets, placed inside the chunk that tagged them, then a document-wide sweep for recall |
| 4. Profiles | code | Each person's names, attributes and context come only from their tagged mentions |
| 5. Redact | code | Every mention is masked as `[TYPE:P#]` (or `[TYPE]` when unattached or with `--plain`) |

Both LLM calls return flat lists under a JSON schema (sent as vLLM / OpenAI
structured output), so they run reliably on a ~30B local model. Identifier
types are a small, coarse set (`NAME`, `AGE`, `BIRTH_DATE`, `DEATH_DATE`,
`OCCUPATION`, `MARITAL_STATUS`, `PARENTHOOD`, `RACE_ETHNICITY`, `DATE`,
`LOCATION`, `ADDRESS`, `ORGANIZATION`, `CONTACT`, `ID`).

```bash
redactor v2 --input note.txt                                  # offline rule-based stand-in
redactor v2 --input note.txt --backend local --base-url http://localhost:11436/v1 --model <id> --json
```

```python
from redactor.v2 import PersonDeID, V2Config
result = PersonDeID(client).deidentify(text)
result.redacted_text   # "... [NAME:P1] ... [AGE:P3] ..."
result.people          # [Person(id="P1", role="subject", names=[...], attributes={...}), ...]
```

Over HTTP: `POST /api/v2/deidentify` takes the same body as v1, plus optional
`placeholder_style` (`person` | `plain`) and `trace` (bool). It returns
`people`, `mentions`, `unattached_mention_ids`, `redacted_text`, `stats` and
`config`.

> The people graph is a concentrated profile of each individual. Treat it as
> raw PHI and never ship it alongside de-identified output.

## Entity taxonomy

- `clinical` profile (default): a superset aligned to the **7 i2b2 2014
  evaluation categories** (NAME, PROFESSION, LOCATION, AGE, DATE, CONTACT, ID),
  recommended for clinical/psychiatry notes.
- `production` profile: the **33 entity types** listed verbatim in Appendix C,
  each mapped to its i2b2 evaluation category for later scoring.

Select with `RedactORConfig(entity_profile=...)` or `--profile`.

## Offline engine vs. LLM backend

The default `DeterministicDeIDEngine` is a **regex/heuristic stand-in** so the
whole pipeline runs with no API key (dev, tests, demos). It reliably catches
pattern-based PHI (dates, phones, emails, SSNs, MRNs, addresses) but is weaker
on context-dependent types (free-form names, professions, bare locations) — by
design. For real de-identification, use the LLM backend, which is where the
paper's recall/precision come from.

## Evaluation runs (`scripts/`)

All runs use the local OpenAI-compatible server (`http://localhost:11436/v1`,
gemma-4-31B-it on vLLM) and are resumable.

| Script | What it does |
| --- | --- |
| `scripts/run_meddeid_eval.py run\|score\|both` | v1 over the [MedDeID English synthetic corpus](https://huggingface.co/datasets/stighellemans/meddeid-english-synthetic-corpus) (CC BY 4.0), then token-level and gold-entity scoring, plus a `timing` section (seconds per note, per 100 words and by chunk count; model calls per note; wall-clock throughput). Takes `--parallel`, `--no-filter`, `--mask-full-span`; refuses to add to a `--tag` folder made with different settings. |
| `scripts/run_meddeid_full.sh` | Full 6,700-note MedDeID run with 24 workers, output in `MedDeID_data/v1_full/` |
| `scripts/run_spit_deid.py` | Splits SPIT DM interview transcripts on `<STOP>`, runs v1, then has the model audit the output for leftover identifiers |
| `scripts/run_spit_v2.py` | Runs v2 on the same SPIT conversations, applies v1's audit, and writes a v1 vs v2 comparison |

**v1 on MedDeID (3 Dec 2026)**: all 6,700 corpus notes (3,350 en-GB, 3,350
en-US), default clinical profile, 2 passes, 256-word chunks. The benchmark
split was not used. Word-level, type ignored:

| | Raw | Adjusted* |
| --- | --- | --- |
| Recall | 99.54% | 99.97% |
| Precision | 82.88% | 92.28% |
| F1 | 90.45% | 95.97% |

Of 38,581 gold identifiers, 98.85% were fully redacted and 15 were missed.

\*The **raw** scores are what `run_meddeid_eval.py score` writes to
`scores.json`. The **adjusted** scores were computed by hand afterwards, in
`ANALYSIS.md`, and are not produced by the script. They remove three kinds of
disagreement about where the corpus draws its lines, which are neither leaks
nor harmful over-redaction:

| Adjustment | Words | Why |
| --- | --- | --- |
| `MBBS` removed from the gold set | 418 missed words | The corpus counts the degree as part of a clinician's name (`Dr Kamaia CARTWRIGHT, MBBS`). v1 masks the name and leaves the degree. A degree alone does not identify anyone. All 418 are in en-GB notes. |
| Label words next to a correct span not counted as false positives | 6,337 | v1 extracts identifiers with context, as the paper prescribes (`NHS number: 0003239846`, `76 years old`). The corpus marks only the value. |
| v1's extra types not counted as false positives | 5,662 | The clinical profile also masks MARITAL_STATUS, PARENTHOOD, RACE and ETHNICITY (`spouse`, `partner`, `mother`, `adult child`). The corpus does not annotate these, so every one counts against precision. v1 masks them on purpose, so this is a policy choice, not an extraction error. |

Raw counts are 97,572 true-positive words, 451 false-negative words and 20,157
false-positive words. Adjusted recall is 97,572 / (97,572 + 33) and adjusted
precision is 97,572 / (97,572 + 8,158). Report raw scores alongside adjusted
ones: only the raw scores are comparable with other systems scored on this
corpus.

The 8,158 false-positive words left after adjusting are real over-redaction,
mostly relative dates (`3 days`, `yesterday`), generic department names and
emergency numbers (`999`, `911`). Details: `MedDeID_data/v1_full/ANALYSIS.md`.

**Fixes since that run (not yet re-run on the model):** tighter DATE,
ORGANIZATION, TELEPHONE_NUMBER, AGE, PERSON, LOCATION, ID and relationship-type
descriptions in the clinical prompt; the DATE / phone filters; and value-only
masking. Applying just the filters and value-only masking to the saved 3 Dec
predictions gives raw precision 91.0% (from 82.9%) and raw recall 99.50% (from
99.54%). The 38 extra missed words are all `GMC`, a label the corpus counts as
part of clinician IDs (`GMC 0815888`). The prompt changes need a new model run
to measure.

**SPIT interviews (3–4 Dec 2026)**: 268 synthetic DM interview transcripts.
After hand triage of the audit's flags, v1 leaves 5 real identifiers and v2
leaves 1. Report: `SPIT_data/reports/v1_vs_v2_comparison.html`.

## Tests & demo

```bash
python -m pytest -q        # 45 tests
python examples/run_demo.py
```

## Roadmap

- **Part 1 — De-ID** ✅ (this package)
- **Part 2 — Anonymize / Auto Relexicalizer** (Algorithm 3): LLM clustering,
  hybrid vector retrieval, validation, generation, consistent cross-document
  substitution.
- **Evaluation harness** ✅ for the MedDeID synthetic corpus (`scripts/`).
  Still to do: i2b2 2014 (and the CEGS N-GRID psychiatric intake
  corpus, which reuses the identical 2014 schema): parse the `<deIdi2b2>` XML
  (`<TEXT>` + `<TAGS>` with `id/start/end/text/TYPE/comment`), score
  entity-level (multi-word span) precision/recall/F1 with position-aware TPs
  and a 0.6 Levenshtein fuzzy-match threshold, plus binary all-or-nothing
  recall. Note: the 1/0 all-or-nothing rule and the 0.6 threshold are
  RedactOR's own operationalization; Scaiano et al. (2016) provides the
  re-identification-risk *motivation*, not those exact formulas.

## Ethics

Per the paper's Ethics Statement (A.1): automated De-ID has a non-zero residual
risk; treat outputs with the same safeguards as raw identifiable data. Do not
commit real PHI to this repository.
