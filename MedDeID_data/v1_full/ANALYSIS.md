# RedactOR v1 on the MedDeID English synthetic corpus

Run: 2026-12-03, 17:00–20:51 (3 h 51 min). All 6,700 notes (3,350 en-GB, 3,350 en-US),
0 errors. Model: gemma-4-31B-it via local vLLM. v1 defaults: clinical profile, 2 passes,
256-word chunks, 32-word overlap, temperature 0. Throughput 0.48 notes/s with 24 workers
(about 50 s per note).

Corpus only. The `meddeid-english-synthetic-benchmark` dataset was not touched.

Raw outputs: `predictions.jsonl`, `scores.json`, `run.log` in this folder.

## Headline

| Measure (word-level, type ignored) | Raw | Adjusted* |
| --- | --- | --- |
| Recall | 99.54% | **99.97%** |
| Precision | 82.88% | **92.28%** |
| F1 | 90.45% | **95.97%** |

Gold identifiers (38,581): **98.85% fully redacted, 1.11% partly, 0.04% missed (15).**

\*Adjusted removes three kinds of disagreement that are about where the annotation stops,
not about leaking or over-redacting identifying text:

- **418 "missed" words are all `MBBS`.** The corpus includes the degree in clinician
  names (`Dr Sinaed Giles, MBBS`). v1 redacts the name and leaves `MBBS`. All 418 are in
  en-GB notes, which is why en-GB recall looks lower (99.09% vs 99.97%).
- **6,337 "false positive" words are label words next to a correct span.** v1 extracts
  identifiers with context, as the paper prescribes (`76 years old`, `GMC number 0186728`,
  `DOB: 12/09/2017`). The corpus marks only the value. Top words: number, NHS, ID,
  accession, report, old, aged, age.
- **5,662 "false positive" words come from v1's extra types** that the corpus does not
  annotate: MARITAL_STATUS (`spouse`, `partner`), PARENTHOOD (`mother`, `adult child`),
  RACE and ETHNICITY. v1 redacts these on purpose. Whether to keep them is a policy
  choice, not an extraction error.

## Recall: what actually leaked

Only 15 gold identifiers were missed entirely, plus 18 non-`MBBS` words inside partly
redacted spans. The patterns:

| Pattern | Examples |
| --- | --- |
| Lowercase person names | `medi swift`, `ivi bracale`, `bastion greatens` |
| One-word towns that look like ordinary words, in signature blocks | `Industry`, `Superior`, `Hazelbank`, `An Saìlean`, `AGIVEY`, `ARTICLAVE`, `RAFFREY` |
| Bare 9-digit clinician IDs after a lowercase name | `corbett floe, 068146941`, `Discharging clinician ID: 010076589` |
| Names that look like words | patient named `Re`, partner named `Sender` |
| Long or odd organisation strings, partly covered | `E&N HERTS ACTIVITY AT PRINCESS ALEXANDRA HOSPITAL`, `Gstt @ William Harvey Hospital` |

Per label, every category is at or above 99.7% fully redacted except
`Name:Caregiver` (90.3%, all the `MBBS` cases) and `Address_Location:Caregiver`
(98.2%, the one-word towns above).

## Precision: what was over-redacted

After the boundary and extra-type cases, 8,158 words come from spans that touch no gold
identifier at all:

| Type | Spans | Examples | Real error? |
| --- | --- | --- | --- |
| DATE | 3,159 | `3 days` (722), `today` (324), `yesterday` (284), `this morning`, `4 weeks` | Yes. Relative times and durations are not identifiers. The v1 DATE description lists "last Tuesday" as an example, which invites this. |
| ORGANIZATION | 594 | `NHS 111`, `Clinical Genetics Laboratory`, `Community Pediatrics`, `Pulmonary Medicine Clinic` | Yes. Generic department or service names with no proper name. |
| TELEPHONE_NUMBER | 56 | `999`, `911`, `988`, `111` | Yes. Public emergency numbers. |
| DATE, impossible dates (part of the 3,159) | at least 91 | `31/04/2025`, `04/31/2025` | Arguable. The corpus leaves impossible dates unlabelled; redacting them is the cautious choice. |
| LOCATION, AGE, OCCUPATION, PERSON | 44 | `UK`, `Cardiology ward`, `adolescent`, `school-age child` | Minor. |

## Type agreement

When v1 redacts a gold identifier it nearly always picks a sensible type: PERSON for all
three name labels, MRN/SSN/CERTIFICATE/GUID for IDs, ADDRESS/LOCATION for places, AGE or
BIRTH_DATE_TIME for `Age_Birthdate`. The typed scores in `scores.json` (for example
DATE precision 61.6%, ID precision 72.3%) are dragged down by the relative-date spans and
the label words above, not by type mix-ups. The biggest cross-category confusion is
PARENTHOOD on 61 `Name:Other` spans (`mother, <name>`).

## Takeaways

1. **Leak risk is very low on this corpus.** 15 of 38,581 identifiers missed outright, and
   they cluster in two fixable patterns: lowercase names and one-word place names in
   signature blocks.
2. **Over-redaction is the main cost**, and most of it is prompt-driven: relative dates,
   generic department names and emergency numbers. Tightening the DATE, ORGANIZATION and
   TELEPHONE_NUMBER descriptions should remove most of the 8,158 spurious words.
3. **Decide the scoring rules before any benchmark run**: whether credentials (`MBBS`) and
   label words (`NHS number`, `years old`) count as errors, and whether v1's extra types
   count against precision. These choices move precision by about 9 points.
4. **Synthetic caveat**: these notes come from one generator with regular layouts (header
   blocks, signature blocks). Near-perfect recall here does not establish the same on real
   notes such as SPIT transcripts.
