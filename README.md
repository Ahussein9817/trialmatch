# TrialMatch

TrialMatch is an evidence-grounded clinical trial matching system. It searches 375,580
studies using hybrid retrieval, ranks relevant trials, and evaluates eligibility criteria
with structured LLM reasoning.

On 50 held-out patient cases it achieved 0.543 nDCG@10, a 67% relative improvement over
BM25 keyword search. Testing also showed important limits in automated eligibility
assessment.

**Research prototype only. It uses synthetic patient descriptions and is not intended for
clinical decisions.** No clinician has checked any output.

**[Open the replay demo](https://ahussein9817.github.io/trialmatch/)**: browse saved results
for 20 synthetic patients, rule by rule. It does not run a live search. Rebuild its data with
`python -m demo.build`.

## How it fits together

```mermaid
flowchart TD
    N[Patient note] --> K[Keyword search, BM25]
    N --> E[Embedding search]
    K --> F[Fuse the two rankings]
    E --> F
    F --> A[Age and sex filter]
    A --> R[Ranked trials]
    R -->|optional, paid| C[Cheap model reads each rule]
    C -->|fragile result| S[Stronger model rechecks]
    C --> Q[Quote check and verdict, in code]
    S --> Q
    Q --> V[eligible / uncertain / excluded]
    Q --> H[Rules for human review]
```

## Example

One trial from the 2022 test, shortened. The patient is synthetic.

**Input**

> A 49-year-old man comes to the office because of the bulging in his groin. [...] He is
> referred to a surgeon and scheduled to undergo elective laparoscopic hernia repair.

**Output** for [NCT04792164](https://clinicaltrials.gov/study/NCT04792164): `excluded`
(4 of its 9 rules shown)

| Trial's words | Kind | Is it true? | Effect | Model's reason |
|---|---|---|---|---|
| "Age from 18-70. (70 with no other comorbiditeis)" | requirement | met | passes | The patient is 49 years old, within the 18-70 range. |
| "Open inguinal hernia repair." | requirement | not met | fails | The note describes a planned elective laparoscopic repair, not an open repair. |
| "Laparoscopic inguinal hernia." | disqualifier | met | fails | The note says he is scheduled for elective laparoscopic hernia repair. |
| "General Anesthesia." | requirement | unknown | open | The note does not state the type of anesthesia planned. |

## Results

The system was frozen (git tag `frozen-for-2022`) before the 2022 patients were opened.

### Search: TREC Clinical Trials, 375,580 trials

| Method | nDCG@10 (2021, 75 patients, used to build) | nDCG@10 (2022, 50 patients, held out) |
|---|---|---|
| Keyword search (BM25) | 0.363 | 0.325 |
| Meaning search (embeddings) | 0.386 | 0.413 |
| Both fused | 0.463 | 0.517 |
| Fused, then age and sex filter | **0.480** | **0.543** |

On the held-out patients the full system also scored 0.422 precision@10, 0.306 recall@100
and 0.711 MRR, against 0.224, 0.179 and 0.454 for keyword search. The gain in nDCG@10 is
+0.218 (95% bootstrap interval +0.154 to +0.284). Scores from different years use
different patients and grades, so compare methods within a column, not across.

Two rerankers were tried on 2021 and left out. Used alone they scored 0.365 and 0.312;
blended with the fused ranking, 0.457 and 0.437.

### Eligibility: 2022, first 20 patients, top 10 trials each

198 of 200 checks completed (two hit the model's output limit).

> **The eligibility stage is experimental.** It wrongly excluded 17 of 82 trials that
> experts marked eligible (21%). Do not use it to rule a real patient out of a trial.

| System verdict | Expert: eligible | excluded | not relevant | not judged |
|---|---|---|---|---|
| eligible | 1 | 0 | 0 | 0 |
| uncertain | 64 | 13 | 22 | 15 |
| excluded | 17 | 30 | 23 | 13 |

- Dropping `excluded` trials raises the share of expert-eligible trials among graded
  results from 48% to 65%.
- It also loses 17 of 82 expert-eligible trials.
- It almost never says `eligible`: a short note cannot answer most rules.
- All 2,773 quoted rules were found in the trial text.
- API cost: $1.47.

See [the failure analysis](docs/failure_analysis.md). The main finding: 11 of the 17 wrong
exclusions involve trials with more than one patient group or route in.

## How it works

1. **Search.** Keyword search (without the exclusion section) and meaning search each
   return a ranking, and the two are fused.
2. **Filter.** Trials the patient cannot join by age or sex are removed. An unread age or
   sex removes nothing.
3. **Check.** For each rule the model says whether the statement is true of the patient,
   and separately whether the wording is a requirement, a disqualifier, a permission or
   ambiguous.
4. **Decide.** Code, not the model, turns those answers into `eligible`, `excluded` or
   `uncertain`. Unknown never counts as met. A quote that is not in the trial text makes
   its answer unknown.
5. **Recheck.** A cheap model runs first. A stronger one rechecks fragile results. Rules
   the two read in opposite directions go to human review.

Model replies are cached on disk, and every paid call is checked against a spending cap.

## Tech stack

| Part | Used |
|---|---|
| Language | Python 3.12, Pydantic |
| Search | bm25s, sentence-transformers (`BAAI/bge-small-en-v1.5`), NumPy, reciprocal rank fusion |
| Language models | Claude API with structured outputs and tool use |
| Vector database (optional) | Qdrant, through LangChain's retriever interface |
| Service | FastAPI, LangGraph |
| Quality | pytest, ruff, mypy (strict), GitHub Actions |
| Tracking and packaging | MLflow, Docker |

## Run it

Needs Python 3.12.

```bash
python3.12 -m venv .venv
```

```bash
.venv/bin/pip install -e ".[dev]"
```

```bash
.venv/bin/pytest
```

The tests need no data and no API access.

### Data

Nothing is included in this repository. From the
[TREC Clinical Trials track](http://www.trec-cds.org/2021.html), put these in `data/raw/`:

- `ClinicalTrials.2021-04-27.part1.zip` to `part5.zip` (about 1.7 GB)
- `topics2021.xml`, `qrels2021.txt`, and the 2022 files of the same names

Then embed the corpus once and score the search:

```bash
.venv/bin/python -m scripts.embed_corpus
```

```bash
.venv/bin/python -m evals.run
```

Add `--year 2022` to the last command for the held-out patients.

### Local service

```bash
.venv/bin/python -m app.api
```

It listens on `127.0.0.1:8000` only.

```bash
curl -s http://127.0.0.1:8000/match -H 'content-type: application/json' -d '{"note": "45 year old man with anaplastic astrocytoma", "top": 5}'
```

Search is free and runs on your machine. Adding `"check_eligibility": true` sends the note
and trial text to the Claude API and costs money. For access:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

Each request is logged to `data/audit.jsonl` with a hash of the note instead of the note.
Logged facts and reasons can still repeat parts of it.

### Vector database (optional)

By default the meaning search compares a note with every trial vector in NumPy. It can use
Qdrant through LangChain instead, loaded from the same saved vectors.

```bash
.venv/bin/pip install -e ".[vectordb]"
```

```bash
docker run -d --name trialmatch-qdrant -p 127.0.0.1:6333:6333 -v trialmatch-qdrant:/qdrant/storage qdrant/qdrant:v1.15.5
```

```bash
QDRANT_URL=http://127.0.0.1:6333 .venv/bin/python -m app.api
```

On the 75 development patients (2021), at the default `hnsw_ef` of 2000, Qdrant returned
the same top 10 as exact search and 99.95% of the same top 100. Scores for the full system
were unchanged to within 0.001. The median search took 27 ms against 47 ms for NumPy, not
counting the time to embed the note, on one laptop. Details are in
[`results/vectordb_2021.json`](results/vectordb_2021.json); rerun with
`python -m scripts.compare_vectordb`. The 2022 results above use exact search.

### Docker

After preparing `data/` as above:

```bash
docker build -t trialmatch .
```

```bash
docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/data:/app/data" -v "$PWD/cache:/app/cache" trialmatch
```

Keep the `127.0.0.1:` part: the service has no login. Startup takes a few minutes, and the first one downloads the
embedding model. For eligibility checks, add `-e ANTHROPIC_API_KEY`.

## Limits

- **Groups within a trial** are not separated, so one group's rule can exclude a patient
  who belongs to another.
- **Single-rule answers vary.** On 30 hand-labelled rules, agreement with the author
  (not a clinician) moved between 20 and 25 as the prompt changed.
- **Notes that do not name a condition** search poorly.
- **Expert grades are incomplete.** Some retrieved trials were never judged.
- **After the test**, two fixes were made (reading the patient's sex, and listing what
  remains to confirm). They are not measured on held-out data, and the numbers above
  belong to the frozen version.
