# Comment Insights: Halvoria Pharma campaign comments

A re-runnable pipeline that turns messy social-media exports into a clean database, enriches every
product's active ingredient with openFDA's most-reported side effects, classifies every comment with an
LLM, and shows the results on one static web page. Its main job is to **never miss a comment that might
describe a side effect**.

```
python main.py data/delivery_1
python main.py data/delivery_2
```

Each run writes:
- [output/classified_comments.csv](output/classified_comments.csv): `comment_id, topic, sentiment, side_effect_flag, reason`
- [output/report.html](output/report.html): one self-contained page that works offline, on a phone, and in light and dark mode

![The report: overview and sentiment per campaign](docs/report.png)

**At a glance** (last run, 2 December 2026):
- **3,610 comments** from two deliveries in different export formats; 3,685 data problems logged and
  handled.
- **649 possible side effects flagged** (616 by the model, 33 more by the keyword safety net) and **682
  comments on the "needs human review" list**. On a hand-checked sample produced by our data generator:
  9 of 9 side effects found.
- **2,026 distinct texts**, labelled by Gemini (1,038), a local model (984) and rules (4); a re-run sends
  nothing.
- **Cost: €0.** Gemini's free tier plus a local model; a run always finishes, whatever Google's load.
- **Key decisions:** never miss a side effect (every layer may only add a flag), labels per text so re-runs
  cost nothing, and a free provider chain. See [Decisions and trade-offs](#decisions-and-trade-offs).

> **About the data.** The case brief came without data files, so
> [scripts/generate_sample_data.py](scripts/generate_sample_data.py) generated fictional exports that
> follow the brief:
> - `data/delivery_1`: 3,100 comment rows;
> - `data/delivery_2`: a different export format, with new, repeated and edited records;
> - `data/labelled_sample.csv`: 20 comments with labels, also from the generator (hand-checked, not
>   labelled by the client's team).
>
> The generator is seeded, so it always produces the same files, and its docstring lists every data
> problem it builds in and why a real export would have it. The pipeline never imports it and does not
> rely on how it works, so real exports run through the same command unchanged.

---

## Contents
1. [Setup and run](#setup-and-run)
2. [How it works](#how-it-works)
3. [Decisions and trade-offs](#decisions-and-trade-offs)
4. [Which model labels a comment](#which-model-labels-a-comment)
5. [How to add a topic](#how-to-add-a-topic)
6. [Fewer model calls](#fewer-model-calls)
7. [Database](#database)
8. [Data problems: what I found, what I did, and why](#data-problems-what-i-found-what-i-did-and-why)
9. [Comments that point to posts that do not exist](#comments-that-point-to-posts-that-do-not-exist)
10. [openFDA: how it is used and its limits](#openfda-how-it-is-used-and-its-limits)
11. [The side-effect rule: how it is enforced](#the-side-effect-rule-how-it-is-enforced)
12. [What happens on a new delivery](#what-happens-on-a-new-delivery)
13. [Results of the last run](#results-of-the-last-run)
14. [Bonuses](#bonuses)
15. [Tests](#tests)
16. [What this means for a real pharma client](#what-this-means-for-a-real-pharma-client)
17. [What I would do next](#what-i-would-do-next)

More detail: [docs/llm.md](docs/llm.md) · [docs/side-effects.md](docs/side-effects.md) ·
[docs/openfda.md](docs/openfda.md) · [docs/testing.md](docs/testing.md) ·
[docs/configuration.md](docs/configuration.md)
---

## Setup and run

You need Python 3.11 or newer, and at least one of the two free LLMs:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # optional: put a Gemini key in GEMINI_API_KEY

# local model (free, no key, no quota):  https://ollama.com  or  brew install ollama
ollama serve &                 # or start the Ollama app
ollama pull qwen2.5:7b         # ~4.7 GB, runs on a 16 GB laptop
```

- **Gemini** (`gemini-3.5-flash`, free tier): get a key at
  [aistudio.google.com/apikey](https://aistudio.google.com/apikey). The key is read only from `.env`, which
  is git-ignored, and is sent only in a request header, never in a URL or a log.
- **Ollama** (`qwen2.5:7b`, local): free, and the comments never leave the machine.

By default (`--llm auto`) the pipeline uses **both**: Gemini first, and the local model for whatever Gemini
cannot do. With only one of them available it uses that one. See
[Which model labels a comment](#which-model-labels-a-comment).

| Command | What it does |
|---|---|
| `python main.py data/delivery_1` | load, clean, enrich, classify one delivery folder; write CSV + report |
| `python main.py data/delivery_2` | the same for the next delivery (any future folder works the same way) |
| `python main.py --classify-only` | no new delivery: label only what is still pending (new, changed or failed), e.g. after Ctrl+C or a quota stop |
| `python main.py --classify-only --relabel-model ollama` | also re-send texts the local model labelled, to Gemini only, once its quota is back |
| `python main.py --classify-only --llm ollama --redo-model ollama` | label the local model's texts again, with any model including the same one (used after the one-text-per-request fix) |
| `python main.py --report-only` | rebuild the CSV and report from the database, no LLM call |
| `python main.py data/delivery_1 --llm ollama` | one provider only: `auto` (default), `gemini`, `ollama`, `offline` (keyword rules, demos/tests), `anthropic` |
| `python scripts/evaluate.py` | bonus A: compare with `data/labelled_sample.csv`, write `output/evaluation.md` |
| `python scripts/compare_models.py --a gemini --n 60 --seed 7` | send texts Gemini already labelled to the local model and compare, write `output/model_comparison.md` (no Gemini request) |
| `python scripts/watch.py` | bonus B: process every new `data/delivery_*` folder automatically |
| `docker compose up --build` | bonus C: PostgreSQL + Ollama + watcher + report at http://localhost:8000/report.html |

Settings (model names, batch sizes, retries, database URL) go in `.env`, all optional: see
[docs/configuration.md](docs/configuration.md) and [.env.example](.env.example).

If no LLM is available at all, the delivery is still loaded. Every unclassified comment is flagged for
review, and the run exits with code 2 and says how to fix it.

---

## How it works

```mermaid
flowchart LR
    A[delivery folder<br/>4 CSV files] --> B[extract<br/>detect delimiter, BOM, encoding,<br/>map renamed columns]
    B --> C[transform<br/>clean values, log every decision]
    C --> D[load<br/>one transaction, idempotent,<br/>versions + orphans]
    D --> E[(database)]
    E --> F[openFDA<br/>top reactions per ingredient]
    E --> G[classify<br/>only new or changed texts<br/>LLM + safety net]
    F --> E
    G --> E
    E --> H[CSV + HTML report]
```

| Step | Module | Notes |
|---|---|---|
| Extract | [insights/extract.py](insights/extract.py) | finds the four files, sniffs `,` / `;`, strips a BOM, maps column aliases (`message` → `comment_text`) |
| Clean | [insights/clean.py](insights/clean.py), [insights/transform.py](insights/transform.py) | pure functions; every change becomes a row in `data_quality_issues` |
| Load | [insights/load.py](insights/load.py) | the whole delivery in one transaction: all or nothing |
| Enrich | [insights/openfda.py](insights/openfda.py) | one count query per active ingredient, refreshed at most weekly |
| Classify | [insights/classify.py](insights/classify.py), [insights/safety.py](insights/safety.py) | prompt in [prompts/classify_comments.md](prompts/classify_comments.md) |
| Report | [insights/results.py](insights/results.py), [insights/report.py](insights/report.py) | Jinja2 template with inline CSS/JS, no external files |

---

## Decisions and trade-offs

The choices I would defend in a review, what I considered instead, and what each one costs. The
sections below explain them in detail.

| Decision | Alternatives | Why | Cost |
|---|---|---|---|
| **Labels per text hash, not per comment** | one label per comment | identical texts are classified once; a comment is re-sent only when its text really changes, so a re-run makes no LLM call | an extra join from comment to label |
| **Keep comments whose post is missing** | drop them, or guess the product | a dropped comment could be a missed side effect; the post is more likely late than wrong (delivery 2 proved it for `PST-0055`) | 12 comments count as "unknown product" until their post arrives |
| **Every layer may only add a side-effect flag** | let the model decide alone | a miss is the one unacceptable error; a false alarm only costs review time | more comments on the review list |
| **Free chain: Gemini, then a local model** | a paid API; Gemini alone | runs end to end for free and always finishes; local comments never leave the machine | the local model is weaker (see [the trade-off](docs/llm.md#the-trade-off)); a real client should pay |
| **Pause Gemini instead of retrying** | retry with backoff | failed tries count against the free daily cap, so retries burned the quota | some batches go to the weaker model during a pause |
| **One text per local request** | batches of 10 | in batches the 7B model put answers under the wrong comment; one text per request makes that impossible | slower local runs |
| **Every answer quotes its comment** | trust the comment id | an answer under a valid but wrong id passes an id check; a quote from another comment does not, for every provider | a few output tokens per answer; a mismatched Gemini batch goes to the slower local model |
| **Merge only exact near-duplicates; no spam rules** | fuzzy or semantic matching; keyword spam rules | one word or another product can turn a harmless text into a side effect | fewer calls saved than possible |
| **SQLAlchemy Core, portable types** | an ORM; SQLite only | the same code on SQLite and PostgreSQL (bonus C), with explicit SQL that is easy to review | more hand-written queries |
| **One static HTML report** | a web app | one file that works offline and on a phone, needs no server, and can be mailed to the safety team | no interaction beyond filters in the page |

---

## Which model labels a comment

**Gemini first, a local model for the rest, and every label records its model.** Gemini's free tier allows
about 20 requests a day, often answers "503: overloaded", and counts every failed try against the 20. Its
first retry logic burned the whole day's quota on retries. So the default (`--llm auto`) is a chain:
- Gemini with 80 texts per request, at most 2 retries, then a 5-minute pause instead of more retries;
- whatever Gemini cannot do goes to `qwen2.5:7b` through Ollama, one text per request (in batches it
  mixed up which answer belonged to which comment);
- every answer quotes the start of its comment, and the shared validation checks the quote for every
  provider. A batch with swapped answers is discarded without another Gemini request: the local model
  takes it one text at a time, or it is flagged for review. The run output counts mismatches per provider;
- runs are resumable (`--classify-only`), and local labels can be upgraded later (`--relabel-model`).

The local model is weaker, which the safety net makes up for: on 60 texts Gemini had labelled, the local
model agreed on the side-effect flag for 56 alone and **60 after the safety net**. For a real client I
would pay for a tier: free tiers have no service level and are no place for health data.
**Details, the diagram and the numbers: [docs/llm.md](docs/llm.md).**

---

## How to add a topic

The topics are defined once, in [insights/topics.py](insights/topics.py): a name and what the model
should use it for. To add one, add one line there:

```python
    "dosage": "How much to take, how often, or the maximum daily amount.",
```

The prompt's topic table and output rules, both response schemas, the validation, the report's
"Topics per product" columns and the evaluation all read it. Then run `pytest`:
[tests/test_topics.py](tests/test_topics.py) fails if anything drifts from that dict, including a second
hard-coded topic list anywhere in the code, prompt or tests. Comments that are already labelled are not
re-sent; to label them again with the new topic, use `--redo-model` (see [docs/llm.md](docs/llm.md)).

---

## Fewer model calls

Four steps keep texts away from the model: each distinct text is labelled once (3,610 comments, 2,026
texts); empty comments get a fixed label; conservative rules label emoji-only comments, @-mentions and
pleasantries; and near-duplicates (differing only in case, punctuation and spacing, same product) are
labelled once. I deliberately did **not** merge similar texts or add keyword rules for spam: one word or
another product can turn a harmless text into a side effect. **Details and savings:
[docs/llm.md#fewer-model-calls](docs/llm.md#fewer-model-calls).**

---

## Database

SQLAlchemy Core, so the same code runs on SQLite (default) and PostgreSQL (Docker). Every table has a
primary key; the arrows are foreign keys.

```mermaid
erDiagram
    products ||--o{ campaigns : "product_id"
    campaigns ||--o{ posts : "campaign_id"
    posts |o--o{ comments : "post_id (NULL while the post is unknown)"
    comments ||--|{ comment_versions : "comment_id"
    comments }o--o| classifications : "current_text_hash = text_hash"
    products }o..o{ openfda_reactions : "active_ingredient = ingredient"
    deliveries ||--o{ comment_versions : "delivery_id"
    deliveries ||--o{ data_quality_issues : "delivery_id"
    deliveries |o--o{ runs : "delivery_id"

    products {
        text product_id PK
        text product_name
        text active_ingredient
        text indication
    }
    campaigns {
        text campaign_id PK
        text product_id FK
        text campaign_name
        text channel
        date start_date
        date end_date
        numeric budget_eur
    }
    posts {
        text post_id PK
        text campaign_id FK
        text channel
        datetime published_at
        text caption
        int likes
        int shares
    }
    comments {
        text comment_id PK
        text post_id FK
        text missing_post_ref
        text author_handle
        datetime created_at
        datetime edited_at
        int like_count
        text current_text_hash
        int current_version_no
        bool is_empty
    }
    comment_versions {
        int version_id PK
        text comment_id FK
        int version_no
        text text_raw
        text text_clean
        text text_hash
        int delivery_id FK
    }
    classifications {
        text text_hash PK
        text topic
        text sentiment
        bool side_effect_flag
        text reason
        text llm_topic
        bool llm_flag
        bool safety_flag
        bool safety_added
        text status
        text model
        text prompt_hash
    }
    openfda_reactions {
        text ingredient PK
        text term PK
        int count
        int rank
        bool is_use_term
        date last_updated
    }
    openfda_fetches {
        text ingredient PK
        datetime fetched_at
        text status
    }
    deliveries {
        int delivery_id PK
        text name
        text files_hash
        text row_counts
    }
    runs {
        int run_id PK
        datetime started_at
        datetime finished_at
        text command
        int delivery_id FK
        text model
        int exit_code
        text stats
    }
    data_quality_issues {
        int issue_id PK
        text issue_key UK
        int delivery_id FK
        text record_id
        text issue_type
        text raw_value
        text action
    }
```

Design choices:
- **`comment_versions` keeps every text a comment ever had.** An edit adds a version instead of
  overwriting, so a side effect that was later edited away is still visible to the reviewer.
- **Labels are stored per text, not per comment** (`classifications.text_hash`). Identical texts ("👍",
  "Danke!") are classified once, and a comment needs a new LLM call only when its text really changes.
  `model` and `prompt_hash` record which model and prompt produced each label.
- **`classifications` keeps the model's raw answer (`llm_*`) next to the final label** and records
  whether the safety net changed it, so every flag can be explained.
- **`runs` records every run of `main.py`**: the command, the model chain, the exit code and the numbers
  the console printed (as JSON), including runs that failed or were stopped with Ctrl+C. The report shows
  the latest 20. I added it after I could not reproduce my own numbers once the terminal was closed.
- **`data_quality_issues` logs every cleaning decision**: the raw value, the action and the row.
  `issue_key` is unique, so a re-run never logs the same issue twice.

---

## Data problems: what I found, what I did, and why

All numbers are from the last run. Every row below is also visible in the report's data-quality
section, with examples. Delivery 1 logged 2,430 issues and delivery 2 logged 1,255.

| Problem | Where (rows in delivery 1 / 2) | What I did | Why |
|---|---|---|---|
| **Different export format**: delivery 2 uses `;`, starts with a BOM and renames columns (`id`, `author`, `post_ref`, `posted_on`, `message`, `reactions`, `modified_on`) | all four files of delivery 2; 1 / 23 renamed columns | delimiter sniffed, BOM stripped, columns mapped through an alias table; an unknown column is logged and ignored, a missing required column stops the load with the accepted names | future exports may look different again; the pipeline must never guess what a column means |
| **Mixed date formats**: ISO, German `21.02.2026 20:58`, US `03/31/2026 06:54 AM`, Unix epoch, mostly without a time zone | comments 1,536 / 837, posts 24 / 5, campaigns 12 / 1 | each format parsed explicitly (`.` means German day-first, `/` means US month-first); stored as UTC | one sortable type; guessing day/month would silently swap dates |
| **Whitespace and line breaks** around and inside texts | comments 244 / 142, posts 2 / 1 | collapsed to single spaces | the same text must give the same hash, or re-runs would call the LLM again |
| **HTML entities and `<br>`** | comments 76 / 35 | decoded, `<br>` becomes a space | the LLM and the reviewer should read the text as written |
| **Mojibake** (`fÃ¼r` instead of `für`) | comments 39 / 23, posts 1 / 0 | re-decoded as UTF-8 when that gives valid text | German umlauts matter for keyword matching ("schwindelig") |
| **IDs in other shapes** (` pst-0001 `, `cmp-003`, ` P002`) | comments 120 / 62, posts 7 / 1, campaigns 2 / 0, products 1 / 1 | trimmed and upper-cased to the canonical form | otherwise comments lose their post, and posts their campaign |
| **Shortened counts** (`1.1k`) | comments 48 / 24, posts 28 / 6 | expanded to 1100 and logged as rounded | keep a number, but be honest that it is approximate |
| **Missing counts** (`-`, `N/A`, `null`) | comments 64 / 36 | stored as NULL (unknown) | 0 likes and "unknown" are different things |
| **Money as free text** (`18.000,00 €`, `12,5k`, `9800.0`) | campaigns 6 / 1 | parsed to a decimal in EUR | budgets must be comparable |
| **Channel spelled many ways** (`IG`, `Insta`, `FB`, `Tik Tok`, `TIKTOK`) | campaigns 7 / 2, posts 44 / 5 | mapped to Instagram / Facebook / TikTok | grouping by channel |
| **Names with stray spaces or odd casing** | products 4 / 3, campaigns 0 / 1 | trimmed; canonical spelling kept | one product must not appear twice in the report |
| **Exact duplicate rows** | comments 30 / 10, posts 1 / 0, products 1 / 0 | dropped (after cleaning) | export glitch; would double-count |
| **Same ID, different values** | comments 10 / 0 | kept the most recently edited row, then the one with most likes; the other is logged | the most recent row is the best guess of the current state |
| **Empty or deleted comments** (`""`, `[deleted]`, only spaces) | comments 14 / 0 | kept and marked `is_empty`; labelled `other` by rule, not sent to the LLM | the comment existed (counts stay true), but there is nothing to classify |
| **Personal data in texts** (emails, phone numbers) | comments 10 / 4 | kept in the database, **masked** before the LLM call and in the report | the client may need the raw text; a third-party LLM and the report do not |
| **Edited comments** (same ID, new text, `edited_at` filled) | 68 comments have more than one version | new version, re-classified; earlier flags stay in review | see [the side-effect rule](#the-side-effect-rule-how-it-is-enforced) |
| **"Edits" that only change whitespace** | comments 0 / 12 | `edited_at` updated, no new version, no LLM call | nothing a reader would see has changed |
| **An older export arriving after a newer one** | comments 68 / 0 (delivery 1 loaded again after delivery 2) | the stored newer text is kept (by `edited_at`, then delivery order) | an old file must not undo an edit |
| **Comments on posts that do not exist** | comments 30 / 2 | kept, linked later; see [the next section](#comments-that-point-to-posts-that-do-not-exist) | |

An empty value in a later export never erases a known value. Campaigns or posts whose parent is
unknown are skipped and logged; that did not happen in this data.

---

## Comments that point to posts that do not exist

**I kept them, linked them as soon as their post arrived, and put every one that is still unlinked on the
"needs human review" list.**

What happened in this data:
- Delivery 1 had **30 comments** on two posts that were not in `posts.csv`: 18 on `PST-0055` and 12 on
  `PST-0056`.
- Delivery 2 delivered `PST-0055`, so its **18 comments were linked automatically**.
- `PST-0056` is still missing, so **12 comments** have no post. Delivery 2 also re-delivered 2 of them.

How it works: such a comment is stored with `post_id = NULL` and the reference in `missing_post_ref`. The
`posts |o--o{ comments` relationship allows this, and a foreign key never points to a post that does not
exist. After every load, comments whose post has arrived are linked (`orphan_relinked` in the log).

Why not drop them?
- **A dropped comment could be a missed side effect.** It is still a real person writing about a
  product. The side-effect rule says a miss is the one thing we must not allow, so these comments are
  classified like every other.
- **The post is more likely late than wrong.** Exports are cut at different times; a post published just
  before the cut can be missing from `posts.csv` while its comments are there. Delivery 2 proved this for
  `PST-0055`.
- **No invented data.** I do not guess the product from the comment text, because a wrong guess would
  attach a side effect to the wrong product. Unlinked comments count as "unknown" in the per-product
  numbers.
- **A human sees them.** In the review list they appear as "post PST-0056 not in data", so someone can ask
  the data provider for the missing post.

---

## openFDA: how it is used and its limits

One count query per active ingredient lets openFDA do the counting
(`search=patient.drug.openfda.generic_name:"OMEPRAZOLE"&count=patient.reaction.reactionmeddrapt.exact&limit=15`).
The 15 most-reported reaction terms are stored in `openfda_reactions`, refreshed at most weekly, with a
saved snapshot as a fallback when the API is down. The report shows them next to the side effects named
in the comments.

| Ingredient (product) | Top reactions reported to openFDA (data as of 2026-10-28) |
|---|---|
| Doxylamine succinate (Calmeryn Night) | somnolence, fatigue, nausea, dizziness, insomnia, headache, … |
| Omeprazole (Gastrelle) | chronic kidney disease, nausea, fatigue, diarrhoea, acute kidney injury, … |
| Hydrocortisone (Dermolyx) | fatigue, pain, arthralgia, nausea, diarrhoea, rash, … |

The comparison is context, not evidence: these are voluntary US reports, not risk; they cover every
product with that ingredient in any form (tablets, not only the cream); and some terms describe use, not
reactions. **Limits in full: [docs/openfda.md](docs/openfda.md).**

---

## The side-effect rule: how it is enforced

*Never miss a possible side effect; a false alarm is fine.* Every layer may only **add** a flag:
1. **The prompt** says "when unsure, flag it", with examples of what counts and what does not.
2. **Structured output, validated:** a missing, extra or invalid answer counts as a failure.
3. **A keyword safety net** (German and English, negation-aware) flags what the model missed.
4. **Flag and topic agree:** a flag forces `topic = side_effect`, as the brief requires.
5. **Failure means flagged:** a failed text is flagged, listed for review and retried next run.
6. **Edits cannot hide a side effect:** an earlier flagged version stays on the review list.
7. **Not yet classified means flagged** in the CSV and the report.
8. **Older labels get today's safety net:** every run re-checks stored labels against the current lexicon.

Measured: all 9 side effects in the generator's hand-checked sample found; the safety net caught all 4
flags the local model missed against Gemini; 34 hard cases (hearsay, slang, typos, "no side effects,
except …") pass with the model answering "no side effect". **Details: [docs/side-effects.md](docs/side-effects.md).**

---

## What happens on a new delivery

`python main.py data/delivery_3` (or the watcher) runs the same steps:

- **Load (one transaction).** New records are inserted, changed ones updated, identical ones skipped.
  Records missing from the new delivery are **not** deleted, because an export can be partial.
  Delivery 2 had 1,640 comment rows: 550 new comments, the rest already known, 68 with changed text.
- **No duplicates.** Primary keys plus "write only when a value differs". Running a delivery a second
  time changes nothing and logs no new issues: `0 new in the log`.
- **LLM only for new or changed texts.** A text is sent only if its hash has no label yet, or its last
  attempt failed. A re-run makes **no LLM call**. Whitespace-only edits make none either, and an older
  export cannot overwrite a newer edit.
- **Classification is saved batch by batch,** separately from the load. An interrupted run loses only
  the requests in flight that never answered; `python main.py --classify-only` finishes the rest.
- **Orphans** waiting for their post are linked when it arrives.
- **openFDA** is refreshed only if the stored data is older than a week.
- **Outputs**: the CSV and the report are rebuilt from the whole database every run, so they always
  show the current state of all deliveries. The report's delivery history lists every load, and its
  run history every run, with the texts sent, the models used and the exit code.

---

## Results of the last run

From the database after the last run (`python main.py --classify-only` on 2 December 2026: nothing
pending, no LLM call; run 2 in the `runs` table):

| | |
|---|---:|
| Comments (both deliveries) | 3,610 |
| Distinct texts | 2,026 |
| Labelled by Gemini (`gemini-3.5-flash`) | 1,038 texts, 2,401 comments |
| Labelled by the local model (`ollama/qwen2.5:7b`) | 984 texts, 1,194 comments |
| Labelled without a model (empty or deleted, rules) | 4 texts, 15 comments |
| Flagged as a possible side effect | **649** comments: 616 by the model, 33 more by the safety net |
| Needs human review | **682**: the 649 flagged, plus 33 whose earlier version was flagged; 12 of them also have no post yet |

| Product | Comments | Flagged | Positive | Neutral | Negative |
|---|---:|---:|---:|---:|---:|
| Calmeryn Night (sleep aid) | 1,271 | 224 | 379 | 574 | 318 |
| Dermolyx (itch and eczema cream) | 1,292 | 220 | 377 | 597 | 318 |
| Gastrelle (heartburn) | 1,035 | 204 | 346 | 425 | 264 |
| no post yet (`PST-0056`) | 12 | 1 | 3 | 7 | 2 |

Topics across all comments: effect 1,028, other 766, side_effect 649, usage_question 485,
price_availability 440, spam 242. Sentiment per campaign and the side-effect terms per product next to
openFDA's are in the report.

---

## Bonuses

### A: Check the AI
[scripts/evaluate.py](scripts/evaluate.py) compares our labels with `data/labelled_sample.csv`
(a hand-checked sample produced by our data generator, so a sanity check, not an independent benchmark)
and writes
[output/evaluation.md](output/evaluation.md). It reports:
- agreement for topic, sentiment and flag;
- side-effect recall and precision, **with and without the safety net**;
- a topic confusion table;
- every disagreement, with our reason.

Result on the 20 labelled comments: topic 20/20, sentiment 16/20, side-effect flag 20/20; all 9 side
effects found with and without the safety net. Per model: Gemini labelled 14 (sentiment 12/14), the local
model 6 (sentiment 4/6). 20 comments are too few to tell 95 % recall from 99 %; see
[What I would do next](#what-i-would-do-next).

With `--llm offline` (keyword rules only) the pipeline flags the same 649 comments. The generated data
and the lexicon share assumptions, so this data cannot show what the LLM adds; real comments would.

**Where it goes wrong, and why.** All 4 disagreements are sentiment, and all are on the line between
neutral and negative. The topic and the flag agree on every comment.
- 3 times the sample says negative and we said neutral: a worried question ("Kribbeln in den Händen, kann
  das von Gastrelle kommen?"), hearsay ("Meine Oma hat davon Herzrasen bekommen") and a stock complaint
  with a 🙂.
- Once it was the other way round: "Keine Nebenwirkungen, außer dass ich morgens total müde bin" is
  neutral in the sample and negative for us.

The cause is the definition, not the model. The prompt defines sentiment as **the writer's attitude to
the product** (so a side-effect report can be positive), while the generator's labels follow the tone of
what happened (a side effect is bad news). Both are defensible. The fix is to agree on one definition with
the client's team and add their borderline examples to the prompt. Sentiment never decides a
side-effect flag, so this does not touch the side-effect rule.

### B: Automate it
[scripts/watch.py](scripts/watch.py) watches `data/` for new `delivery_*` folders. It needs only the
standard library, so it works the same on macOS, Linux and in Docker.
- A folder is processed **once**, after its files have not changed for 10 seconds, so a half-copied
  export is never loaded.
- A folder that is already in the database is skipped, even after a restart.
- If a delivery fails, the watcher logs it, keeps going and retries that folder after 5 minutes.
- `--once` scans a single time and exits, for cron:
  `*/10 * * * * cd /path && .venv/bin/python scripts/watch.py --once`.

### C: Docker with PostgreSQL
`docker compose up --build` starts five services:

| Service | What it does |
|---|---|
| `db` | PostgreSQL 16, data in a named volume |
| `ollama` | the local model server, models in a named volume |
| `ollama-pull` | one-shot: pulls `OLLAMA_MODEL` (default `qwen2.5:7b`, 4.7 GB) and exits; the pipeline starts after it |
| `pipeline` | the watcher, with `DATABASE_URL` pointing at PostgreSQL |
| `web` | serves `output/` at http://localhost:8000/report.html |

The schema uses only portable types (`TEXT` instead of `VARCHAR(n)`, which PostgreSQL enforces and
SQLite ignores). The whole test suite also runs against a real PostgreSQL 16 by setting
`TEST_DATABASE_URL`, and it passes there. The CSV export is byte-identical on SQLite and PostgreSQL.

The pipeline reaches the `ollama` service at `http://ollama:11434` (set in `docker-compose.yml`, so it
overrides `.env`). Docker on macOS has no GPU access, so there the model runs on the CPU and is slower.
To use an Ollama running on the Mac itself, set the pipeline's `OLLAMA_HOST` to
`http://host.docker.internal:11434`. Docker is not installed on my machine, so CI proves it instead: on
every push it builds the image, starts PostgreSQL with `docker compose`, lets the watcher load both
deliveries and checks the database and the CSV (the offline keyword provider stands in for the LLM there).

---

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest            # 461 tests, about 5 s, no network, no Ollama, never reads your .env
ruff check .
TEST_DATABASE_URL=postgresql+psycopg://user@host/db python -m pytest   # the same suite on PostgreSQL
```

[CI](.github/workflows/tests.yml) runs on every push: ruff and the suite on SQLite (Python 3.11), the suite
on PostgreSQL 16, and both deliveries through `docker compose` with PostgreSQL.
**What the tests cover: [docs/testing.md](docs/testing.md).**

---

## What this means for a real pharma client

In the EU, as I read GVP Module VI, a company should regularly screen the social media it runs for
possible reports of suspected side effects, so the review list feeds a regulated process. A real rollout
needs a named reviewer with a deadline, a stored decision per comment, a full audit trail and no free-tier
models. **Details and caveats: [docs/side-effects.md](docs/side-effects.md#what-this-means-for-a-real-pharma-client).**

---

## What I would do next

- **A review workflow.** Let the safety expert mark each flagged comment as reviewed, with the decision
  and their name, stored in the database. Reviewed comments then leave the list, and a later edit puts
  them back.
- **A bigger labelled sample.** 20 comments cannot show whether recall is 95 % or 99 %. A few hundred
  labelled comments, with extra weight on borderline cases, would let me tune the prompt and the safety
  net against real misses.
- **A second opinion for "no side effect".** Send every comment Gemini did *not* flag to the local model as
  well, with a recall-only question. Disagreements go to review. It costs no quota, because the second
  model runs locally.
- **Better openFDA matching.** Filter by route (topical for the cream) and exclude reports where the
  ingredient is not the suspect drug. Add EU data for a German market.
- **Upgrade local labels automatically.** Run `--classify-only --relabel-model ollama` on a schedule
  after Gemini's quota resets (08:00 UTC), so the stronger model gets the last word without anyone
  remembering to do it.
- **Schema migrations** (Alembic) instead of the small "add a missing column" steps in `db.init_db`.
- **Tell the data provider.** Send a short data-quality summary back with each delivery: missing posts,
  conflicting duplicates and date formats, so the exports get better at the source.
