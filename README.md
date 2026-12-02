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

> **About the data.** The case brief came without data files, so
> [scripts/generate_sample_data.py](scripts/generate_sample_data.py) generated fictional exports that
> follow the brief:
> - `data/delivery_1`: 3,100 comment rows;
> - `data/delivery_2`: a different export format, with new, repeated and edited records;
> - `data/labelled_sample.csv`: 20 labelled comments.
>
> The generator is seeded, so it always produces the same files, and its docstring lists every data
> problem it builds in and why a real export would have it. The pipeline never imports it and does not
> rely on how it works, so real exports run through the same command unchanged.

---

## Contents
1. [Setup and run](#setup-and-run)
2. [How it works](#how-it-works)
3. [Which LLM classifies a comment](#which-llm-classifies-a-comment)
4. [Fewer texts to the model](#fewer-texts-to-the-model)
5. [Database](#database)
6. [Data problems: what I found, what I did, and why](#data-problems-what-i-found-what-i-did-and-why)
7. [Comments that point to posts that do not exist](#comments-that-point-to-posts-that-do-not-exist)
8. [openFDA: how it is used and its limits](#openfda-how-it-is-used-and-its-limits)
9. [The side-effect rule: how it is enforced](#the-side-effect-rule-how-it-is-enforced)
10. [What happens on a new delivery](#what-happens-on-a-new-delivery)
11. [Results of the last run](#results-of-the-last-run)
12. [Bonuses](#bonuses)
13. [Tests](#tests)
14. [What I would do next](#what-i-would-do-next)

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
[Which LLM classifies a comment](#which-llm-classifies-a-comment).

| Command | What it does |
|---|---|
| `python main.py data/delivery_1` | load, clean, enrich, classify one delivery folder; write CSV + report |
| `python main.py data/delivery_2` | the same for the next delivery (any future folder works the same way) |
| `python main.py --classify-only` | no new delivery: label only what is still pending (new, changed or failed), e.g. after Ctrl+C or a quota stop |
| `python main.py --classify-only --relabel-model ollama` | also re-send texts the local model labelled, to Gemini only, once its quota is back |
| `python main.py --report-only` | rebuild the CSV and report from the database, no LLM call |
| `python main.py data/delivery_1 --llm ollama` | one provider only: `auto` (default), `gemini`, `ollama`, `offline` (keyword rules, demos/tests), `anthropic` |
| `python scripts/evaluate.py` | bonus A: compare with `data/labelled_sample.csv`, write `output/evaluation.md` |
| `python scripts/watch.py` | bonus B: process every new `data/delivery_*` folder automatically |
| `docker compose up --build` | bonus C: PostgreSQL + watcher + report at http://localhost:8000/report.html |

Settings in `.env`, all optional (see [.env.example](.env.example)):

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `auto` | `auto` = Gemini, then Ollama; or a single provider |
| `GEMINI_API_KEY` | (none) | without one, `auto` uses Ollama only |
| `GEMINI_MODEL` | `gemini-3.5-flash` | model name |
| `GEMINI_BATCH_SIZE` | `80` | texts per request. The free tier caps requests (about 20 a day), not texts |
| `GEMINI_MAX_RETRIES` | `2` | retries per batch on 429 / 5xx / network errors (Google's `retryDelay` is honoured) |
| `GEMINI_COOLDOWN` | `300` | seconds Gemini is paused after a batch runs out of retries |
| `GEMINI_RPM` | `8` | requests per minute, below the free-tier limit |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server (from Docker: `http://host.docker.internal:11434`) |
| `OLLAMA_MODEL` | `qwen2.5:7b` | local model; must be pulled |
| `OLLAMA_BATCH_SIZE` | `10` | texts per request (small models lose track of long lists) |
| `LLM_CONCURRENCY` | `4` | batches in flight at once |
| `DATABASE_URL` | `sqlite:///insights.db` | any SQLAlchemy URL; PostgreSQL works too |
| `OPENFDA_OFFLINE` | off | no openFDA request; use stored data or the saved snapshot |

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

## Which LLM classifies a comment

**The problem.** Gemini's free tier was the first choice: it needs no payment and is a strong model. In
practice it could not finish a run:
- it allows about **20 requests per day**;
- it often answers **"503: model overloaded"**, because free-tier traffic has the lowest priority;
- **every failed try counts against the 20**.

Over two days, overload errors used up the daily quota before a single new comment was classified.
Waiting does not scale: a pipeline that stops whenever one cloud API is busy is fragile. Paying would fix
the quota but not the dependency.

**The solution: a chain of providers** (`--llm auto`, [insights/classify.py](insights/classify.py)
`ChainProvider`):

```mermaid
flowchart LR
    B[batch of 80 texts] --> Q{Gemini available?<br/>not paused, quota left}
    Q -- yes --> G[Gemini<br/>1 request for 80 texts]
    Q -- no --> O[Ollama qwen2.5:7b<br/>local, chunks of 10]
    G -- ok --> V[validate + safety net]
    G -- "503 / 429 / bad answer<br/>after 2 retries: pause 5 min" --> O
    G -- "text missing or invalid" --> O
    G -- "daily quota used up:<br/>off for this run" --> O
    O -- ok --> V
    O -- fails too --> F[stored failed + flagged,<br/>retried next run]
    V --> DB[(classifications:<br/>provider + model per text)]
```

1. **Gemini first, wasting as little quota as possible.**
   - It sends 80 texts per request.
   - It retries at most twice, using Google's `retryDelay` when one is given.
   - After that it **pauses for 5 minutes**. Batches during the pause go to the local model **without a
     Gemini request**.
   - A used-up daily quota switches Gemini off for the rest of the run.
2. **A local model takes over** whatever Gemini could not do: a failed request, a paused Gemini, or a
   single text missing or invalid in Gemini's answer. It runs through [Ollama](https://ollama.com)
   (`qwen2.5:7b`, about 3 s per text on a laptop).
   - It uses the same prompt file, the same user message and the same JSON schema. Ollama's `format`
     forces valid JSON.
   - It gets the same validation and the same safety net.
3. **Every label records its model** (`classifications.provider` / `model`): `gemini-3.5-flash` or
   `ollama/qwen2.5:7b`. The report header says "Labelled by: gemini-3.5-flash (n texts) ·
   ollama/qwen2.5:7b (m texts)", and each review item shows its model. `scripts/evaluate.py` reports
   agreement per model.
4. **Nothing is lost if both fail.** The texts are stored as failed, flagged for review and retried next
   run.
5. **Runs can stop and resume at any point.** Each batch is committed on its own as soon as it is
   labelled. On Ctrl+C no new request starts, the batches already in flight are awaited and saved, and
   the run exits with code 130. A crash or a quota stop keeps everything done so far as well.
   `python main.py --classify-only` then sends only what is still pending.
6. **Local labels can be upgraded later.** `python main.py --classify-only --relabel-model ollama`
   re-sends the texts whose label came from a model starting with `ollama`, **to the other models
   only** (here: Gemini).
   - A label is only replaced by a new successful one: if Gemini is paused or out of quota, the local
     label simply stays.
   - New or failed texts in the same run still use the whole chain.
   - The prefix is matched literally.

**Why this is the right trade-off:**
- **Free and always finishes:** no payment, no quota left to run out.
- **Better privacy:** health-related comments classified locally never leave the machine.
- **The side-effect rule does not depend on which model answered:** the keyword safety net only adds
  flags, so a weaker local model can only cause extra review work, never a hidden side effect.
- **Measured, not assumed:** on 30 texts Gemini had already labelled, the local model agreed on the
  final side-effect flag for 29. It missed none of Gemini's flags; the one difference was an extra flag.
  ⟨TBD: larger comparison⟩.

---

## Fewer texts to the model

Every text sent costs Gemini quota or local compute time. Before any model is called,
[insights/prefilter.py](insights/prefilter.py) removes what needs no model, in this order:

1. **Empty or deleted** comments get a fixed label (as before).
2. **Rules** label comments that carry no content a model could judge:
   - **emoji only**, and only if every emoji is on a short list with a clear, non-medical meaning
     (😍 👍 ❤️ … positive, 👎 😡 💔 … negative). 🤢, 😷, 😴 or any unknown emoji go to the model;
   - **only @-mentions**;
   - **a short list of pleasantries**: "Danke für die Tipps!", "Erster!", "Schöne Bilder 😍",
     "Thanks". Harmless fillers ("Update:", "Also", "lg", "xD") and listed emoji may surround them.
     "Super" or "Hilft gut" are deliberately not on the list: on a product post they can be about the
     effect.

   **A rule never fires** on a text with a `?`, a digit, or anything the side-effect lexicon finds. Rules
   never set the side-effect flag, and the safety net still runs on the text.
3. **Near-duplicates** are labelled once. Texts count as near-duplicates when only case, punctuation and
   spacing differ (`label_key`: NFKC, casefold, no punctuation, single spaces); every word, digit and
   emoji is kept. They must also be about **the same product**: "macht müde" is the intended effect of
   a sleep aid but a side effect of a heartburn drug.
   - If a model already labelled such a text in an earlier run, its answer is copied: **no call at all**.
   - Otherwise one text per group is sent and its answer copied to the others.
   - **The safety net runs on every copy's own text.** If the batch fails, **every member of the group
     is flagged** and retried next run.
   - `--relabel-model` texts skip both steps and never copy the label they are meant to replace.

`classifications.label_source` records how each label was made: `llm`, `dedup`, `rule` or `empty`.
Older databases get the column automatically. The run summary prints:
- the texts handled by rules and as near-duplicates;
- the texts sent and the requests saved.

The report shows "comments labelled without a model call" as a headline. Its delivery table shows, per
delivery, how many texts went to a model and how many did not.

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
- **`data_quality_issues` logs every cleaning decision**: the raw value, the action and the row.
  `issue_key` is unique, so a re-run never logs the same issue twice.

---

## Data problems: what I found, what I did, and why

All numbers are from the last run. Every row below is also visible in the report's data-quality
section, with examples. Delivery 1 logged 2,362 issues and delivery 2 logged 1,255.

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
| **An older export arriving after a newer one** | handled, 0 in this data | the stored newer text is kept (by `edited_at`, then delivery order) | an old file must not undo an edit |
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

For each product's active ingredient, one query lets openFDA do the counting
([insights/openfda.py](insights/openfda.py)):

```
https://api.fda.gov/drug/event.json
  ?search=patient.drug.openfda.generic_name:"OMEPRAZOLE"
  &count=patient.reaction.reactionmeddrapt.exact
  &limit=15
```

The 15 most-reported reaction terms (MedDRA) are stored in `openfda_reactions` with their count, rank and
the data's `last_updated` date. Last fetch: live API, data as of **2026-10-28**.

| Ingredient (product) | Top reactions reported to openFDA |
|---|---|
| Doxylamine succinate (Calmeryn Night) | somnolence, fatigue, nausea, dizziness, insomnia, headache, … |
| Omeprazole (Gastrelle) | chronic kidney disease, nausea, fatigue, diarrhoea, acute kidney injury, … |
| Hydrocortisone (Dermolyx) | fatigue, pain, arthralgia, nausea, diarrhoea, rash, … |

In the report, each product's side-effect terms from the comments appear next to openFDA's list, and terms
that appear in both lists are highlighted.

Making it robust:
- requests are retried with backoff;
- data is refreshed at most once a week, which keeps re-runs fast and polite;
- if the API is down, the last stored data is kept, or the saved snapshot of real responses
  ([reference/openfda_snapshot.json](reference/openfda_snapshot.json)) is loaded and marked `snapshot`.

**Limits, and why the comparison is context, not evidence:**
- **Counts are reports, not risk.** FAERS collects voluntary reports. A high count means "often reported",
  not "often happens", and there is no denominator.
- **US data.** The products are sold in Germany; EU data (EudraVigilance) would fit better but has no simple
  open count API.
- **The search matches every product with that ingredient, in any form.** Hydrocortisone reports are
  dominated by tablets and injections, while Dermolyx is a cream, which explains terms like arthralgia.
  Omeprazole's list is dominated by long-term prescription use (kidney disease).
- **Reports list all drugs a patient took.** A reaction is counted for doxylamine even if another drug
  caused it.
- **Some terms are not reactions** but describe use: `DRUG INEFFECTIVE`, `OFF LABEL USE`, `UNDERDOSE`,
  `MATERNAL EXPOSURE DURING PREGNANCY`. These are marked `is_use_term`, shown greyed out and never
  highlighted.
- **Different words.** Comment terms come from colloquial German and English mapped to MedDRA-style
  terms, so the overlap is approximate.

---

## The side-effect rule: how it is enforced

*Never miss a possible side effect; a false alarm is fine.* Every layer may only **add** a flag, never
remove one:

1. **The prompt** ([prompts/classify_comments.md](prompts/classify_comments.md)) says "when unsure, flag it".
   It lists what counts:
   - mild, uncertain or hearsay effects;
   - "no side effects, except …";
   - rebound after stopping;
   - overdose, children, pregnancy;
   - questions that name a symptom.

   It also lists what does not: the intended effect (sleepiness from a sleep aid at bedtime), or the
   product simply not working. Comment text is declared data, never instructions, which guards against
   prompt injection.
2. **Structured output, validated.** The answer must match a JSON schema and a strict pydantic model.
   A missing, extra or invalid result counts as a failure (step 5).
3. **A keyword safety net** ([insights/safety.py](insights/safety.py)) runs after the LLM. About 40
   German/English symptom patterns plus risky situations (overdose, a child swallowing the product,
   pregnancy, rebound). It understands negation ("kein Schwindel" does not count, but "keine
   Nebenwirkungen, außer müde" does). It ignores the intended effect unless there is a cue that it was
   unwanted ("am nächsten Morgen", "beim Autofahren"). If it finds something the LLM did not flag, it
   adds the flag and says so in the reason.
4. **Flag and topic agree.** A flag forces `topic = side_effect`, and `topic = side_effect` forces the flag,
   as the brief requires.
5. **Failure means flagged.** If a batch fails (timeout, invalid answer, quota used up, model overloaded),
   every comment in it is stored as `failed`, flagged, and listed for review with the reason. The next
   run retries it automatically.
6. **Edits cannot hide a side effect.** If a comment is edited and the new text is harmless, it stays on
   the review list with its earlier text, marked "earlier version".
7. **Not yet classified means flagged.** In the CSV and report, a comment without a label is exported
   as `side_effect, true`, never as harmless.

How well this works is measured in [output/evaluation.md](output/evaluation.md) (bonus A): ⟨TBD⟩.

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
  show the current state of all deliveries. The report's delivery history lists every load.

---

## Results of the last run

⟨TBD: filled in from the final run: comments, distinct texts, classified by Gemini, flagged (by the
model / added by the safety net), needs human review, sentiment and topics per product.⟩

---

## Bonuses

### A: Check the AI
[scripts/evaluate.py](scripts/evaluate.py) compares our labels with `data/labelled_sample.csv` and writes
[output/evaluation.md](output/evaluation.md). It reports:
- agreement for topic, sentiment and flag;
- side-effect recall and precision, **with and without the safety net**;
- a topic confusion table;
- every disagreement, with our reason.

⟨TBD: summary of the final evaluation.⟩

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
`docker compose up --build` starts three services:

| Service | What it does |
|---|---|
| `db` | PostgreSQL 16, data in a named volume |
| `pipeline` | the watcher, with `DATABASE_URL` pointing at PostgreSQL |
| `web` | serves `output/` at http://localhost:8000/report.html |

The schema uses only portable types (`TEXT` instead of `VARCHAR(n)`, which PostgreSQL enforces and
SQLite ignores). The whole test suite also runs against a real PostgreSQL 16 by setting
`TEST_DATABASE_URL`, and it passes there. The CSV export is byte-identical on SQLite and PostgreSQL.

The containers reach an Ollama running on the host through `OLLAMA_HOST=http://host.docker.internal:11434`
in `.env`. Ollama is not a compose service, because a model inside Docker on a Mac runs without the GPU.

---

## Tests

```bash
pip install -r requirements-dev.txt
pytest                      # 401 tests, about 5 s, no network, no Ollama needed
ruff check .
TEST_DATABASE_URL=postgresql+psycopg://user@host/db pytest   # the same suite on PostgreSQL
```

The tests need no network. openFDA is switched off with `OPENFDA_OFFLINE`, and fake providers stand in
for the LLM. [tests/test_pipeline.py](tests/test_pipeline.py) runs whole deliveries end to end:
- de-duplication;
- renamed columns with semicolons;
- an orphan kept and later linked;
- a re-run making no LLM call;
- a whitespace-only edit not being re-sent;
- an old export that cannot undo an edit;
- an edited-away side effect staying in review;
- a failing LLM flagging everything;
- HTTP 429 retries;
- a used-up daily quota stopping without waiting;
- Ctrl+C after the first batch keeping that batch (and the batches in flight), then `--classify-only`
  sending only the rest.

[tests/test_ollama.py](tests/test_ollama.py) and [tests/test_chain.py](tests/test_chain.py) fake both HTTP
APIs and cover:
- the Ollama request shape (same schema, prompt and user message as Gemini);
- the "run `ollama pull qwen2.5:7b`" message;
- the fallback on a 503, with no request at all to a paused Gemini;
- the daily quota switching Gemini off without stopping the run;
- a text missing from Gemini's answer going to Ollama;
- both providers failing;
- the model tag in the report, and per row: Gemini for the first batch, Ollama for the rest.

[tests/test_relabel.py](tests/test_relabel.py) covers `--relabel-model ollama`:
- only the texts the local model labelled are re-sent, and only to Gemini;
- a failing or out-of-quota Gemini leaves those labels untouched;
- the prefix is matched literally (`%` and `_` are not wildcards).

[tests/test_prefilter.py](tests/test_prefilter.py) covers the prefilter:
- `label_key` merges only case, punctuation and spacing differences;
- the rules never fire on "Danke, aber mir ist übel", "Danke?", "Super", digits, 🤢, or a handle such
  as `@schwindelig_anna`;
- a near-duplicate from an earlier delivery causes no call and is still flagged by the safety net;
- texts for different products are never merged;
- a failed batch flags every near-duplicate.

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
- **Schema migrations** (Alembic) and **CI** (GitHub Actions running the suite on SQLite and PostgreSQL).
- **Tell the data provider.** Send a short data-quality summary back with each delivery: missing posts,
  conflicting duplicates and date formats, so the exports get better at the source.
