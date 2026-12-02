# AI log

## Tools I used

| Tool | What for |
|---|---|
| **Claude Code** (Claude Opus 5.5, in VS Code) | Pair programmer: wrote most of the code and tests from my step-by-step instructions, ran the pipeline and the tests, and checked its own work by deliberately breaking code to see whether a test fails. |
| **Google Gemini** (`gemini-3.5-flash`, free tier) | Inside the pipeline: classifies each comment (topic, sentiment, side-effect flag, reason). The prompt is in [prompts/classify_comments.md](prompts/classify_comments.md). |
| **Qwen 2.5 7B via Ollama** (local) | Inside the pipeline: classifies whatever Gemini cannot (overloaded, daily cap reached), with the same prompt and schema, one comment per request. How often each model agrees with the hand-checked sample produced by our data generator is in [output/evaluation.md](output/evaluation.md), and how often it agrees with Gemini in [output/model_comparison.md](output/model_comparison.md). |

**How I worked with it.** I gave the AI one step at a time, with the rules for that step (for example the
five exact CSV columns, or "a failed LLM call means flag for review"). I read each change, ran it, and
committed it as its own step. Decisions I made myself include:
- generating fictional data, because the brief came without any data files;
- using Gemini's free tier, so the pipeline runs without paid API keys;
- PostgreSQL for the Docker bonus;
- finishing the classification with bigger batches instead of paying for more quota;
- a local model as the fallback, so a run always finishes for free;
- one comment per local request, and labelling the local model's 984 texts again, after the ID mix-up
  below.

## Five things the AI got wrong, and how I noticed

### 1. Its tests did not test what they claimed
Two safety tests were meant to prove that the tests never call the real openFDA API, and that a used-up
Gemini quota stops all requests. Both passed, but proved nothing. The code bound the real HTTP
function as a default argument when the module was loaded, so the test's replacement was never used.

**How I noticed:** I had the AI break the code on purpose (remove the guard, remove the quota check). The
tests still passed, which a real test must not do. Fixed by patching the function the code really calls,
failing the test at teardown if any request slips through, and adding a test with three parallel batches
in which the quota runs out.

### 2. A schema that only worked on SQLite
The first schema used `VARCHAR(n)` columns. SQLite ignores the length; PostgreSQL enforces it, so a long
comment would have crashed the load in the Docker setup (bonus C). Every test passed, because they ran on
SQLite.

**How I noticed:** Docker is not installed on my machine, so I ran the whole test suite against a real
PostgreSQL 16 (embedded with `pgserver`) through a `TEST_DATABASE_URL` switch. The long-text tests failed
there. Fixed by using `TEXT` everywhere (commit `aaecdf2`). The suite now passes on both databases.

### 3. Retrying "overloaded" errors burned the free daily quota
Gemini's free tier allows about 20 requests per day. The AI's retry logic tried each batch up to 5 times
when Google answered "503: model overloaded". That is a sensible default for a paid key, but it assumed
failed requests are free. They are not: Google counts them against the daily quota. One run used up the
whole day's quota without classifying a single new comment.

**How I noticed:** the run stopped with "daily quota used up" after only 2 batches. The errors stored in
the database showed that every request had been a 503, so the quota had gone on retries. The first fix
(commit `140d5eb`) stopped the run after 3 tries to save the quota. It was not enough: on 2 December four
runs (12:16, 13:17, 14:18 and 15:19 UTC) each sent 85 texts and got `ok: 0`, with 1,503 texts waiting. I
decided the pipeline must finish for free, whatever Google's load. Commits `7898e2e` and `a88b6a4` made
Gemini the first link of a chain:
- at most 2 retries, then a 5-minute pause instead of more retries;
- off for the run when the daily quota is used up;
- 80 texts per request, because the cap counts requests, not texts;
- whatever it cannot do goes to a local model through Ollama, and every label records which model made it.

With the chain every comment got a label: Gemini's labels now cover 1,038 distinct texts, the local
model's 984. Nothing was lost along the way: unclassified comments were flagged for human review the
whole time.

### 4. The local model mixed up which answer belongs to which comment
The AI sent the local model 10 comments per request and matched the answers back by comment ID only. A
7B model sometimes wrote a comment's answer under its neighbour's ID. Every ID was valid, so the
validation passed. In the comparison sample, "Endlich schlafe ich wieder durch 😴" got the reason "Nausea
after taking the product", and the comment that really described nausea was reported as "missing from
the model output".

**How I noticed:** while writing up the model comparison, the reasons in
[output/model_comparison.md](output/model_comparison.md) did not fit their comments. Fixed in commit
`675ddde`: one comment per local request, so an answer cannot land on the wrong comment, and any answer
with an ID that is not in the batch, or an ID twice, fails the whole batch (for Gemini too). Then
`--redo-model` (commit `863cea7`) labelled the local model's 984 texts again: 2,871 s, no failure.
- **21 texts lost their flag.** I read every one: each old reason described a different comment ("Way too
  expensive for what it is" had "Reports dizziness as a possible side effect").
- **No text gained a flag.** The 18 that the model now flags itself had already been flagged by the
  safety net, so the mix-up never hid a side effect.
- **The comparison on the same 60 texts improved:** flag agreement with Gemini went from 52/59 (88 %) to
  56/60 (93 %) for the model alone, and from 57/59 (97 %) to 60/60 (100 %) after the safety net, with no
  failed text (before: 1).

### 5. Tests that depended on my own `.env`
One script test loaded the real `.env` into the environment, and every test after it saw my settings.
My `.env` had `OLLAMA_BATCH_SIZE=10`, so tests about the batch size passed in the full suite and would
fail on a clean checkout.

**How I noticed:** after the one-comment fix, a test that expects batches of 10 still passed in the full
run but failed when run alone. Fixed in commit `55d9a94`: the tests replace `load_dotenv` with a no-op
before anything imports it. That exposed three more tests that had only passed because of my `.env`.

### Smaller corrections
- **Gemini labelled 0 texts at first:** the AI chose `gemini-2.5-flash`, which Google no longer offers to
  new API keys, so every request was refused. The run labelled nothing and flagged everything. Fixed by
  correcting the model name in `.env`; the default became `gemini-3.5-flash`.
- **Gaps in the AI's keyword lexicon:** it knew "schwindelig" but not the common spelling "schwindlig",
  and it missed "Dünnpfiff", "wie erschlagen", "blotchy" and "feeling a bit sick". I found them by
  writing hard cases from how people actually write, not from what the lexicon knew. They are now
  regression tests, and every run re-checks stored labels against the current lexicon.
- **Test wrote into the project:** a watcher test wrote report files into the project's own `output/`
  folder. I saw them appear in `git status`. Fixed by passing an output folder through.
- **Wrong label in the report:** comments labelled by the offline keyword rules were shown as "flagged by LLM". I
  saw it when I opened the report. Fixed with a separate "offline rules" reason.

## After the first review: a quote check for every provider
I asked the AI to move "the quote check that catches swapped answers" from the Ollama path into the
shared validation. It answered that no such check existed. The fix for mix-up 4 was one comment per
local request plus the ID check, so a model that kept both IDs valid but swapped the two answers would
pass, and Gemini's 80-comment batches had no protection at all ([docs/llm.md](docs/llm.md) named this as
an open risk). I decided to build the check:
- every answer now carries `quote`, the first words of its comment, and the shared `_validate` checks it
  for every provider (Gemini, Ollama, Claude, offline);
- a mismatch discards the whole batch. Gemini is never asked again for it (that would cost quota): in the
  chain the local model takes the texts one by one, and with Gemini alone they are flagged and retried
  next run. A provider without a quota re-sends the texts one by one;
- the run output counts mismatches per provider.

**How I checked it:** a fake Gemini that swaps two answers ([tests/test_quote_check.py](tests/test_quote_check.py)).
With the check switched off, 7 of its 11 tests fail. **Limit:** two comments that start with the same
words can still swap unnoticed. Labels already stored were not re-sent: the check applies to new
answers.
