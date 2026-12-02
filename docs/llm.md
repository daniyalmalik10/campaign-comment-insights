# Which model labels a comment, and how few calls it needs

Part of the [README](../README.md).

## Free to run end to end

### The problem
Gemini's free tier was the first choice: no payment, and a strong model. On its own it could not finish
a run:
- it allows about **20 requests per day**;
- it often answers **"503: model overloaded"**, because free-tier traffic has the lowest priority;
- **every failed try counts against the 20.**

The first retry logic tried each batch up to 5 times, and one run used up the day's quota without
classifying a single comment. Stopping after 3 tries saved the quota but still finished nothing: on
2 December four runs (12:16, 13:17, 14:18 and 15:19 UTC) each ended with `ok: 0`, while 1,503 texts
waited. Those texts were flagged for review the whole time, so nothing was hidden, but nothing got
labelled either.

### The fix
- **A chain of providers** (`--llm auto`, the default; `ChainProvider` in
  [insights/classify.py](../insights/classify.py)): Gemini first, a local model through
  [Ollama](https://ollama.com) for whatever Gemini cannot do.
- **Pause instead of retry.** Gemini retries at most twice (Google's `retryDelay` is honoured), then
  pauses for 5 minutes. Batches during the pause go to the local model **without a Gemini request**. A
  used-up daily quota switches Gemini off for the rest of the run.
- **Larger Gemini batches.** The free tier caps requests, not texts, so a request carries 80 texts. With
  that, Gemini labelled 480 texts within five minutes once the overload eased, 1,030 texts in all.
- **One text per local request.** In batches of 10, qwen2.5:7b sometimes put an answer under a
  neighbour's comment id. Now it gets one text per request, and any answer with an id that is not in the
  batch, or an id twice, fails the whole batch (see [the trade-off](#the-trade-off)).
- **A quote check for every provider.** Each answer also carries `quote`, the first words of its comment
  copied from the input. The shared validation (`_validate`) checks the quote against that comment's text,
  ignoring case, punctuation, emoji and spacing. The quote must appear in the text and be at least
  10 characters long (or the whole text). One wrong or missing quote discards the whole batch, because
  the model lost track of which answer goes with which comment:
  - **Gemini:** the batch is not sent to Gemini again, which would cost quota. In the chain, Ollama takes
    the texts one per request. With Gemini alone they are flagged for review and retried next run.
  - **Providers without a daily quota** (Ollama with a bigger `OLLAMA_BATCH_SIZE`, Claude): they re-send
    the texts one at a time.
  - **The run output** counts mismatches per provider (`quote check: gemini put 2 answers under the wrong
    comment in 1 batch`), or says every answer matched.
  - **The limit:** a swap between two comments that start with the same words cannot be seen.
- **Resumable runs.** Each batch is committed as soon as it is labelled. On Ctrl+C no new request starts,
  the batches in flight are awaited and saved, and the run exits with code 130. A crash or a quota stop
  keeps everything done so far. `python main.py --classify-only` then sends only what is still pending.
- **The model is recorded per label** (`classifications.provider` / `model`): `gemini-3.5-flash` or
  `ollama/qwen2.5:7b`. The report header says which model labelled how many comments, each review item shows
  its model, and `scripts/evaluate.py` reports agreement per model.
- **Relabel later.** `python main.py --classify-only --relabel-model ollama` re-sends the local model's
  texts **to the other models only** (here: Gemini), for example once the quota is back. `--redo-model`
  does the same but lets every model take them, the same one too; I used
  `--llm ollama --redo-model ollama` to label the local model's texts again after the one-text fix. In
  both cases a label is only replaced by a new successful one, and the prefix is matched literally.
- **Nothing is lost if both models fail.** The texts are stored as failed, flagged for review, and retried
  on the next run.

```mermaid
flowchart LR
    B[batch of 80 texts] --> Q{Gemini available?<br/>not paused, quota left}
    Q -- yes --> G[Gemini<br/>1 request for 80 texts]
    Q -- no --> O[Ollama qwen2.5:7b<br/>local, one text per request]
    G -- ok --> V[validate + safety net]
    G -- "503 / 429 / bad answer<br/>after 2 retries: pause 5 min" --> O
    G -- "text missing, invalid<br/>or ids mixed up" --> O
    G -- "daily quota used up:<br/>off for this run" --> O
    O -- ok --> V
    O -- fails too --> F[stored failed + flagged,<br/>retried next run]
    V --> DB[(classifications:<br/>provider + model per text)]
```

### Why qwen2.5:7b
- **It runs on a laptop.** A 4.7 GB download that runs on a 16 GB laptop.
  Measured here: 984 texts in 2,871 s, one text per request, so 2.9 s per text.
- **It reads German.** Most comments are German, often colloquial, with English mixed in. Qwen 2.5 is
  trained to be multilingual, and German is one of its languages.
- **It follows a JSON schema.** Ollama's `format` takes the same schema Gemini gets, so the answer is
  always valid JSON, and it passes the same validation and the same safety net.
- **Open licence (Apache 2.0)** and no account: anyone can run the pipeline end to end for free.
- **The comments stay on the machine.** Health-related comments classified locally never reach a
  third party.

### The trade-off
**The local model is weaker.** [scripts/compare_models.py](../scripts/compare_models.py) sent 60 texts
Gemini had already labelled (30 it flagged, 30 it did not) to the local model again
([output/model_comparison.md](../output/model_comparison.md)):

| | Agreement with Gemini |
|---|---:|
| Topic | 56/60 (93%) |
| Sentiment | 40/60 (67%) |
| Side-effect flag, model alone | 56/60 (93%) |
| Side-effect flag after the safety net | **60/60 (100%)** |

The local model missed 4 of Gemini's 30 flags: three "die Stelle ist jetzt heller als die restliche
Haut" (skin lightening from a steroid cream) and "keine Nebenwirkungen, außer dass ich morgens total müde
bin". The safety net caught all 4. It flagged nothing Gemini did not, and it failed on none of the 60.
Sentiment is its weakest field. On the hand-checked sample produced by our data generator it agreed on
topic and flag for all 6 texts it labelled and on sentiment for 4 ([output/evaluation.md](../output/evaluation.md)).

**A risk the ID check alone cannot catch:** if Gemini put two answers under each other's IDs inside one
batch of 80, both IDs would still be valid. The quote check (above) catches that for every provider: the
swapped answers quote the wrong comment, and the batch goes to the local model instead. Only two
comments that start with the same words could still swap unnoticed.

**Why that is acceptable here:**
- **The side-effect rule does not depend on the model.** The keyword safety net runs on every label, and
  it only adds flags. A weaker model means more review work, never a hidden side effect.
- **Every failure is flagged.** A missing, invalid or mixed-up answer fails the text, and a failed text is
  exported as `side_effect, true` and listed for review.
- **The weaker labels are visible.** Every label carries its model, so a reviewer can see what the local
  model labelled. `--relabel-model ollama` upgrades those labels to Gemini once its quota is back.

**For a real client I would use a paid tier.** Free tiers have no service level, and Google may use
free-tier prompts to improve its products. That is not acceptable for health data. A paid Gemini (or
Claude: `LLM_PROVIDER=anthropic`) gives a stronger model on every comment, and the chain keeps the local
model as the fallback for outages.

---

## Fewer model calls

Every text sent costs Gemini quota or local compute time. Four steps keep texts away from the model;
[insights/prefilter.py](../insights/prefilter.py) holds steps 3 and 4.

1. **Each distinct text is labelled once.** Labels are stored per text hash, not per comment, so
   identical texts ("👍", "Danke!") are sent once and a re-run sends nothing that is already labelled.
2. **Empty or deleted** comments get a fixed label (`other`, neutral, not flagged) without a call.
3. **Rules** label comments that carry no content a model could judge:
   - **emoji only**, and only if every emoji is on a short list with a clear, non-medical meaning
     (😍 👍 ❤️ … positive, 👎 😡 💔 … negative). 🤢, 😷, 😴 or any unknown emoji go to the model;
   - **only @-mentions**;
   - **a short list of pleasantries**: "Danke für die Tipps!", "Erster!", "Schöne Bilder 😍",
     "Thanks". Harmless fillers ("Update:", "Also", "lg", "xD") and listed emoji may surround them.

   **A rule never fires** on a text with a `?`, a digit, or anything the side-effect lexicon finds. Rules
   never set the side-effect flag, and the safety net still runs on the text.
4. **Near-duplicates are labelled once.** Texts count as near-duplicates when only case, punctuation and
   spacing differ (`label_key`: NFKC, casefold, no punctuation, single spaces); every word, digit and
   emoji is kept. They must also be about **the same product**: "macht müde" is the intended effect of
   a sleep aid but a side effect of a heartburn drug.
   - If a model already labelled such a text in an earlier run, its answer is copied: **no call at all**.
   - Otherwise one text per group is sent and its answer copied to the others.
   - **The safety net runs on every copy's own text.** If the batch fails, **every member of the group
     is flagged** and retried next run.
   - `--relabel-model` and `--redo-model` texts skip steps 3 and 4 and never copy the label they are
     meant to replace.

**The savings in this data** (from the database before the one-text re-label, which re-sent the local
model's rule and near-duplicate labels too):

| Step | Comments | Distinct texts not sent |
|---|---:|---:|
| 2. empty or deleted | 14 | 3 |
| 3. rules | 9 | 8 |
| 4. near-duplicates | 58 | 57 |

Steps 2 to 4 kept 68 texts away from the model: at one text per local request that is 68 Ollama requests,
or about one Gemini request of 80. Step 1 saves much more: 3,610 comments have only 2,026 distinct texts,
so 1,584 comments needed no call of their own.

`classifications.label_source` records how each label was made: `llm`, `dedup`, `rule` or `empty`.
Older databases get the column automatically. The run summary prints the texts handled by rules and as
near-duplicates, the texts sent and the requests saved. The report shows "comments labelled without a
model call" as a headline, and its delivery table shows per delivery how many texts went to a model.

**What I deliberately did not do:**
- **No aggressive merging.** Fuzzy or semantic matching (edit distance, embeddings) would save more calls,
  but it would merge "Kein Schwindel mehr" with "Schwindel mehr", or "macht müde" on the sleep aid with
  "macht müde" on the heartburn drug. One copied label can then hide a side effect. Only case,
  punctuation and spacing may differ.
- **No keyword rules for spam.** A few words ("Link in Bio", "DM me", a URL) would catch most spam, but
  real people use them too: "DM me, I got the same rash after a week". The other rules only fire on
  texts with almost no words, so there is little a model could miss. A spam rule would fire on long free
  text, where a symptom the safety net's lexicon does not know can easily hide, and that comment would
  then be labelled `spam` without the model ever reading it. Spam stays the model's call.
