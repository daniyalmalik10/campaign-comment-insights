# The side-effect rule

Part of the [README](../README.md).

## The side-effect rule: how it is enforced

*Never miss a possible side effect; a false alarm is fine.* Every layer may only **add** a flag, never
remove one:

1. **The prompt** ([prompts/classify_comments.md](../prompts/classify_comments.md)) says "when unsure, flag it".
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
3. **A keyword safety net** ([insights/safety.py](../insights/safety.py)) runs after the LLM. About 40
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
8. **Older labels get today's safety net.** Every classifying run re-checks the stored labels that are not
   flagged with the current lexicon (`classify.rescan`, no model call). When the lexicon learns a new
   word, comments labelled before are flagged too. It only adds flags.

**How well this works:**
- **The hand-checked sample produced by our data generator**
  ([output/evaluation.md](../output/evaluation.md), bonus A): all 9 side effects found, and no false
  alarms among the other 11. The models alone already found all 9 here, so the sample does not show the
  safety net at work.
- **Model against model** ([output/model_comparison.md](../output/model_comparison.md)): the local model
  missed 4 of Gemini's 30 flags, and the safety net caught all 4.
- **Hard cases** ([tests/data/safety_hard_cases.csv](../tests/data/safety_hard_cases.csv)): 27 realistic
  ways of describing a side effect, among them negation with an exception, hearsay, slang, typos and the
  intended effect at the wrong time, plus 7 clear non-cases. Each must be flagged by the safety net
  **alone**, with the model answering "no side effect". The first run found 5 gaps ("schwindlig" without
  an e, "Dünnpfiff", "wie erschlagen", "blotchy", "feeling a bit sick"). I closed them, and none of the
  7 non-cases is flagged.

---

## What this means for a real pharma client

The "needs human review" list is not a nice-to-have. As I read the EU's guideline on good
pharmacovigilance practices ([GVP Module VI](https://www.ema.europa.eu/en/documents/regulatory-procedural-guideline/guideline-good-pharmacovigilance-practices-gvp-module-vi-collection-management-submission-reports_en.pdf)),
a marketing authorisation holder should regularly screen the digital media it owns or controls (its
own social media pages included) for possible reports of suspected adverse reactions. It should screen
often enough that valid reports reach the authorities within the regulatory deadlines. Such reports are
handled like spontaneous reports. I am not a pharmacovigilance expert, and the current text and its
deadlines should be checked with the client's safety team, but it shapes what a real rollout needs:
- **A named reviewer and a deadline.** Every flagged comment is seen by the safety team within an agreed
  time, measured from when it was posted, not from when the export arrived. That argues for running the
  watcher on a schedule, not on demand.
- **A decision per comment:** a possible case that meets the minimum criteria for a report, or not
  relevant, stored with who decided and when.
- **An audit trail.** The database already keeps every text version, the model's raw answer, what the
  safety net added and every run. A real system would add the reviewer's decisions and never delete
  anything.
- **No free tier and a data processing agreement** for any cloud model that sees health-related comments.
