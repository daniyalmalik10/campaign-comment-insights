# Tests

Part of the [README](../README.md).

```bash
pip install -r requirements-dev.txt
python -m pytest            # 461 tests, about 5 s, no network, no Ollama needed
ruff check .
TEST_DATABASE_URL=postgresql+psycopg://user@host/db pytest   # the same suite on PostgreSQL
```

[.github/workflows/tests.yml](../.github/workflows/tests.yml) runs ruff and the suite on every push: once
on SQLite with Python 3.11 (the oldest version this README promises) and once against a PostgreSQL 16
service with Python 3.12 (the Docker image's version).

The tests need no network, and never read the developer's `.env`. openFDA is switched off with
`OPENFDA_OFFLINE`, and fake providers stand in for the LLM.
[tests/test_pipeline.py](../tests/test_pipeline.py) runs whole deliveries end to end:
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

[tests/test_ollama.py](../tests/test_ollama.py) and [tests/test_chain.py](../tests/test_chain.py) fake both HTTP
APIs and cover:
- the Ollama request shape (same schema, prompt and user message as Gemini);
- the "run `ollama pull qwen2.5:7b`" message;
- one text per Ollama request by default;
- an answer under a wrong or repeated comment id failing the whole batch (Gemini's goes to Ollama,
  Ollama's is flagged);
- the quote check ([tests/test_quote_check.py](../tests/test_quote_check.py)): a fake Gemini swaps two
  answers, and the batch goes to Ollama one text at a time without a second Gemini request (with
  Gemini alone, both texts are flagged). Ollama re-sends a swapped batch one by one, and mismatches are
  counted per provider;
- the fallback on a 503, with no request at all to a paused Gemini;
- the daily quota switching Gemini off without stopping the run;
- a text missing from Gemini's answer going to Ollama;
- both providers failing;
- the model tag in the report, and per row: Gemini for the first batch, Ollama for the rest.

[tests/test_relabel.py](../tests/test_relabel.py) covers `--relabel-model ollama` and `--redo-model`:
- only the texts the local model labelled are re-sent, and only to Gemini;
- a failing or out-of-quota Gemini leaves those labels untouched;
- the prefix is matched literally (`%` and `_` are not wildcards);
- `--redo-model ollama` sends them back to Ollama itself, and a failed redo keeps the earlier labels.

[tests/test_safety_hard_cases.py](../tests/test_safety_hard_cases.py) runs the 34 hard cases in
[tests/data/safety_hard_cases.csv](../tests/data/safety_hard_cases.csv) (see
[the side-effect rule](side-effects.md#the-side-effect-rule-how-it-is-enforced)) and checks that `rescan` flags labels
made before a lexicon change, only adds flags, and never touches failed ones.

[tests/test_runs.py](../tests/test_runs.py) checks that every run is recorded, including a failed load,
no LLM (exit 2), Ctrl+C during the load or the classification (exit 130), and that a broken run history
never hides the run's own result.

[tests/test_prefilter.py](../tests/test_prefilter.py) covers the prefilter:
- `label_key` merges only case, punctuation and spacing differences;
- the rules never fire on "Danke, aber mir ist übel", "Danke?", "Super", digits, 🤢, or a handle such
  as `@schwindelig_anna`;
- a near-duplicate from an earlier delivery causes no call and is still flagged by the safety net;
- texts for different products are never merged;
- a failed batch flags every near-duplicate.
