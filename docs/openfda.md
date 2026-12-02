# openFDA: how it is used and its limits

Part of the [README](../README.md).

For each product's active ingredient, one query lets openFDA do the counting
([insights/openfda.py](../insights/openfda.py)):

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
  ([reference/openfda_snapshot.json](../reference/openfda_snapshot.json)) is loaded and marked `snapshot`.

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
