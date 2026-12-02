# Model comparison

Generated 2026-12-02 18:47 UTC by `python scripts/compare_models.py --a gemini --n 60 --seed 7`.

- **Model A:** gemini-3.5-flash (labels already in the database, no new request)
- **Model B:** ollama/qwen2.5:7b (3.1 s per text)
- **Sample:** 60 texts: 30 flagged by A's model, 30 not flagged. B answered 60, failed on 0.

> The sample is stratified: half of it are texts A flagged, because a missed side effect is what matters. The rates describe this sample, not the whole data set.

## Agreement

| | All | Texts A flagged | Texts A did not flag |
|---|---|---|---|
| Topic | 56/60 (93%) | 26/30 (87%) | 30/30 (100%) |
| Sentiment | 40/60 (67%) | 15/30 (50%) | 25/30 (83%) |
| Side-effect flag, models alone | 56/60 (93%) | 26/30 (87%) | 30/30 (100%) |
| Side-effect flag after the safety net | 60/60 (100%) | 30/30 (100%) | 30/30 (100%) |

## Side-effect flags

| | Both flagged | A only | B only | Neither |
|---|---|---|---|---|
| Models alone | 26 | 4 | 0 | 30 |
| After the safety net | 30 | 0 | 0 | 30 |

## Flagged by A only (4)

A's model flagged these, B's did not. "Caught by safety net": the keyword net still flags B's label, so the comment reaches human review anyway.

| Comment | Text | B topic | B reason | Caught by safety net |
|---|---|---|---|---|
| CMT-000164 | Ok so Die Stelle ist jetzt heller als die restliche Haut, ist das normal? (sorry für die Rechtschreibung) | other | Asking about a normal side effect (skin lightening) without expressing concern or symptoms. | yes |
| CMT-000607 | Ehrlich gesagt: Die Stelle ist jetzt heller als die restliche Haut, ist das normal? xD | other | The comment is about a cosmetic change and not a side effect or intended effect. | yes |
| CMT-000729 | Keine Nebenwirkungen, außer dass ich morgens total müde bin 💯 | effect | Reports the intended effect (sleep aid) and explicitly no other side effects. | yes |
| CMT-000888 | Die Stelle ist jetzt heller als die restliche Haut, ist das normal? 🙂 | other | The comment is about a cosmetic change and the writer seems to accept it as normal. | yes |

## Flagged by B only (0)

B's model flagged these, A's did not.

None.
