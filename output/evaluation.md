# Evaluation against the labelled sample

The sample (`data/labelled_sample.csv`) is a hand-checked sample produced by our data generator, not labels from the client's team, so this is a sanity check rather than an independent benchmark.

Generated 2026-12-02 22:05 UTC by `scripts/evaluate.py` from the pipeline database. 20 of 20 sample comments classified; labels from: gemini / gemini-3.5-flash (14), ollama / ollama/qwen2.5:7b (6); prompt 2ec594db6f1e.

## Agreement

| | agreement |
|---|---:|
| topic | 20/20 (100.0%) |
| sentiment | 16/20 (80.0%) |
| side_effect_flag | 20/20 (100.0%) |

Per labelling model (texts each model classified):

| model | topic | sentiment | side_effect_flag |
|---|---:|---:|---:|
| gemini-3.5-flash | 14/14 (100.0%) | 12/14 (85.7%) | 14/14 (100.0%) |
| ollama/qwen2.5:7b | 6/6 (100.0%) | 4/6 (66.7%) | 6/6 (100.0%) |

## Side effects

The sample marks 9 comments as side effects. The rule is: never miss one; a false alarm is acceptable. So recall matters most, precision second.

| | recall | precision | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|
| model alone (without the safety net) | 9/9 (100.0%) | 9/9 (100.0%) | 9 | 0 | 0 | 11 |
| final (with the safety net) | 9/9 (100.0%) | 9/9 (100.0%) | 9 | 0 | 0 | 11 |

The safety net added no side effect the model had missed in this sample.

### Topic

Rows: sample label. Columns: our label. Diagonal = agreement.

| sample \ ours | side_effect | spam | effect | price_availability | usage_question | other |
|---|---:|---:|---:|---:|---:|---:|
| side_effect | **9** | · | · | · | · | · |
| spam | · | **2** | · | · | · | · |
| effect | · | · | **3** | · | · | · |
| price_availability | · | · | · | **2** | · | · |
| usage_question | · | · | · | · | **2** | · |
| other | · | · | · | · | · | **2** |

### Sentiment

Rows: sample label. Columns: our label. Diagonal = agreement.

| sample \ ours | positive | neutral | negative |
|---|---:|---:|---:|
| positive | **5** | · | · |
| neutral | · | **5** | 1 |
| negative | · | 3 | **6** |

## Disagreements

4 of 20 comments differ in at least one field.

| comment | text | differs | sample | ours | flagged by | our reason |
|---|---|---|---|---|---|---|
| CMT-000087 | Keine Nebenwirkungen, außer dass ich morgens total müde bin | sentiment | side_effect / neutral / true | side_effect / negative / true | model | Reports morning tiredness as an exception to having no side effects. |
| CMT-002434 | Kribbeln in den Händen, kann das von gastrelle kommen? xD | sentiment | side_effect / negative / true | side_effect / neutral / true | model | Mild tingling sensation in hands is an uncertain link to the product and could be a side effect. |
| CMT-002424 | Ok so Meine Oma hat davon Herzrasen bekommen, sie nimmt es nicht mehr 🙏 | sentiment | side_effect / negative / true | side_effect / neutral / true | model | Reports a side effect (palpitations) in someone else (grandmother). |
| CMT-000302 | Seit Wochen überall ausverkauft, was ist los? 🙂 | sentiment | price_availability / negative / false | price_availability / neutral / false | not flagged | Inquires about product availability and stock shortages. |

Labels are shown as topic / sentiment / side_effect_flag.
