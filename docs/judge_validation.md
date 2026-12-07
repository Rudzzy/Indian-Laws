# Judge validation (T14 part 2)

Judge: `gemini-2.5-flash` (same model as generator; self-preference risk). Sample: 25 human-graded dev answers (`data/eval/judge_checks.csv`, never edited). Baseline run: `results/20261206T220151Z_4b33ad7a.json`.

## Correctness agreement (two labelled versions)
| Version | n | agreement | kappa (3-class) | kappa (correct vs not) | source file |
|---|---:|---:|---:|---:|---|
| (a) human grades as saved | 25 | 0.800 | 0.661 | 0.606 | `results/judge_agreement_as_saved.txt` |
| (b) with second-reading overrides | 25 | 1.000 | 1.000 | 1.000 | `results/judge_agreement_with_overrides.txt` |

- All 5 disagreements in (a) are the same kind: human = partial, judge = correct (dev_015, 016, 036, 040, 043); the human penalised omitted, unrequested detail. The overrides (`data/eval/judge_overrides.json`) relabel exactly these five.
- **Caveat:** the overrides were written after the disagreements were seen, so (b) is not independent evidence. Version (a) is the honest headline: kappa 0.66, and the judge errs lenient, never strict.
- Rule check: (b) kappa >= 0.6, so the v2 rubric iteration was **not** triggered; `judge_correctness_v1` stays.
- Faithfulness: 20 graded, all human = supported, all judge = supported; zero variance, so kappa is uninformative.

## Faithfulness canary (`eval/canary.py`, `results/canary_faithfulness.json`)
8 answers (seed 0) from human-verified correct+supported rows, each with one hand-written fabricated sentence appended; 8 unmodified controls. Excerpts = cited sections from the CSV.
- Detected **7/8**; control false flags **0/8**; judge errors 0.
- Miss: dev_037 - the judge's claim list omitted the fabricated sentence entirely (not labelled supported, just not extracted).
- Small sample (n=8); the judge is not blind to unsupported claims but can silently skip one.
