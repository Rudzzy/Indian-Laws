# Numbers provenance

Every number in `README.md` and where it comes from. "Dev table" rows come from `aggregate` in the named result file (`recall_at_k_any`, `mrr`, `correctness`, `faithfulness`, `false_refusal_rate`, `refusal_accuracy`, `partial_rate`; correctness/faithfulness are over answerable questions).

| README item | Source file |
|---|---|
| Baseline row (0.882, 0.728, 0.833, 1.000, 0.059, 1.000, 0.133) | `results/20261207T154907Z_9e224ca9.json` |
| C1 row (0.882, 0.744, 0.824, 1.000, 0.078, 1.000, 0.133) | `results/20261207T154751Z_ce26845e.json` |
| C2 row (0.902, 0.767, 0.912, 1.000, 0.039, 1.000, 0.083) | `results/20261207T154816Z_54000f4e.json` |
| C3 row (0.902, 0.789, 0.814, 1.000, 0.078, 1.000, 0.083) | `results/20261207T162134Z_df621887.json` |
| Latency 28.6 s / 0.07 s / 4.0 s | `results/latency_retrieval.json` (mean_ms for c2 / c1 / c3) |
| Ablation table | `results/ablations_summary.csv` (columns recall_at_5_any, mrr) |
| Judge agreement 0.80, kappa 0.66 / 0.61, 1.00 after overrides | `results/judge_agreement_as_saved.txt`, `results/judge_agreement_with_overrides.txt` |
| Canary 7/8 detected, 0/8 false flags | `results/canary_faithfulness.json` |
| 5 of 51 failures under C2; "about 4 questions" lead | `results/20261207T154816Z_54000f4e.json` per_item; difference in correctness (0.912 - 0.833) x 51 |
| 2,165 active sections, 96 repealed, 14/14 Acts | `docs/parse_report.md`, `data/processed/sections.jsonl` |
| 60 dev / 20 test, 51 / 17 answerable | `data/eval/dev.jsonl`; test counts are structural only (validator), test contents not read |
| Test table (baseline and final rows, counts, 5 baseline judge errors, 14 of 17 judged) | `results/test_run_20261208T081715Z.json` (`runs.<name>.aggregate`, per_item judge_metrics) |
| Dev final correctness 0.912, citation 0.975 / 0.824 (comparison sentences) | `results/20261207T154816Z_54000f4e.json` |
