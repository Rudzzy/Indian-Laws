# Error analysis: final config C2 on dev (T16)

Config: `configs/final.json` (section / hybrid RRF / bge-reranker-base, 30 candidates / k=5 / answer_v2). Result file: `results/20261207T154816Z_54000f4e.json`. Dev only; test untouched.

Only **5 of 51** answerable dev questions are not fully correct under C2 (the spec asked for 10 worst; there are not 10 failures). For comparison C1 (dense, no rerank) has 12. Judge labels are the automated judge's (kappa 0.66 vs human on a 25-row sample, see `docs/judge_validation.md`); these 5 were not in the human-graded sample, so the failure categories below are my reading, not human-verified.

| id | type | judged | gold section(s) | gold retrieved in top 5? | category | what happened |
|---|---|---:|---|---|---|---|
| dev_008 | definition | 0.0 | BNS 2 | no | retrieval miss (tiny clause inside a very large definitions section; vocabulary) | "dishonestly" is defined inside BNS §2; offence sections that use the word outranked it. Model correctly refused given the excerpts. |
| dev_011 | procedural | 0.0 | Consumer 61 | no | retrieval miss (adjacent section) | Retrieved §60 (review for error on record) instead of §61 (set aside ex parte order); answer addressed the wrong remedy and flagged the rest as not covered. |
| dev_013 | procedural | 0.0 | DPDP 13 | no | retrieval miss (vocabulary mismatch) | Question says "go straight to the Board"; the gold section talks about grievance redressal first. Retrieved §5/6/2/27. |
| dev_041 | multi_section | 0.5 | BNS 229, 230 | partly (230 only) | retrieval miss on one of two sections | Answer covers the capital-offence case (§230) but not the general punishment (§229). recall@5 all = 0.5. |
| dev_059 | paraphrased | 0.0 | RERA 13 | no | retrieval miss (vocabulary) | "book a flat ... most the developer can ask up front" vs "advance / application fee". Model refused (appropriately for the excerpts). |

## Reading
- **All 5 are retrieval misses; none is a generation error.** When the gold section is retrieved, C2's answers were judged correct. When it is not, the model refuses or answers partially, which is the intended behaviour.
- **False refusals** (2 of 51: dev_008, dev_059) come from the same misses; the refusal rule is not the cause.
- Cross-act questions improved from 1/5 fully correct on the old baseline to all judged correct on C2, but note dev_044 is judged correct with **recall 0** (none of its three gold sections retrieved). The judge may be too lenient on cross-act multi-part gold answers; this is unverified because no cross-act item was in the human sample.
- Weak spots: definitions buried in large sections, and questions phrased in lay vocabulary that differs from statutory wording.

## Not done (optional per plan)
No improvement cycle was run (neighbor-section expansion, query rewriting, per-Act decomposition). With 5 failures on 51 questions any gain would be within noise, and any change would need a new pre-registration before the test run. Listed as future work.
