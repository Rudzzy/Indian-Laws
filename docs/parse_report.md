# Parse Report

| doc_id | expected | found | diff | >20k | <30 (non-rep) | status | gaps |
|---|---:|---:|---:|---:|---:|---|---|
| `rti_2005` | 31 | 31 | +0 (0.0%) | 0 | 0 | OK | none |
| `consumer_2019` | 107 | 107 | +0 (0.0%) | 1 | 0 | FLAG | none |
| `it_2000` | 125 | 123 | -2 (1.6%) | 0 | 0 | OK | none |
| `dpdp_2023` | 44 | 44 | +0 (0.0%) | 0 | 0 | OK | none |
| `pwdva_2005` | 37 | 37 | +0 (0.0%) | 0 | 0 | OK | none |
| `bns_2023` | 358 | 358 | +0 (0.0%) | 0 | 0 | OK | none |
| `bnss_2023` | 531 | 531 | +0 (0.0%) | 0 | 0 | OK | none |
| `bsa_2023` | 170 | 170 | +0 (0.0%) | 0 | 0 | OK | none |
| `mv_1988` | 257 | 255 | -2 (0.8%) | 0 | 0 | OK | none |
| `ni_1881` | 155 | 154 | -1 (0.6%) | 0 | 0 | OK | none |
| `contract_1872` | 268 | 266 | -2 (0.7%) | 0 | 0 | OK | 151, 161 |
| `rte_2009` | 39 | 38 | -1 (2.6%) | 0 | 0 | OK | 3 |
| `pocso_2012` | 47 | 47 | +0 (0.0%) | 0 | 0 | OK | none |
| `rera_2016` | 92 | 92 | +0 (0.0%) | 0 | 0 | OK | none |

## Per-Act Details

### `rti_2005` — The Right to Information Act
- Expected: 31, Found: 31, Empty: 0, Duplicates: 0, >20k: 0, <30 total: 0 (non-repealed: 0)
- Shortest 5: §31 (79c), §3 (110c), §21 (225c), §23 (238c), §22 (304c)
- Longest 5: §2 (4305c), §4 (4158c), §7 (4005c), §19 (4001c), §16 (3139c)

### `consumer_2019` — The Consumer Protection Act
- Expected: 107, Found: 107, Empty: 0, Duplicates: 0, >20k: 1, <30 total: 0 (non-repealed: 0)
- Shortest 5: §5 (157c), §97 (162c), §7 (166c), §100 (176c), §54 (187c)
- Longest 5: §2 (25323c), §38 (8102c), §101 (5635c), §39 (3197c), §102 (3049c)
- Flagged >20k: §2 (25323c)

### `it_2000` — The Information Technology Act
- Expected: 125, Found: 123, Empty: 0, Duplicates: 0, >20k: 0, <30 total: 0 (non-repealed: 0)
- Shortest 5: §3 (49c), §4 (57c), §54 (71c), §92 (74c), §93 (75c)
- Longest 5: §5 (9893c), §87 (5913c), §2 (3887c), §43 (3773c), §46 (3006c)

### `dpdp_2023` — The Digital Personal Data Protection Act
- Expected: 44, Found: 44, Empty: 0, Duplicates: 0, >20k: 0, <30 total: 0 (non-repealed: 0)
- Shortest 5: §36 (193c), §34 (216c), §25 (289c), §24 (318c), §35 (329c)
- Longest 5: §2 (5197c), §6 (4726c), §17 (4323c), §7 (4092c), §8 (3824c)

### `pwdva_2005` — The Protection of Women from Domestic Violence Act
- Expected: 37, Found: 37, Empty: 0, Duplicates: 0, >20k: 0, <30 total: 0 (non-repealed: 0)
- Shortest 5: §36 (178c), §16 (216c), §29 (239c), §34 (262c), §1 (289c)
- Longest 5: §2 (4028c), §3 (3079c), §19 (2658c), §37 (2596c), §9 (2126c)

### `bns_2023` — Bharatiya Nyaya Sanhita
- Expected: 358, Found: 358, Empty: 0, Duplicates: 0, >20k: 0, <30 total: 0 (non-repealed: 0)
- Shortest 5: §114 (91c), §20 (113c), §34 (116c), §138 (135c), §6 (196c)
- Longest 5: §2 (12915c), §356 (8719c), §335 (7271c), §101 (6429c), §303 (5916c)

### `bnss_2023` — Bharatiya Nagarik Suraksha Sanhita
- Expected: 531, Found: 531, Empty: 0, Duplicates: 0, >20k: 0, <30 total: 0 (non-repealed: 0)
- Shortest 5: §79 (89c), §46 (127c), §460 (140c), §252 (143c), §109 (144c)
- Longest 5: §359 (8199c), §187 (6742c), §2 (5996c), §243 (5377c), §35 (5113c)

### `bsa_2023` — Bharatiya Sakshya Adhiniyam
- Expected: 170, Found: 170, Empty: 0, Duplicates: 0, >20k: 0, <30 total: 0 (non-repealed: 0)
- Shortest 5: §145 (85c), §54 (108c), §51 (115c), §56 (115c), §59 (129c)
- Longest 5: §26 (6192c), §12 (5799c), §2 (4793c), §63 (4692c), §95 (4488c)

### `mv_1988` — Motor Vehicles Act
- Expected: 257, Found: 255, Empty: 0, Duplicates: 0, >20k: 0, <30 total: 0 (non-repealed: 0)
- Shortest 5: §142 (67c), §143 (108c), §144 (117c), §140 (124c), §141 (131c)
- Longest 5: §88 (9611c), §51 (7827c), §3 (6799c), §150 (6146c), §96 (6051c)

### `ni_1881` — Negotiable Instruments Act
- Expected: 155, Found: 154, Empty: 0, Duplicates: 0, >20k: 0, <30 total: 0 (non-repealed: 0)
- Shortest 5: §5 (71c), §2 (106c), §12 (119c), §65 (137c), §19 (149c)
- Longest 5: §6 (2937c), §141 (2150c), §142A (2036c), §117 (1978c), §143A (1766c)

### `contract_1872` — Indian Contract Act
- Expected: 268, Found: 266, Empty: 0, Duplicates: 0, >20k: 0, <30 total: 0 (non-repealed: 0)
- Shortest 5: §95 (35c), §77 (36c), §78 (40c), §76 (41c), §104 (44c)
- Longest 5: §73 (9761c), §23 (3597c), §74 (3355c), §28 (3341c), §4 (3124c)

### `rte_2009` — Right of Children to Free and Compulsory Education Act
- Expected: 39, Found: 38, Empty: 0, Duplicates: 0, >20k: 0, <30 total: 0 (non-repealed: 0)
- Shortest 5: §4 (47c), §20 (150c), §28 (184c), §10 (212c), §17 (291c)
- Longest 5: §5 (6289c), §38 (3570c), §8 (2254c), §12 (2107c), §2 (1901c)

### `pocso_2012` — Protection of Children from Sexual Offences Act
- Expected: 47, Found: 47, Empty: 0, Duplicates: 0, >20k: 0, <30 total: 0 (non-repealed: 0)
- Shortest 5: §12 (278c), §1 (291c), §8 (297c), §41 (302c), §10 (309c)
- Longest 5: §5 (5029c), §9 (4831c), §2 (2410c), §33 (2338c), §45 (2192c)

### `rera_2016` — Real Estate (Regulation and Development) Act
- Expected: 92, Found: 92, Empty: 0, Duplicates: 0, >20k: 0, <30 total: 0 (non-repealed: 0)
- Shortest 5: §92 (126c), §21 (158c), §88 (176c), §89 (180c), §73 (230c)
- Longest 5: §2 (16158c), §11 (6182c), §4 (5280c), §84 (4518c), §19 (3288c)
