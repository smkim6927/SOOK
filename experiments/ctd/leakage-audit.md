# Leakage audit of the CTD featurisation on SOOK-JTD v2 (all 5,700 cases of the 9 splits; ctd-features-v2, commit 933f5a4)

`python -m sook.ctd.audit --data data/processed/jtd-v2`. "changed" counts cases where an edit of a hidden or gold-only record changed what the model reads, its logits or its predictions; it must be 0. v2 has no late event that an asked rule reads and no hidden exemption clause, so the `event` edits are invisible even with every record readable and the `reference` edit never applies there; tests/test_ctd_leakage.py builds cases that have both.

## train (2400 cases)

| edit | cases | changed | edit visible in "all" (gold: targets changed) | first changed cases |
|---|---|---|---|---|
| event | 232 | 0 | 0 | - |
| version | 400 | 0 | 400 | - |
| exemption | 400 | 0 | 400 | - |
| reference | 0 | 0 | 0 | - |
| correction | 400 | 0 | 400 | - |
| gold | 2400 | 0 | 2400 | - |

## dev (600 cases)

| edit | cases | changed | edit visible in "all" (gold: targets changed) | first changed cases |
|---|---|---|---|---|
| event | 64 | 0 | 0 | - |
| version | 100 | 0 | 100 | - |
| exemption | 100 | 0 | 100 | - |
| reference | 0 | 0 | 0 | - |
| correction | 100 | 0 | 100 | - |
| gold | 600 | 0 | 600 | - |

## calibration (600 cases)

| edit | cases | changed | edit visible in "all" (gold: targets changed) | first changed cases |
|---|---|---|---|---|
| event | 68 | 0 | 0 | - |
| version | 100 | 0 | 100 | - |
| exemption | 100 | 0 | 100 | - |
| reference | 0 | 0 | 0 | - |
| correction | 100 | 0 | 100 | - |
| gold | 600 | 0 | 600 | - |

## test_iid (600 cases)

| edit | cases | changed | edit visible in "all" (gold: targets changed) | first changed cases |
|---|---|---|---|---|
| event | 50 | 0 | 0 | - |
| version | 100 | 0 | 100 | - |
| exemption | 100 | 0 | 100 | - |
| reference | 0 | 0 | 0 | - |
| correction | 100 | 0 | 100 | - |
| gold | 600 | 0 | 600 | - |

## test_ood_ops (300 cases)

| edit | cases | changed | edit visible in "all" (gold: targets changed) | first changed cases |
|---|---|---|---|---|
| event | 0 | 0 | 0 | - |
| version | 0 | 0 | 0 | - |
| exemption | 0 | 0 | 0 | - |
| reference | 0 | 0 | 0 | - |
| correction | 0 | 0 | 0 | - |
| gold | 300 | 0 | 300 | - |

## test_ood_depth (300 cases)

| edit | cases | changed | edit visible in "all" (gold: targets changed) | first changed cases |
|---|---|---|---|---|
| event | 0 | 0 | 0 | - |
| version | 0 | 0 | 0 | - |
| exemption | 0 | 0 | 0 | - |
| reference | 0 | 0 | 0 | - |
| correction | 0 | 0 | 0 | - |
| gold | 300 | 0 | 300 | - |

## test_ood_roles (300 cases)

| edit | cases | changed | edit visible in "all" (gold: targets changed) | first changed cases |
|---|---|---|---|---|
| event | 28 | 0 | 0 | - |
| version | 50 | 0 | 50 | - |
| exemption | 50 | 0 | 50 | - |
| reference | 0 | 0 | 0 | - |
| correction | 50 | 0 | 50 | - |
| gold | 300 | 0 | 300 | - |

## test_ood_time (300 cases)

| edit | cases | changed | edit visible in "all" (gold: targets changed) | first changed cases |
|---|---|---|---|---|
| event | 30 | 0 | 0 | - |
| version | 50 | 0 | 50 | - |
| exemption | 50 | 0 | 50 | - |
| reference | 0 | 0 | 0 | - |
| correction | 50 | 0 | 50 | - |
| gold | 300 | 0 | 300 | - |

## test_ood_arity (300 cases)

| edit | cases | changed | edit visible in "all" (gold: targets changed) | first changed cases |
|---|---|---|---|---|
| event | 0 | 0 | 0 | - |
| version | 0 | 0 | 0 | - |
| exemption | 0 | 0 | 0 | - |
| reference | 0 | 0 | 0 | - |
| correction | 0 | 0 | 0 | - |
| gold | 300 | 0 | 300 | - |

## all splits

| edit | cases | changed | edit visible in "all" (gold: targets changed) | first changed cases |
|---|---|---|---|---|
| event | 472 | 0 | 0 | - |
| version | 800 | 0 | 800 | - |
| exemption | 800 | 0 | 800 | - |
| reference | 0 | 0 | 0 | - |
| correction | 800 | 0 | 800 | - |
| gold | 5700 | 0 | 5700 | - |
