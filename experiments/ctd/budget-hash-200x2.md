# Hash encoder, latent 256 (the A100 smoke settings), 200 cases x 2 epochs = 26 steps (commit 0e9aa87)

Joint exact match (hybrid: decisions executed from the predicted versions) / joint version accuracy (neural). Values are fractions.

| run | encoder | repr. | interaction | pretrain | set pref. | budget | params (head/total) | dev | test_iid | test_ood_ops | test_ood_depth | test_ood_roles | test_ood_time | test_ood_arity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctd-structured-full-attention-s911-f5e12e044aa6 | hash | full | attention | 0 | 0.0 | 200 x 2 | 1054465/1795338 | 0.570 / 0.570 | 0.610 / 0.610 | 0.150 / 0.150 | 0.085 / 0.085 | 0.595 / 0.595 | 0.580 / 0.580 | 0.330 / 0.330 |
| ctd-structured-full-bilinear-s911-a574f01bb2ee | hash | full | bilinear | 0 | 0.0 | 200 x 2 | 16641/757514 | 0.465 / 0.465 | 0.390 / 0.390 | 0.075 / 0.075 | 0.035 / 0.035 | 0.440 / 0.440 | 0.400 / 0.400 | 0.100 / 0.100 |
| ctd-structured-full-higher_order-s911-844450d333df | hash | full | higher_order | 0 | 0.0 | 200 x 2 | 8610/749483 | 0.450 / 0.450 | 0.400 / 0.400 | 0.055 / 0.055 | 0.060 / 0.060 | 0.420 / 0.420 | 0.400 / 0.400 | 0.235 / 0.235 |
| ctd-structured-full-mlp-s911-df670cd7c6d7 | hash | full | mlp | 0 | 0.0 | 200 x 2 | 8789/749662 | 0.280 / 0.280 | 0.270 / 0.270 | 0.005 / 0.005 | 0.005 / 0.005 | 0.260 / 0.260 | 0.285 / 0.285 | 0.105 / 0.105 |
| ctd-structured-full-unary-s911-540844dbc342 | hash | full | unary | 0 | 0.0 | 200 x 2 | 257/741130 | 0.535 / 0.535 | 0.435 / 0.435 | 0.060 / 0.060 | 0.060 / 0.060 | 0.495 / 0.495 | 0.445 / 0.445 | 0.245 / 0.245 |

| run | split | ECE (temperature, 10 bins) | AURC | JVA - independent ref. | JVA - component ref. | complete evidence recall | D1 label acc. (neural) |
|---|---|---|---|---|---|---|---|
| ctd-structured-full-attention-s911-f5e12e044aa6 | test_iid | 0.104 | 0.136 | -0.007 | -0.015 | 0.590 | 0.390 |
| ctd-structured-full-attention-s911-f5e12e044aa6 | test_ood_arity | 0.120 | 0.643 | -0.015 | -0.029 | 0.210 | 0.380 |
| ctd-structured-full-bilinear-s911-a574f01bb2ee | test_iid | 0.051 | 0.322 | 0.004 | -0.001 | 0.540 | 0.390 |
| ctd-structured-full-bilinear-s911-a574f01bb2ee | test_ood_arity | 0.104 | 0.840 | -0.024 | -0.015 | 0.045 | 0.380 |
| ctd-structured-full-higher_order-s911-844450d333df | test_iid | 0.089 | 0.313 | 0.018 | 0.015 | 0.565 | 0.390 |
| ctd-structured-full-higher_order-s911-844450d333df | test_ood_arity | 0.068 | 0.627 | -0.006 | -0.014 | 0.240 | 0.380 |
| ctd-structured-full-mlp-s911-df670cd7c6d7 | test_iid | 0.076 | 0.456 | 0.009 | 0.006 | 0.615 | 0.390 |
| ctd-structured-full-mlp-s911-df670cd7c6d7 | test_ood_arity | 0.065 | 0.768 | 0.028 | 0.025 | 0.290 | 0.380 |
| ctd-structured-full-unary-s911-540844dbc342 | test_iid | 0.121 | 0.257 | 0.019 | 0.008 | 0.615 | 0.390 |
| ctd-structured-full-unary-s911-540844dbc342 | test_ood_arity | 0.094 | 0.622 | -0.007 | -0.014 | 0.330 | 0.380 |
