# Hash encoder, latent 256 (the A100 smoke settings), all 2,400 cases x 12 epochs = 1,800 steps (commit 0e9aa87)

Joint exact match (hybrid: decisions executed from the predicted versions) / joint version accuracy (neural). Values are fractions.

| run | encoder | repr. | interaction | pretrain | set pref. | budget | params (head/total) | dev | test_iid | test_ood_ops | test_ood_depth | test_ood_roles | test_ood_time | test_ood_arity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctd-structured-full-attention-s911-24511d65f1b8 | hash | full | attention | 0 | 0.0 | all x 12 | 1054465/1795338 | 0.947 / 0.947 | 0.952 / 0.952 | 0.850 / 0.850 | 0.807 / 0.807 | 0.957 / 0.957 | 0.967 / 0.967 | 0.763 / 0.763 |
| ctd-structured-full-bilinear-s911-be03de3fc7a4 | hash | full | bilinear | 0 | 0.0 | all x 12 | 16641/757514 | 0.918 / 0.918 | 0.923 / 0.923 | 0.750 / 0.750 | 0.727 / 0.727 | 0.930 / 0.930 | 0.923 / 0.923 | 0.683 / 0.683 |
| ctd-structured-full-higher_order-s911-3f41c405039e | hash | full | higher_order | 0 | 0.0 | all x 12 | 8610/749483 | 0.908 / 0.908 | 0.920 / 0.920 | 0.697 / 0.697 | 0.717 / 0.717 | 0.893 / 0.893 | 0.903 / 0.903 | 0.543 / 0.543 |
| ctd-structured-full-mlp-s911-c7d0521e3e2a | hash | full | mlp | 0 | 0.0 | all x 12 | 8789/749662 | 0.912 / 0.912 | 0.928 / 0.928 | 0.737 / 0.737 | 0.727 / 0.727 | 0.867 / 0.867 | 0.920 / 0.920 | 0.603 / 0.603 |
| ctd-structured-full-unary-s911-f0df070d2336 | hash | full | unary | 0 | 0.0 | all x 12 | 257/741130 | 0.900 / 0.900 | 0.920 / 0.920 | 0.737 / 0.737 | 0.667 / 0.667 | 0.890 / 0.890 | 0.887 / 0.887 | 0.597 / 0.597 |

| run | split | ECE (temperature, 10 bins) | AURC | JVA - independent ref. | JVA - component ref. | complete evidence recall | D1 label acc. (neural) |
|---|---|---|---|---|---|---|---|
| ctd-structured-full-attention-s911-24511d65f1b8 | test_iid | 0.015 | 0.003 | -0.001 | -0.002 | 0.957 | 0.918 |
| ctd-structured-full-attention-s911-24511d65f1b8 | test_ood_arity | 0.131 | 0.122 | -0.012 | -0.006 | 0.927 | 0.833 |
| ctd-structured-full-bilinear-s911-be03de3fc7a4 | test_iid | 0.030 | 0.008 | -0.001 | -0.004 | 0.950 | 0.910 |
| ctd-structured-full-bilinear-s911-be03de3fc7a4 | test_ood_arity | 0.115 | 0.213 | -0.010 | -0.003 | 0.907 | 0.827 |
| ctd-structured-full-higher_order-s911-3f41c405039e | test_iid | 0.032 | 0.010 | -0.004 | -0.001 | 0.953 | 0.905 |
| ctd-structured-full-higher_order-s911-3f41c405039e | test_ood_arity | 0.275 | 0.326 | -0.034 | -0.012 | 0.923 | 0.820 |
| ctd-structured-full-mlp-s911-c7d0521e3e2a | test_iid | 0.032 | 0.009 | 0.000 | -0.004 | 0.953 | 0.917 |
| ctd-structured-full-mlp-s911-c7d0521e3e2a | test_ood_arity | 0.224 | 0.263 | -0.021 | -0.011 | 0.913 | 0.833 |
| ctd-structured-full-unary-s911-f0df070d2336 | test_iid | 0.042 | 0.011 | -0.005 | -0.005 | 0.955 | 0.913 |
| ctd-structured-full-unary-s911-f0df070d2336 | test_ood_arity | 0.200 | 0.365 | -0.022 | -0.004 | 0.880 | 0.830 |
