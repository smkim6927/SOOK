# CTD runs in experiments/runs/ctd-cpu-smoke

Joint exact match (hybrid: decisions executed from the predicted versions) / joint version accuracy (neural). Values are fractions.

| run | encoder | repr. | interaction | pretrain | set pref. | budget | params (head/total) | dev | test_iid | test_ood_ops | test_ood_depth | test_ood_roles | test_ood_time | test_ood_arity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctd-structured-contrastive-higher_order-pre2-s911-1bd8621900eb | hash | contrastive | higher_order | 2 | 0.0 | all x 12 | 1170/48731 | 0.278 / 0.278 | 0.270 / 0.270 | 0.003 / 0.003 | 0.000 / 0.000 | 0.277 / 0.277 | 0.257 / 0.257 | 0.103 / 0.103 |
| ctd-structured-contrastive_role-higher_order-pre2-s911-9b446f2d29d8 | hash | contrastive_role | higher_order | 2 | 0.0 | all x 12 | 1170/48731 | 0.307 / 0.307 | 0.293 / 0.293 | 0.007 / 0.007 | 0.017 / 0.017 | 0.273 / 0.273 | 0.297 / 0.297 | 0.097 / 0.097 |
| ctd-structured-frozen-higher_order-s911-245afacaba4b | hash | frozen | higher_order | 0 | 0.0 | all x 12 | 1170/48731 | 0.277 / 0.277 | 0.250 / 0.250 | 0.003 / 0.003 | 0.003 / 0.003 | 0.270 / 0.270 | 0.273 / 0.273 | 0.093 / 0.093 |
| ctd-structured-full-attention-s911-b52228f128b8 | hash | full | attention | 0 | 0.0 | all x 12 | 67009/117066 | 0.915 / 0.915 | 0.917 / 0.917 | 0.723 / 0.723 | 0.670 / 0.670 | 0.897 / 0.897 | 0.913 / 0.913 | 0.697 / 0.697 |
| ctd-structured-full-bilinear-s911-fdc3e0b62e80 | hash | full | bilinear | 0 | 0.0 | all x 12 | 2113/52170 | 0.850 / 0.850 | 0.873 / 0.873 | 0.600 / 0.600 | 0.650 / 0.650 | 0.873 / 0.873 | 0.847 / 0.847 | 0.467 / 0.467 |
| ctd-structured-full-higher_order-s911-348e62c0a6cf | hash | full | higher_order | 0 | 0.0 | all x 12 | 1170/51227 | 0.835 / 0.835 | 0.830 / 0.830 | 0.623 / 0.623 | 0.503 / 0.503 | 0.807 / 0.807 | 0.787 / 0.787 | 0.453 / 0.453 |
| ctd-structured-full-higher_order-sp-s911-c11818ddb869 | hash | full | higher_order | 0 | 0.5 | all x 12 | 1170/51227 | 0.818 / 0.818 | 0.803 / 0.803 | 0.497 / 0.497 | 0.433 / 0.433 | 0.767 / 0.767 | 0.780 / 0.780 | 0.427 / 0.427 |
| ctd-structured-full-mlp-s911-c3bfb0c80a3f | hash | full | mlp | 0 | 0.0 | all x 12 | 1112/51169 | 0.880 / 0.880 | 0.907 / 0.907 | 0.753 / 0.753 | 0.680 / 0.680 | 0.853 / 0.853 | 0.877 / 0.877 | 0.583 / 0.583 |
| ctd-structured-full-unary-s911-2391b7d03277 | hash | full | unary | 0 | 0.0 | all x 12 | 65/50122 | 0.772 / 0.772 | 0.768 / 0.768 | 0.397 / 0.397 | 0.323 / 0.323 | 0.747 / 0.747 | 0.737 / 0.737 | 0.367 / 0.367 |
| ctd-structured-tpour-higher_order-pre2-s911-354b589fa4f2 | hash | tpour | higher_order | 2 | 0.0 | all x 12 | 1170/48731 | 0.278 / 0.278 | 0.268 / 0.268 | 0.003 / 0.003 | 0.000 / 0.000 | 0.277 / 0.277 | 0.257 / 0.257 | 0.103 / 0.103 |

| run | split | ECE (temperature, 10 bins) | AURC | JVA - independent ref. | JVA - component ref. | complete evidence recall | D1 label acc. (neural) |
|---|---|---|---|---|---|---|---|
| ctd-structured-contrastive-higher_order-pre2-s911-1bd8621900eb | test_iid | 0.051 | 0.485 | 0.004 | 0.003 | 0.710 | 0.650 |
| ctd-structured-contrastive-higher_order-pre2-s911-1bd8621900eb | test_ood_arity | 0.024 | 0.767 | -0.014 | -0.018 | 0.430 | 0.550 |
| ctd-structured-contrastive_role-higher_order-pre2-s911-9b446f2d29d8 | test_iid | 0.055 | 0.463 | 0.011 | 0.009 | 0.702 | 0.637 |
| ctd-structured-contrastive_role-higher_order-pre2-s911-9b446f2d29d8 | test_ood_arity | 0.052 | 0.812 | -0.002 | -0.006 | 0.517 | 0.530 |
| ctd-structured-frozen-higher_order-s911-245afacaba4b | test_iid | 0.017 | 0.493 | -0.005 | -0.005 | 0.680 | 0.520 |
| ctd-structured-frozen-higher_order-s911-245afacaba4b | test_ood_arity | 0.048 | 0.780 | -0.004 | -0.010 | 0.453 | 0.373 |
| ctd-structured-full-attention-s911-b52228f128b8 | test_iid | 0.025 | 0.009 | 0.003 | -0.002 | 0.795 | 0.768 |
| ctd-structured-full-attention-s911-b52228f128b8 | test_ood_arity | 0.120 | 0.219 | -0.003 | -0.007 | 0.663 | 0.677 |
| ctd-structured-full-bilinear-s911-fdc3e0b62e80 | test_iid | 0.051 | 0.020 | 0.015 | 0.005 | 0.813 | 0.820 |
| ctd-structured-full-bilinear-s911-fdc3e0b62e80 | test_ood_arity | 0.195 | 0.477 | -0.045 | -0.032 | 0.583 | 0.730 |
| ctd-structured-full-higher_order-s911-348e62c0a6cf | test_iid | 0.055 | 0.032 | 0.007 | -0.002 | 0.815 | 0.815 |
| ctd-structured-full-higher_order-s911-348e62c0a6cf | test_ood_arity | 0.141 | 0.464 | -0.028 | -0.008 | 0.633 | 0.697 |
| ctd-structured-full-higher_order-sp-s911-c11818ddb869 | test_iid | 0.061 | 0.042 | 0.005 | -0.005 | 0.803 | 0.787 |
| ctd-structured-full-higher_order-sp-s911-c11818ddb869 | test_ood_arity | 0.133 | 0.477 | -0.033 | -0.004 | 0.597 | 0.667 |
| ctd-structured-full-mlp-s911-c3bfb0c80a3f | test_iid | 0.057 | 0.013 | 0.006 | -0.005 | 0.843 | 0.838 |
| ctd-structured-full-mlp-s911-c3bfb0c80a3f | test_ood_arity | 0.190 | 0.330 | -0.006 | -0.004 | 0.697 | 0.703 |
| ctd-structured-full-unary-s911-2391b7d03277 | test_iid | 0.058 | 0.049 | -0.003 | -0.007 | 0.850 | 0.803 |
| ctd-structured-full-unary-s911-2391b7d03277 | test_ood_arity | 0.136 | 0.529 | -0.030 | -0.017 | 0.630 | 0.687 |
| ctd-structured-tpour-higher_order-pre2-s911-354b589fa4f2 | test_iid | 0.049 | 0.487 | 0.005 | 0.005 | 0.710 | 0.650 |
| ctd-structured-tpour-higher_order-pre2-s911-354b589fa4f2 | test_ood_arity | 0.024 | 0.767 | -0.014 | -0.022 | 0.433 | 0.550 |
