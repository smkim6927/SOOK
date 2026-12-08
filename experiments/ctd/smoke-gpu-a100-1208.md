# CTD runs in experiments/runs/ctd-gpu-smoke (A100, commit 0e9aa87, 2026-12-08; analysis: smoke-gpu-1208.md)

Joint exact match (hybrid: decisions executed from the predicted versions) / joint version accuracy (neural). Values are fractions.

| run | encoder | repr. | interaction | pretrain | set pref. | params (head/total) | dev | test_iid | test_ood_ops | test_ood_depth | test_ood_roles | test_ood_time | test_ood_arity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctd-structured-contrastive-higher_order-pre1-s911-0e8339beecd8 | Qwen/Qwen3-Embedding-0.6B | contrastive | higher_order | 1 | 0.0 | 8610/739499 | 0.235 / 0.235 | 0.220 / 0.220 | 0.010 / 0.010 | 0.000 / 0.000 | 0.240 / 0.240 | 0.225 / 0.225 | 0.130 / 0.130 |
| ctd-structured-contrastive_role-higher_order-pre1-s911-c6590fd7898a | Qwen/Qwen3-Embedding-0.6B | contrastive_role | higher_order | 1 | 0.0 | 8610/739499 | 0.275 / 0.275 | 0.265 / 0.265 | 0.010 / 0.010 | 0.000 / 0.000 | 0.250 / 0.250 | 0.280 / 0.280 | 0.095 / 0.095 |
| ctd-structured-frozen-higher_order-pre1-s911-5cf5279bb457 | Qwen/Qwen3-Embedding-0.6B | frozen | higher_order | 1 | 0.0 | 8610/739499 | 0.250 / 0.250 | 0.255 / 0.255 | 0.005 / 0.005 | 0.000 / 0.000 | 0.260 / 0.260 | 0.290 / 0.290 | 0.125 / 0.125 |
| ctd-structured-full-attention-s911-4a5bb14568f1 | Qwen/Qwen3-Embedding-0.6B | full | attention | 0 | 0.0 | 1054465/1795338 | 0.605 / 0.605 | 0.620 / 0.620 | 0.185 / 0.185 | 0.110 / 0.110 | 0.610 / 0.610 | 0.565 / 0.565 | 0.325 / 0.325 |
| ctd-structured-full-bilinear-s911-e48476d0811c | Qwen/Qwen3-Embedding-0.6B | full | bilinear | 0 | 0.0 | 16641/757514 | 0.490 / 0.490 | 0.420 / 0.420 | 0.100 / 0.100 | 0.045 / 0.045 | 0.480 / 0.480 | 0.405 / 0.405 | 0.120 / 0.120 |
| ctd-structured-full-higher_order-s911-5a83dcfb0df2 | Qwen/Qwen3-Embedding-0.6B | full | higher_order | 0 | 0.0 | 8610/749483 | 0.480 / 0.480 | 0.425 / 0.425 | 0.060 / 0.060 | 0.060 / 0.060 | 0.455 / 0.455 | 0.410 / 0.410 | 0.235 / 0.235 |
| ctd-structured-full-mlp-s911-242a28950e9b | Qwen/Qwen3-Embedding-0.6B | full | mlp | 0 | 0.0 | 8789/749662 | 0.280 / 0.280 | 0.270 / 0.270 | 0.010 / 0.010 | 0.000 / 0.000 | 0.250 / 0.250 | 0.285 / 0.285 | 0.095 / 0.095 |
| ctd-structured-full-unary-s911-fd99abac62be | Qwen/Qwen3-Embedding-0.6B | full | unary | 0 | 0.0 | 257/741130 | 0.535 / 0.535 | 0.425 / 0.425 | 0.045 / 0.045 | 0.060 / 0.060 | 0.480 / 0.480 | 0.450 / 0.450 | 0.220 / 0.220 |
| ctd-structured-tpour-higher_order-pre1-s911-01e36fc10064 | Qwen/Qwen3-Embedding-0.6B | tpour | higher_order | 1 | 0.0 | 8610/739499 | 0.250 / 0.250 | 0.220 / 0.220 | 0.000 / 0.000 | 0.000 / 0.000 | 0.240 / 0.240 | 0.225 / 0.225 | 0.130 / 0.130 |

| run | split | ECE (temperature, 10 bins) | AURC | JVA - independent ref. | JVA - component ref. | complete evidence recall | D1 label acc. (neural) |
|---|---|---|---|---|---|---|---|
| ctd-structured-contrastive-higher_order-pre1-s911-0e8339beecd8 | test_iid | 0.051 | 0.510 | -0.007 | -0.007 | 0.105 | 0.390 |
| ctd-structured-contrastive-higher_order-pre1-s911-0e8339beecd8 | test_ood_arity | 0.063 | 0.725 | 0.002 | -0.000 | 0.000 | 0.380 |
| ctd-structured-contrastive_role-higher_order-pre1-s911-c6590fd7898a | test_iid | 0.034 | 0.464 | 0.008 | 0.007 | 0.570 | 0.390 |
| ctd-structured-contrastive_role-higher_order-pre1-s911-c6590fd7898a | test_ood_arity | 0.053 | 0.776 | 0.040 | 0.035 | 0.080 | 0.380 |
| ctd-structured-frozen-higher_order-pre1-s911-5cf5279bb457 | test_iid | 0.059 | 0.482 | 0.003 | 0.004 | 0.755 | 0.390 |
| ctd-structured-frozen-higher_order-pre1-s911-5cf5279bb457 | test_ood_arity | 0.046 | 0.738 | 0.012 | 0.003 | 0.305 | 0.380 |
| ctd-structured-full-attention-s911-4a5bb14568f1 | test_iid | 0.120 | 0.132 | -0.002 | -0.005 | 0.615 | 0.390 |
| ctd-structured-full-attention-s911-4a5bb14568f1 | test_ood_arity | 0.157 | 0.666 | -0.015 | -0.027 | 0.270 | 0.380 |
| ctd-structured-full-bilinear-s911-e48476d0811c | test_iid | 0.076 | 0.301 | 0.008 | 0.009 | 0.535 | 0.390 |
| ctd-structured-full-bilinear-s911-e48476d0811c | test_ood_arity | 0.094 | 0.830 | -0.016 | -0.011 | 0.025 | 0.380 |
| ctd-structured-full-higher_order-s911-5a83dcfb0df2 | test_iid | 0.078 | 0.286 | 0.018 | 0.015 | 0.600 | 0.390 |
| ctd-structured-full-higher_order-s911-5a83dcfb0df2 | test_ood_arity | 0.068 | 0.623 | -0.007 | -0.014 | 0.260 | 0.380 |
| ctd-structured-full-mlp-s911-242a28950e9b | test_iid | 0.085 | 0.455 | 0.011 | 0.008 | 0.655 | 0.390 |
| ctd-structured-full-mlp-s911-242a28950e9b | test_ood_arity | 0.065 | 0.769 | 0.033 | 0.030 | 0.345 | 0.380 |
| ctd-structured-full-unary-s911-fd99abac62be | test_iid | 0.133 | 0.268 | 0.013 | 0.005 | 0.640 | 0.390 |
| ctd-structured-full-unary-s911-fd99abac62be | test_ood_arity | 0.104 | 0.626 | -0.016 | -0.015 | 0.325 | 0.380 |
| ctd-structured-tpour-higher_order-pre1-s911-01e36fc10064 | test_iid | 0.051 | 0.512 | -0.007 | -0.007 | 0.095 | 0.390 |
| ctd-structured-tpour-higher_order-pre1-s911-01e36fc10064 | test_ood_arity | 0.064 | 0.725 | -0.008 | -0.015 | 0.000 | 0.380 |
direct test_iid joint 0.05 unparsed 0 schema 0 execute 0
direct test_ood_arity joint 0.0 unparsed 0 schema 0 execute 0
extract test_iid joint 0.4 unparsed 0 schema 1 execute 13
extract test_ood_arity joint 0.2 unparsed 0 schema 4 execute 12
extract_oracle_anchor test_iid joint 0.4 unparsed 0 schema 1 execute 13
extract_oracle_anchor test_ood_arity joint 0.2 unparsed 0 schema 4 execute 12
