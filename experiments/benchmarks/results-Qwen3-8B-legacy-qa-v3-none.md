> 12/7 Qwen3-8B 실행(nl-notices 2d7272c–381da8c 코드, 14,394 예측)을 scorer qa-v3, `--equivalence none`으로 재채점한 결과(12/8). 규칙으로 판정 못 한 답(coverage < 1)은 빠져 있어, AToKe 외 데이터셋의 answer는 최종값이 아니다. BEM 포함 재채점은 A100에서 `overnight.sh` P0로 한다. 원래 judge 결과는 results-Qwen3-8B-legacy-judge.md.

# Public-benchmark results

Scorer qa-v3 (equivalence: none), repository ff7b8b87857fa3dd1dc53619e8fbdf10306ab594+dirty. `answer` = answer correctness by dataset rules (and the BEM classifier where rules cannot decide), question-micro with a 95% case bootstrap; `coverage` = share decided. False abstention = refusals on answerable questions; correct abstention = accuracy on labelled unanswerable questions. match/exact/f1 are auxiliary string scores. Evidence accuracy: N/A (no gold evidence ids).

## atoke

model Qwen/Qwen3-8B (model revision b968826d9c46dd6066d109eabc6255188de91218, repository not recorded), 300 cases, 930 questions, sampling {"max_cases": 300}

| method | answer [95% CI] | coverage | answerable | false abstention | correct abstention | historical | updated | paired | match | exact | f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| full | 0.856 [0.819, 0.888] | 1.00 | 0.856 | 0.135 | N/A | 0.854 | 0.858 | 0.828 | 0.860 | 0.856 | 0.859 |
| rag | 0.857 [0.820, 0.889] | 1.00 | 0.857 | 0.134 | N/A | 0.854 | 0.860 | 0.828 | 0.861 | 0.857 | 0.860 |
| rag_dense | 0.855 [0.819, 0.887] | 1.00 | 0.855 | 0.137 | N/A | 0.852 | 0.858 | 0.826 | 0.859 | 0.855 | 0.858 |
| mem_latest | 0.166 [0.146, 0.187] | 1.00 | 0.166 | 0.359 | N/A | 0.004 | 0.327 | 0.004 | 0.168 | 0.166 | 0.268 |
| mem_append | 0.067 [0.048, 0.088] | 1.00 | 0.067 | 0.822 | N/A | 0.054 | 0.080 | 0.019 | 0.068 | 0.067 | 0.087 |
| mem_bitemporal | 0.868 [0.833, 0.899] | 1.00 | 0.868 | 0.117 | N/A | 0.854 | 0.882 | 0.841 | 0.876 | 0.869 | 0.876 |

## longmemeval

model Qwen/Qwen3-8B (model revision b968826d9c46dd6066d109eabc6255188de91218, repository not recorded), 120 cases, 120 questions, sampling {"max_cases": 120, "stratify_cases": true}

| method | answer [95% CI] | coverage | answerable | false abstention | correct abstention | historical | updated | paired | match | exact | f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| full | 0.309 [0.216, 0.402] | 0.81 | 0.015 | 0.985 | 0.967 | N/A | N/A | N/A | 0.075 | 0.008 | 0.111 |
| rag | 0.464 [0.348, 0.580] | 0.57 | 0.103 | 0.897 | 0.933 | N/A | N/A | N/A | 0.183 | 0.042 | 0.205 |
| rag_dense | 0.508 [0.385, 0.631] | 0.54 | 0.162 | 0.838 | 0.964 | N/A | N/A | N/A | 0.225 | 0.058 | 0.246 |
| mem_latest | 0.341 [0.242, 0.440] | 0.76 | 0.016 | 0.984 | 1.000 | N/A | N/A | N/A | 0.092 | 0.008 | 0.113 |
| mem_append | 0.354 [0.253, 0.456] | 0.66 | 0.019 | 0.981 | 1.000 | N/A | N/A | N/A | 0.100 | 0.008 | 0.137 |
| mem_bitemporal | 0.352 [0.250, 0.455] | 0.73 | 0.034 | 0.966 | 0.967 | N/A | N/A | N/A | 0.125 | 0.025 | 0.142 |

## memconflict

model Qwen/Qwen3-8B (model revision b968826d9c46dd6066d109eabc6255188de91218, repository not recorded), 30 cases, 450 questions, sampling {"max_cases": 30, "per_case": 15}

| method | answer [95% CI] | coverage | answerable | false abstention | correct abstention | historical | updated | paired | match | exact | f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| full | 0.117 [0.078, 0.156] | 0.53 | 0.117 | 0.724 | N/A | N/A | N/A | N/A | 0.058 | 0.000 | 0.183 |
| rag | 0.251 [0.190, 0.319] | 0.38 | 0.251 | 0.637 | N/A | N/A | N/A | N/A | 0.053 | 0.011 | 0.285 |
| rag_dense | 0.282 [0.210, 0.357] | 0.39 | 0.282 | 0.586 | N/A | N/A | N/A | N/A | 0.064 | 0.004 | 0.275 |
| mem_latest | 0.215 [0.174, 0.260] | 0.50 | 0.215 | 0.677 | N/A | N/A | N/A | N/A | 0.036 | 0.004 | 0.225 |
| mem_append | 0.193 [0.147, 0.238] | 0.48 | 0.193 | 0.706 | N/A | N/A | N/A | N/A | 0.038 | 0.004 | 0.230 |
| mem_bitemporal | 0.211 [0.157, 0.266] | 0.47 | 0.211 | 0.732 | N/A | N/A | N/A | N/A | 0.064 | 0.004 | 0.226 |

## memoryagentbench

model Qwen/Qwen3-8B (model revision b968826d9c46dd6066d109eabc6255188de91218, repository not recorded), 4 cases, 400 questions, sampling {"case_filter": "_(6k|32k)/"}

| method | answer [95% CI] | coverage | answerable | false abstention | correct abstention | historical | updated | paired | match | exact | f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| full | 0.037 [0.000, 0.270] | 0.27 | 0.037 | 0.963 | N/A | N/A | N/A | N/A | 0.175 | 0.010 | 0.070 |
| rag | 0.273 [0.000, 0.800] | 0.22 | 0.273 | 0.727 | N/A | N/A | N/A | N/A | 0.163 | 0.058 | 0.098 |
| rag_dense | 0.373 [0.000, 0.760] | 0.13 | 0.373 | 0.627 | N/A | N/A | N/A | N/A | 0.177 | 0.048 | 0.099 |
| mem_latest | 0.017 [0.000, 0.043] | 0.88 | 0.017 | 0.983 | N/A | N/A | N/A | N/A | 0.033 | 0.015 | 0.024 |
| mem_append | 0.031 [0.000, 0.063] | 0.89 | 0.031 | 0.969 | N/A | N/A | N/A | N/A | 0.033 | 0.028 | 0.031 |
| mem_bitemporal | 0.020 [0.000, 0.053] | 0.87 | 0.020 | 0.980 | N/A | N/A | N/A | N/A | 0.045 | 0.018 | 0.028 |

## minteval

model Qwen/Qwen3-8B (model revision b968826d9c46dd6066d109eabc6255188de91218, repository not recorded), 60 cases, 499 questions, sampling {"max_cases": 60, "per_case": 10, "max_item_chars": 4000}

| method | answer [95% CI] | coverage | answerable | false abstention | correct abstention | historical | updated | paired | match | exact | f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| full | 0.091 [0.049, 0.146] | 0.48 | 0.091 | 0.892 | N/A | N/A | N/A | N/A | 0.210 | 0.040 | 0.132 |
| rag | 0.150 [0.100, 0.211] | 0.51 | 0.150 | 0.826 | N/A | N/A | N/A | N/A | 0.226 | 0.068 | 0.159 |
| rag_dense | 0.184 [0.128, 0.254] | 0.50 | 0.184 | 0.788 | N/A | N/A | N/A | N/A | 0.240 | 0.086 | 0.176 |
| mem_latest | 0.025 [0.007, 0.047] | 0.89 | 0.025 | 0.968 | N/A | N/A | N/A | N/A | 0.042 | 0.022 | 0.057 |
| mem_append | 0.082 [0.045, 0.128] | 0.74 | 0.082 | 0.902 | N/A | N/A | N/A | N/A | 0.118 | 0.052 | 0.118 |
| mem_bitemporal | 0.089 [0.050, 0.137] | 0.65 | 0.089 | 0.908 | N/A | N/A | N/A | N/A | 0.132 | 0.048 | 0.105 |

## mem_bitemporal minus each method

25 contrasts, Holm-adjusted together. Macro = mean of per-case differences (tested); micro = pooled question difference. Non-inferiority (H2, vs mem_latest): lower macro bound > −0.05.

| dataset | versus | field | macro Δ [95% CI] | micro Δ [95% CI] | sign-flip p | Holm p | cases +/− |
|---|---|---|---|---|---|---|---|
| atoke | full | answer_correct | +0.018 [-0.003, +0.039] | +0.012 [-0.005, +0.030] | 0.1 | 1 | 21/14 |
| atoke | rag | answer_correct | +0.016 [-0.004, +0.037] | +0.011 [-0.005, +0.028] | 0.13 | 1 | 21/14 |
| atoke | rag_dense | answer_correct | +0.018 [-0.002, +0.040] | +0.013 [-0.004, +0.031] | 0.094 | 1 | 22/14 |
| atoke | mem_latest | answer_correct | +0.616 [+0.576, +0.655] | +0.702 [+0.664, +0.736] | 1e-05 | 0.00025 | 247/0 (non-inferior at 5pp: yes) |
| atoke | mem_append | answer_correct | +0.732 [+0.687, +0.775] | +0.801 [+0.762, +0.836] | 1e-05 | 0.00025 | 244/0 |
| longmemeval | full | match | +0.050 [-0.017, +0.117] | +0.050 [-0.017, +0.117] | 0.24 | 1 | 12/6 |
| longmemeval | rag | match | -0.058 [-0.133, +0.017] | -0.058 [-0.133, +0.017] | 0.21 | 1 | 8/15 |
| longmemeval | rag_dense | match | -0.100 [-0.175, -0.025] | -0.100 [-0.175, -0.025] | 0.012 | 0.21 | 4/16 |
| longmemeval | mem_latest | match | +0.033 [-0.033, +0.100] | +0.033 [-0.033, +0.100] | 0.45 | 1 | 10/6 (non-inferior at 5pp: yes) |
| longmemeval | mem_append | match | +0.025 [-0.025, +0.075] | +0.025 [-0.025, +0.075] | 0.55 | 1 | 7/4 |
| memconflict | full | match | +0.007 [-0.011, +0.022] | +0.007 [-0.011, +0.022] | 0.61 | 1 | 8/4 |
| memconflict | rag | match | +0.011 [-0.007, +0.027] | +0.011 [-0.007, +0.027] | 0.31 | 1 | 9/3 |
| memconflict | rag_dense | match | -0.000 [-0.020, +0.018] | +0.000 [-0.020, +0.018] | 1 | 1 | 6/4 |
| memconflict | mem_latest | match | +0.029 [+0.011, +0.049] | +0.029 [+0.011, +0.049] | 0.0076 | 0.14 | 10/1 (non-inferior at 5pp: yes) |
| memconflict | mem_append | match | +0.027 [+0.004, +0.051] | +0.027 [+0.004, +0.051] | 0.055 | 0.94 | 9/2 |
| memoryagentbench | full | match | -0.130 [-0.253, -0.015] | -0.130 [-0.253, -0.015] | 0.12 | 1 | 0/4 |
| memoryagentbench | rag | match | -0.118 [-0.242, -0.005] | -0.117 [-0.242, -0.005] | 0.25 | 1 | 0/3 |
| memoryagentbench | rag_dense | match | -0.133 [-0.260, -0.010] | -0.133 [-0.260, -0.010] | 0.25 | 1 | 0/3 |
| memoryagentbench | mem_latest | match | +0.013 [+0.000, +0.025] | +0.013 [+0.000, +0.025] | 0.5 | 1 | 2/0 (non-inferior at 5pp: yes) |
| memoryagentbench | mem_append | match | +0.013 [+0.000, +0.030] | +0.013 [+0.000, +0.030] | 0.5 | 1 | 2/0 |
| minteval | full | match | -0.083 [-0.127, -0.041] | -0.078 [-0.124, -0.036] | 0.00032 | 0.0064 | 9/26 |
| minteval | rag | match | -0.095 [-0.139, -0.054] | -0.094 [-0.139, -0.052] | 4e-05 | 0.00088 | 7/33 |
| minteval | rag_dense | match | -0.112 [-0.161, -0.065] | -0.108 [-0.157, -0.063] | 2e-05 | 0.00046 | 7/34 |
| minteval | mem_latest | match | +0.085 [+0.048, +0.124] | +0.090 [+0.051, +0.132] | 7e-05 | 0.0015 | 24/5 (non-inferior at 5pp: yes) |
| minteval | mem_append | match | +0.016 [-0.011, +0.045] | +0.014 [-0.012, +0.042] | 0.26 | 1 | 15/11 |
