> 12/7 실행의 원본 요약(judge = Qwen3-8B, 같은 모델). judge가 정답이 있는 문항의 거부 답변을 정답 처리한 사례가 있어 결론에 쓰지 않는다. 재채점: results-Qwen3-8B-legacy-qa-v3-none.md.

# Public-benchmark results

## atoke

model Qwen/Qwen3-8B (b968826d9c46dd6066d109eabc6255188de91218), 300 cases, 930 questions, sampling {"max_cases": 300}, truncated prompts {'earlier': 0, 'full': 0, 'rag': 0, 'rag_dense': 0, 'mem_latest': 0, 'mem_append': 0, 'mem_bitemporal': 0}; judge Qwen/Qwen3-8B

| method | judge [95% CI, by case] | match | AToKe-ME:historical (n=304) | AToKe-ME:updated (n=304) | AToKe-SE:historical (n=161) | AToKe-SE:updated (n=161) |
|---|---|---|---|---|---|---|
| full | 0.859 [0.824, 0.890] | 0.860 | 0.905 | 0.898 | 0.789 | 0.770 |
| rag | 0.859 [0.824, 0.890] | 0.861 | 0.905 | 0.895 | 0.789 | 0.776 |
| rag_dense | 0.857 [0.822, 0.888] | 0.859 | 0.901 | 0.895 | 0.789 | 0.770 |
| mem_latest | 0.202 [0.178, 0.229] | 0.168 | 0.049 | 0.303 | 0.037 | 0.466 |
| mem_append | 0.113 [0.088, 0.139] | 0.068 | 0.122 | 0.099 | 0.124 | 0.112 |
| mem_bitemporal | 0.883 [0.851, 0.911] | 0.876 | 0.921 | 0.931 | 0.795 | 0.807 |

mem_bitemporal minus each method, judge accuracy per case (sign-flip over cases):

- vs full: +0.025 [+0.008, +0.045], p=0.0066, 21/6 cases better/worse
- vs rag: +0.025 [+0.007, +0.043], p=0.0066, 21/6 cases better/worse
- vs rag_dense: +0.027 [+0.009, +0.046], p=0.0045, 22/6 cases better/worse
- vs mem_latest: +0.592 [+0.552, +0.632], p=1e-05, 246/2 cases better/worse
- vs mem_append: +0.707 [+0.661, +0.750], p=1e-05, 244/0 cases better/worse

## longmemeval

model Qwen/Qwen3-8B (b968826d9c46dd6066d109eabc6255188de91218), 120 cases, 120 questions, sampling {"max_cases": 120, "stratify_cases": true}, truncated prompts {'full': 0, 'rag': 0, 'rag_dense': 0, 'mem_latest': 0, 'mem_append': 0, 'mem_bitemporal': 0}; judge Qwen/Qwen3-8B

| method | judge [95% CI, by case] | match | knowledge-update (n=15) | knowledge-update/abstention (n=6) | multi-session (n=15) | multi-session/abstention (n=12) | single-session-assistant (n=15) | single-session-preference (n=15) | single-session-user (n=15) | single-session-user/abstention (n=6) | temporal-reasoning (n=15) | temporal-reasoning/abstention (n=6) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | 0.517 [0.433, 0.608] | 0.075 | 0.467 | 1.000 | 0.467 | 1.000 | 0.467 | 0.000 | 0.600 | 1.000 | 0.200 | 0.833 |
| rag | 0.583 [0.492, 0.667] | 0.183 | 0.467 | 1.000 | 0.533 | 0.917 | 0.933 | 0.000 | 0.733 | 0.833 | 0.133 | 1.000 |
| rag_dense | 0.617 [0.525, 0.700] | 0.225 | 0.600 | 1.000 | 0.533 | 0.917 | 0.933 | 0.000 | 0.800 | 1.000 | 0.133 | 1.000 |
| mem_latest | 0.525 [0.433, 0.617] | 0.092 | 0.533 | 1.000 | 0.400 | 1.000 | 0.133 | 0.067 | 0.800 | 1.000 | 0.267 | 1.000 |
| mem_append | 0.550 [0.458, 0.642] | 0.100 | 0.533 | 1.000 | 0.467 | 1.000 | 0.267 | 0.133 | 0.733 | 1.000 | 0.267 | 1.000 |
| mem_bitemporal | 0.567 [0.475, 0.658] | 0.125 | 0.733 | 0.833 | 0.333 | 1.000 | 0.333 | 0.067 | 0.800 | 1.000 | 0.333 | 1.000 |

mem_bitemporal minus each method, judge accuracy per case (sign-flip over cases):

- vs full: +0.050 [-0.033, +0.133], p=0.35, 17/11 cases better/worse
- vs rag: -0.017 [-0.108, +0.075], p=0.85, 14/16 cases better/worse
- vs rag_dense: -0.050 [-0.142, +0.042], p=0.36, 12/18 cases better/worse
- vs mem_latest: +0.042 [-0.025, +0.108], p=0.33, 11/6 cases better/worse
- vs mem_append: +0.017 [-0.050, +0.083], p=0.8, 9/7 cases better/worse

## memconflict

model Qwen/Qwen3-8B (b968826d9c46dd6066d109eabc6255188de91218), 30 cases, 450 questions, sampling {"max_cases": 30, "per_case": 15}, truncated prompts {'earlier': 0, 'full': 0, 'rag': 0, 'rag_dense': 0, 'mem_latest': 0, 'mem_append': 0, 'mem_bitemporal': 0}; judge Qwen/Qwen3-8B

| method | judge [95% CI, by case] | match | conditional_conflict (n=150) | dynamic_conflict (n=150) | static_conflict (n=150) |
|---|---|---|---|---|---|
| full | 0.222 [0.187, 0.256] | 0.058 | 0.147 | 0.480 | 0.040 |
| rag | 0.416 [0.380, 0.456] | 0.056 | 0.787 | 0.327 | 0.133 |
| rag_dense | 0.387 [0.342, 0.436] | 0.067 | 0.567 | 0.387 | 0.207 |
| mem_latest | 0.278 [0.242, 0.313] | 0.036 | 0.373 | 0.280 | 0.180 |
| mem_append | 0.273 [0.233, 0.313] | 0.038 | 0.373 | 0.280 | 0.167 |
| mem_bitemporal | 0.347 [0.304, 0.391] | 0.064 | 0.433 | 0.427 | 0.180 |

mem_bitemporal minus each method, judge accuracy per case (sign-flip over cases):

- vs full: +0.124 [+0.076, +0.171], p=4e-05, 23/3 cases better/worse
- vs rag: -0.069 [-0.127, -0.016], p=0.023, 8/19 cases better/worse
- vs rag_dense: -0.040 [-0.096, +0.009], p=0.17, 9/15 cases better/worse
- vs mem_latest: +0.069 [+0.033, +0.104], p=0.0013, 17/4 cases better/worse
- vs mem_append: +0.073 [+0.040, +0.107], p=0.00017, 17/3 cases better/worse

## memoryagentbench

model Qwen/Qwen3-8B (b968826d9c46dd6066d109eabc6255188de91218), 4 cases, 400 questions, sampling {"case_filter": "_(6k|32k)/"}, truncated prompts {'full': 0, 'rag': 0, 'rag_dense': 0, 'mem_latest': 0, 'mem_append': 0, 'mem_bitemporal': 0}; judge Qwen/Qwen3-8B

| method | judge [95% CI, by case] | match | factconsolidation_mh_32k (n=100) | factconsolidation_mh_6k (n=100) | factconsolidation_sh_32k (n=100) | factconsolidation_sh_6k (n=100) |
|---|---|---|---|---|---|---|
| full | 0.240 [0.110, 0.355] | 0.175 | 0.260 | 0.060 | 0.390 | 0.250 |
| rag | 0.190 [0.055, 0.325] | 0.163 | 0.080 | 0.030 | 0.400 | 0.250 |
| rag_dense | 0.190 [0.040, 0.340] | 0.177 | 0.050 | 0.030 | 0.410 | 0.270 |
| mem_latest | 0.072 [0.050, 0.092] | 0.033 | 0.040 | 0.080 | 0.070 | 0.100 |
| mem_append | 0.065 [0.055, 0.075] | 0.033 | 0.050 | 0.060 | 0.070 | 0.080 |
| mem_bitemporal | 0.090 [0.077, 0.100] | 0.045 | 0.100 | 0.070 | 0.090 | 0.100 |

mem_bitemporal minus each method, judge accuracy per case (sign-flip over cases):

- vs full: -0.150 [-0.263, -0.032], p=0.25, 1/3 cases better/worse
- vs rag: -0.100 [-0.230, +0.030], p=0.5, 2/2 cases better/worse
- vs rag_dense: -0.100 [-0.245, +0.045], p=0.5, 2/2 cases better/worse
- vs mem_latest: +0.018 [-0.005, +0.045], p=0.5, 2/1 cases better/worse
- vs mem_append: +0.025 [+0.013, +0.042], p=0.12, 4/0 cases better/worse

## minteval

model Qwen/Qwen3-8B (b968826d9c46dd6066d109eabc6255188de91218), 60 cases, 499 questions, sampling {"max_cases": 60, "per_case": 10, "max_item_chars": 4000}, truncated prompts {'full': 0, 'rag': 0, 'rag_dense': 0, 'mem_latest': 0, 'mem_append': 0, 'mem_bitemporal': 0}; judge Qwen/Qwen3-8B

| method | judge [95% CI, by case] | match | github_commits:counting (n=11) | github_commits:history (n=71) | github_commits:multi-hop (n=34) | github_commits:ordering (n=41) | github_commits:simple (n=33) | multi_turn_dialogue:counting (n=22) | multi_turn_dialogue:history (n=22) | multi_turn_dialogue:multi-hop (n=22) | multi_turn_dialogue:ordering (n=22) | multi_turn_dialogue:simple (n=22) | state_tracking:counting (n=18) | state_tracking:history (n=18) | state_tracking:multi-hop (n=18) | state_tracking:ordering (n=18) | state_tracking:simple (n=18) | wiki_revisions:counting (n=6) | wiki_revisions:history (n=37) | wiki_revisions:multi-hop (n=26) | wiki_revisions:ordering (n=19) | wiki_revisions:simple (n=21) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | 0.329 [0.282, 0.375] | 0.214 | 0.455 | 0.254 | 0.265 | 0.195 | 0.242 | 0.000 | 0.636 | 0.227 | 0.000 | 0.773 | 0.389 | 0.444 | 0.278 | 0.278 | 0.889 | 0.000 | 0.568 | 0.538 | 0.053 | 0.143 |
| rag | 0.351 [0.306, 0.396] | 0.238 | 0.273 | 0.282 | 0.265 | 0.220 | 0.515 | 0.000 | 0.636 | 0.273 | 0.045 | 0.727 | 0.389 | 0.444 | 0.278 | 0.278 | 0.889 | 0.167 | 0.541 | 0.423 | 0.105 | 0.238 |
| rag_dense | 0.339 [0.292, 0.386] | 0.253 | 0.273 | 0.225 | 0.235 | 0.146 | 0.515 | 0.000 | 0.591 | 0.273 | 0.045 | 0.727 | 0.389 | 0.444 | 0.278 | 0.278 | 0.889 | 0.167 | 0.568 | 0.462 | 0.053 | 0.333 |
| mem_latest | 0.218 [0.174, 0.263] | 0.048 | 0.182 | 0.169 | 0.176 | 0.073 | 0.030 | 0.000 | 0.591 | 0.136 | 0.045 | 0.773 | 0.167 | 0.500 | 0.611 | 0.167 | 0.444 | 0.000 | 0.189 | 0.385 | 0.000 | 0.000 |
| mem_append | 0.261 [0.212, 0.309] | 0.130 | 0.182 | 0.169 | 0.206 | 0.073 | 0.061 | 0.000 | 0.636 | 0.136 | 0.091 | 0.727 | 0.333 | 0.444 | 0.722 | 0.333 | 0.500 | 0.000 | 0.405 | 0.423 | 0.053 | 0.000 |
| mem_bitemporal | 0.267 [0.227, 0.307] | 0.140 | 0.182 | 0.127 | 0.206 | 0.171 | 0.273 | 0.000 | 0.636 | 0.045 | 0.091 | 0.682 | 0.389 | 0.556 | 0.500 | 0.333 | 0.278 | 0.000 | 0.297 | 0.500 | 0.105 | 0.190 |

mem_bitemporal minus each method, judge accuracy per case (sign-flip over cases):

- vs full: -0.068 [-0.116, -0.022], p=0.006, 11/27 cases better/worse
- vs rag: -0.090 [-0.140, -0.040], p=0.00076, 11/33 cases better/worse
- vs rag_dense: -0.076 [-0.129, -0.026], p=0.0048, 12/30 cases better/worse
- vs mem_latest: +0.052 [+0.012, +0.094], p=0.015, 24/12 cases better/worse
- vs mem_append: +0.012 [-0.030, +0.052], p=0.56, 19/14 cases better/worse

