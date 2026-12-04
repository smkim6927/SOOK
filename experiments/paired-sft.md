# TimelineGen paired SFT

SOOK의 구조화 근거 선택을 Qwen3-1.7B에 한 글자 선택 문제로 학습한다. 30개 family 중 18개를 학습, 6개를 dev, 나머지 6개를 test에 사용한다. 각 family는 같은 정정이 과거 질의 시각을 가로지르는 경우와 가로지르지 않는 경우를 모두 포함한다.

| 설정 | 값 |
|---|---|
| 기반 모델 | Qwen3-1.7B, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| 학습 | Q/V LoRA rank 8, α=16, AdamW, 학습률 0.0002, seed 911 |
| 데이터 | train 36개 에피소드, E2·E4 각 36쌍. dev/test 각각 12개 에피소드, 108질의 |
| 평가 | 동일한 공개 기록·선택지·질의. 정답 버전과 보류를 포함한 근거 ID 기준 |

## 결과

아래 표는 E2·E4 쌍만 학습한 첫 실행(`--train-probes e2e4`)이다. 보류·조건부 질의를 포함한 학습과 이야기 다양화 결과는 [다양화 실험](stories.md)에 있다. 2026-12-04에 GPU 없이 CPU 4 vCPU(AMX-BF16), bfloat16, torch 2.15.0, transformers 4.56.2, peft 0.17.1로 아래 명령을 실행했다. 72 step 학습은 6분 22초 걸렸고, 12 step 평균 loss는 3.91, 2.07, 1.45, 0.86, 0.64, 1.07이었다. 같은 test 108질의의 CPU 방법 결과는 [starter](starter.md)에 있다(Versioned RAG 72, Temporal Resolver 108).

| 모델 | split | 근거 일치 | 답 일치 | 억제 대상 선택 ↓ | 과거 회상 | E2 | E4 (바뀜 / 유지) | 보류 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-1.7B 원본 | dev | 17/108 | 38/108 | 82/108 | 6/48 | 0/12 | 0/12 (0/6, 0/6) | 4/12 |
| paired SFT | dev | 52/108 | 67/108 | 56/108 | 30/48 | 4/12 | 5/12 (1/6, 4/6) | 0/12 |
| Qwen3-1.7B 원본 | test | 21/108 | 32/108 | 69/108 | 7/48 | 0/12 | 0/12 (0/6, 0/6) | 3/12 |
| paired SFT | test | 58/108 | 63/108 | 46/108 | 28/48 | 8/12 | 6/12 (2/6, 4/6) | 0/12 |

E3는 두 모델 모두 E2와 같다. test에서 에피소드 안 질의 위치별로 보면, 학습한 쌍에 해당하는 위치 0–3은 paired SFT가 12개 중 10, 8, 8, 10개를 맞혔다(원본 2, 3, 4, 0). 학습하지 않은 야간 조건 질의는 2/12, 경계 질의와 복귀 질의는 각각 6/12였다. 학습 쌍에 보류(Z) 정답이 없으므로 보류 질의는 원본 3/12에서 0/12가 되었다. 정답 버전과 같은 값을 가진 묵은 기록을 고른 경우가 있어 답 일치가 근거 일치보다 높다. 템플릿 밖 시간선 평가는 [점검 기록](audit.md)에 있다.

```sh
.venv/bin/python -m sook.paired_sft train --train-probes e2e4 --output experiments/runs/sft-911
.venv/bin/python -m sook.paired_sft evaluate --data data/processed/timelinegen/test.jsonl \
    --output experiments/runs/sft-911-test-base
.venv/bin/python -m sook.paired_sft evaluate --data data/processed/timelinegen/test.jsonl \
    --adapter experiments/runs/sft-911/adapter --output experiments/runs/sft-911-test
```

[입력과 채점 정의](../docs/protocol.md) · [실행 명령](../README.md)
