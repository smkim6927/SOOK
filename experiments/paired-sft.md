# TimelineGen paired SFT

SOOK의 구조화 근거 선택을 Qwen3-1.7B에 한 글자 선택 문제로 학습한다. 30개 family 중 18개를 학습, 6개를 dev, 나머지 6개를 test에 사용한다. 각 family는 같은 정정이 과거 질의 시각을 가로지르는 경우와 가로지르지 않는 경우를 모두 포함한다.

| 설정 | 값 |
|---|---|
| 기반 모델 | Qwen3-1.7B, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| 학습 | Q/V LoRA rank 8, α=16, AdamW, 학습률 0.0002, seed 911 |
| 데이터 | train 36개 에피소드, E2·E4 각 36쌍. dev/test 각각 12개 에피소드, 108질의 |
| 평가 | 동일한 공개 기록·선택지·질의. 정답 버전과 보류를 포함한 근거 ID 기준 |

## 결과

아직 1.7B 실행 결과가 없다. 작은 무작위 Qwen3로 같은 명령을 끝까지 돌려 72쌍 학습, dev 전후 평가, test 재로드 평가가 동작하는 것만 확인했다. GPU 서버에서 아래를 실행한 뒤 각 폴더 `metrics.json`의 근거 일치, `reactivation_accuracy`(E2), `bitemporal_paired_accuracy`(E4)를 이 문서에 결과 표로 적는다. 같은 test 108질의의 CPU 방법 결과는 [starter](starter.md)에 있다.

```sh
.venv/bin/python -m sook.paired_sft train --output experiments/runs/sft-911
.venv/bin/python -m sook.paired_sft evaluate --data data/processed/timelinegen/test.jsonl \
    --output experiments/runs/sft-911-test-base
.venv/bin/python -m sook.paired_sft evaluate --data data/processed/timelinegen/test.jsonl \
    --adapter experiments/runs/sft-911/adapter --output experiments/runs/sft-911-test
```

[입력과 채점 정의](../docs/protocol.md) · [실행 명령](../README.md)
