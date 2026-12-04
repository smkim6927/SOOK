# TimelineGen paired SFT

SOOK의 구조화 근거 선택을 Qwen3-1.7B에 한 글자 선택 문제로 학습했다. 30개 family 중 18개를 학습, 6개를 dev, 나머지 6개를 test에 사용한다. 각 family는 같은 정정이 과거 질의 시각을 가로지르는 경우와 가로지르지 않는 경우를 모두 포함한다.

| 설정 | 값 |
|---|---|
| 기반 모델 | Qwen3-1.7B, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| 학습 | Q/V LoRA rank 8, α=16, AdamW, 학습률 0.0002, seed 911 |
| 데이터 | train 36개 에피소드, E2·E4 각 36쌍. dev/test 각각 12개 에피소드, 108질의 |
| 평가 | 동일한 공개 기록·선택지·질의. 정답 버전과 보류를 포함한 근거 ID 기준 |

[입력과 채점 정의](../docs/protocol.md) · [실행 명령](../README.md)
