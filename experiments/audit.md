# 점검 실행 기록 (2026-12-04)

CPU 4코어, GPU 없음, Python 3.11.18 환경에서 실행했다. 이 환경의 네트워크는 huggingface.co를 허용하지 않아 Qwen3-1.7B 가중치와 LongMemEval·MINTEval·MemoryAgentBench는 받지 못했다. 스크립트는 `experiments/audit/`에 있고, 결과 JSON은 `experiments/runs/audit/`에 저장된다(git 제외).

## 우선순위와 결과 요약

| 순위 | 항목 | 결과 |
|---|---|---|
| P0 | 단위 테스트 | 24개 통과. SFT 체크포인트 테스트는 torch 2.15 / transformers 4.56.2 / peft 0.17.1 설치 후 통과 |
| P0 | starter 재현 (`sh scripts/evaluate.sh`) | [starter](starter.md) 표와 dev/test 모두 일치 |
| P1 | gate 특징 ablation | `withdrawn`과 `newer_effective_count`를 빼면 108 → 24/108. 만점은 Resolver 규칙을 특징으로 넣은 결과 |
| P1 | 템플릿 밖 시간선 (OOD) | gate는 오프셋·연쇄 정정·연기·방해 기록에서 유지. 링크 없는 재공지에서 276/360 (무작위 ID로 동점 처리) |
| P1 | seed·family 수 | Replay 외 모든 방법이 seed와 무관하게 동일. 같은 world 유형의 에피소드는 질의별 정오가 모두 같다 |
| P2 | TimeConflict E1 재현 | 문서 수치와 일치. 질문 문장의 날짜를 쓰면 before 정확도 79–85%, 세 방법의 점수가 모든 조건에서 같다 |
| P2 | paired SFT 파이프라인 | 작은 무작위 Qwen3로 실제 TimelineGen 72쌍 학습, dev 전후 평가, test 재로드까지 동작 |
| — | Qwen3-1.7B 본 실험, LongMemEval BM25 | 실행하지 못함(HF 차단, GPU 없음) |

## 1. gate가 학습하는 것 (`gate_ablation.py`)

starter와 같은 방식으로 학습하되 일부 특징을 0으로 고정하고 TimelineGen test 108질의에서 채점했다.

| 변형 | 근거 일치 | 답 일치 | 억제 대상 선택 ↓ | 과거 회상 | E2 | E4 | 보류 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 전체 특징 | 108 | 108 | 0 | 48/48 | 12/12 | 12/12 | 12/12 |
| −`withdrawn` | 90 | 108 | 18 | 42/48 | 6/12 | 12/12 | 12/12 |
| −`newer_effective_count` | 77 | 83 | 31 | 42/48 | 6/12 | 9/12 | 12/12 |
| −둘 다 | 24 | 24 | 0 | 12/48 | 0/12 | 0/12 | 12/12 |
| −둘 다 −`specific_competitor` | 24 | 24 | 0 | 12/48 | 0/12 | 0/12 | 12/12 |
| −`future` −`expired` | 71 | 73 | 37 | 26/48 | 6/12 | 5/12 | 0/12 |
| 어휘 특징만 (bias, key, scope, relevance) | 12 | 12 | 0 | 0/48 | 0/12 | 0/12 | 12/12 |
| `newer_effective_count`에서 철회 필터 제거 | 108 | 108 | 0 | 48/48 | 12/12 | 12/12 | 12/12 |

두 특징을 함께 빼면 gate는 Replay(40)와 Hard Forgetting(42)보다 낮아진다. 철회 여부를 `withdrawn`으로만 주고 효력일 비교는 철회를 반영하지 않은 개수로 바꿔도 만점이므로, gate가 학습한 것은 규칙 출력의 가중치이다. starter 문서가 밝힌 대로 현재 gate 결과는 학습된 시간 추론의 증거가 아니다. 이 비교를 본문에 넣으려면 철회·효력일 순서를 원시 날짜와 링크에서 학습하는 모델이 필요하다.

## 2. 템플릿 밖 시간선 (`ood_stress.py`)

TimelineGen은 모든 family에서 기록과 질의를 같은 상대 날짜에 둔다. 아래 다섯 시나리오는 gold ID를 시나리오마다 직접 작성했고, gate는 원래 TimelineGen train(seed 911)으로 학습했다. 시나리오마다 30 family × 정정 조건 2개 = 60 에피소드이다. 수치는 근거 ID 일치이다.

| 방법 | jitter (540) | chain (840) | postpone (660) | unlinked (360) | distractors (540) |
|---|---:|---:|---:|---:|---:|
| Replay | 209 | 321 | 297 | 60 | 206 |
| Append-only | 104 | 256 | 135 | 240 | 97 |
| Hard Forgetting | 210 | 361 | 240 | 300 | 210 |
| Versioned RAG | 360 | 572 | 600 | 360 | 360 |
| Temporal Resolver | 540 | 840 | 660 | 360 | 540 |
| SOOK CPU gate | 540 | 840 | 660 | **276** | 540 |
| Oracle | 540 | 840 | 660 | 360 | 540 |

- **jitter**: 같은 이야기를 무작위 간격, 처음 보는 조건명(weekend, holiday)과 관계명으로 만든다.
- **chain**: 첫 정정을 다시 철회하는 두 번째 정정을 추가한다.
- **postpone**: 정정이 효력일을 뒤로 미룬다. 원 효력일과 새 효력일 사이를 묻는 쌍에서 Versioned RAG는 답 값도 틀린다(답 일치 600/660). 원래 템플릿에서는 옛 공지와 정정의 값이 같아 이 오류가 답 값에 드러나지 않았다.
- **unlinked**: 같은 효력일에 대해 나중에 도착한 공지가 `supersedes` 링크 없이 다른 값을 준다. 나중에 기록된 주장이 우선한다는 Resolver의 기록 시각 순서를 gold로 썼다.
- **distractors**: 같은 주체의 다른 관계, 다른 주체의 같은 관계 기록 8개를 추가한다.

gate가 unlinked에서 틀린 84건은 두 공지의 특징과 확률(0.9449)이 같아 `TemporalGate.select`의 `max((score, memory_id))`가 ID 문자열이 큰 쪽을 고른 경우이다. 정정 질의 기준으로 gold의 ID가 더 큰 32개 family는 32/32, 작은 28개 family는 0/28이었다. gate 특징에 기록 시각 순서가 없기 때문이다. 나머지 네 시나리오에서는 특징이 상대적인 규칙값이므로 날짜 간격이 달라져도 결과가 유지된다.

## 3. seed와 family 수 (`seed_sweep.py`)

seed 911, 777, 1, 2, 3, 42, 2024와 family 30·50에서 test 근거 일치를 셌다.

| family | Replay | Append-only | Hard Forgetting | Versioned RAG | Resolver | gate |
|---:|---|---:|---:|---:|---:|---:|
| 30 (test 108질의) | 40–42 | 18 | 42 | 72 | 108 | 108 |
| 50 (test 180질의) | 65–70 | 30 | 70 | 120 | 180 | 180 |

Replay를 제외하면 seed마다 같은 값이고, 같은 world 유형(early/late)의 에피소드는 9개 질의의 정오 패턴이 모두 같았다. 따라서 TimelineGen의 dev와 test는 서로 다른 두 에피소드를 반복한 것과 같고, dev와 test 수치가 같은 것도 이 때문이다. 질의 수를 표본 크기로 보고 신뢰구간이나 유의성을 계산하면 안 된다.

## 4. TimeConflict 질문 날짜 (`timeconflict_named_date.py`)

"In [Month] YYYY,"로 시작하는 before 질문에서 `valid_at`을 어댑터 기준일 대신 문장이 말한 기간의 첫날, 중간, 마지막 날로 바꿨다.

| 버전 | `valid_at` | 정답 | 보류 | after 기록 선택 |
|---|---|---:|---:|---:|
| Factual (951) | 어댑터 기준일 | 951 | 0 | 0 |
| | 기간 첫날 | 815 | 136 | 0 |
| | 기간 중간 | 806 | 129 | 16 |
| | 기간 마지막 날 | 750 | 154 | 47 |
| Fictional (950) | 어댑터 기준일 | 950 | 0 | 0 |
| | 기간 첫날 | 803 | 147 | 0 |
| | 기간 중간 | 805 | 132 | 13 |
| | 기간 마지막 날 | 755 | 159 | 36 |

Versioned RAG, Temporal Resolver, gate가 모든 칸에서 같은 수를 맞혔다. 구조화 E1은 유효기간을 읽는지 아닌지만 구별한다.

## 5. 코드에서 확인한 문제

1. **gate의 동점 처리** (`src/sook/models.py` `TemporalGate.select`): 특징이 같은 후보는 불투명한 `memory_id`의 문자열 순서로 결정된다. 기록 시각 특징이 없어 2절 unlinked에서 결과가 ID 생성 난수에 좌우된다.
2. **`scripts/evaluate_external.sh`의 인터프리터 대체 경로 누락**: `evaluate.sh`는 `.venv`가 없으면 `python3`를 쓰지만, `evaluate_external.sh`는 `./.venv/bin/python: not found`로 멈춘다.
3. **E3는 현재 모든 방법에서 E2와 같다**(문서에 명시). 질의 사이에 상태를 갖는 방법이 들어오기 전에는 별도 정보가 없다.
4. **`suppression_leakage`의 분모와 대상**: 억제 대상은 gold가 아닌 같은 주체의 공개 기록 전부이다(다른 관계, 조건부 기록 포함). 묵은 버전만 세는 지표가 아니다.
5. **paired SFT의 학습과 평가 구조가 같다**: 학습 쌍(E2·E4)은 dev/test의 같은 위치 질의와 같은 템플릿이다. 3절과 같은 이유로 1.7B 결과는 템플릿 재현으로 읽힐 수 있다. `paired_sft evaluate`는 `source == "timelinegen"`만 받으므로 2절 OOD 파일(`experiments/runs/audit/ood/*.jsonl`, source `ood`)로 평가하려면 이 검사를 넓혀야 한다.
6. **CPU에서 bf16 고정** (`run_experiment`): CPU 실행 시 dtype이 bfloat16으로 정해진다. bf16 연산을 지원하지 않는 CPU에서는 느리다. GPU 실행에는 영향이 없다.

## 재현

```sh
sh scripts/setup.sh
sh scripts/evaluate.sh
PYTHONPATH=src:. .venv/bin/python experiments/audit/gate_ablation.py
PYTHONPATH=src:. .venv/bin/python experiments/audit/ood_stress.py
PYTHONPATH=src:. .venv/bin/python experiments/audit/seed_sweep.py
sh scripts/fetch_external.sh --datasets timeconflict
.venv/bin/python scripts/prepare_data.py --datasets timeconflict
PYTHONPATH=src:. .venv/bin/python experiments/audit/timeconflict_named_date.py
```

paired SFT 파이프라인 점검은 `experiments/audit/tiny_qwen.py <폴더>`로 만든 모델을 `--model <폴더> --device cpu`로 지정해 [README](../README.md)의 학습·평가 명령을 그대로 실행한다.
