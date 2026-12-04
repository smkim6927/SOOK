# 점검 실행 기록 (2026-12-04)

CPU 4 vCPU(Intel Xeon, AMX-BF16 지원), GPU 없음, Python 3.11.18 환경에서 실행했다. 처음에는 huggingface.co가 막혀 있었으나 이후 Hugging Face 호스트를 허용해 Qwen3-1.7B와 HF 데이터 3종도 받았다. 스크립트는 `experiments/audit/`에 있고, 결과 JSON은 `experiments/runs/`에 저장된다(git 제외).

## 결과 요약

| 항목 | 결과 |
|---|---|
| 단위 테스트 | 25개 통과 (torch 2.15.0, transformers 4.56.2, peft 0.17.1) |
| starter 재현 (`sh scripts/evaluate.sh`) | [starter](starter.md) 표와 dev/test 모두 일치 |
| 외부 데이터 6종 수집·인덱싱 | 15개 파일 모두 lock 해시 일치. 행·질문 수가 [데이터 문서](../data/README.md)와 일치 |
| TimeConflict E1, LongMemEval-S BM25 | starter 수치와 일치 (987/987, Recall-any@5 372/419 등) |
| gate 특징 ablation | `withdrawn`과 `newer_effective_count`를 빼면 108 → 24/108 |
| 템플릿 밖 시간선 (OOD) | 수정 전 gate는 링크 없는 재공지에서 276/360. 동점 처리 수정 후 360/360 |
| seed·family 수 | Replay 외 모든 방법이 seed와 무관하게 동일. 같은 world 유형의 에피소드는 질의별 정오가 모두 같다 |
| TimeConflict 질문 날짜 | 문장이 말한 날짜를 쓰면 before 정확도 79–85%, 세 방법의 점수가 모든 조건에서 같다 |
| 원시 날짜·링크에서 학습한 gate | 10개 run 모두 TimelineGen test 108/108, OOD에서는 run마다 다르게 틀린다 |
| Qwen3-1.7B paired SFT (CPU) | test 근거 일치 원본 21 → SFT 58/108. OOD 결과는 7절 |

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

두 특징을 함께 빼면 gate는 Replay(40)와 Hard Forgetting(42)보다 낮아진다. 철회 여부를 `withdrawn`으로만 주고 효력일 비교는 철회를 반영하지 않은 개수로 바꿔도 만점이므로, gate가 학습한 것은 규칙 출력의 가중치이다. starter 문서가 밝힌 대로 현재 gate 결과는 학습된 시간 추론의 증거가 아니다. 원시 날짜와 링크에서 학습한 변형은 6절에 있다.

## 2. 템플릿 밖 시간선 (`ood_stress.py`)

TimelineGen은 모든 family에서 기록과 질의를 같은 상대 날짜에 둔다. 아래 다섯 시나리오는 gold ID를 시나리오마다 직접 작성했고, gate는 원래 TimelineGen train(seed 911)으로 학습했다. 시나리오마다 30 family × 정정 조건 2개 = 60 에피소드이다. 수치는 근거 ID 일치이다.

| 방법 | jitter (540) | chain (840) | postpone (660) | unlinked (360) | distractors (540) |
|---|---:|---:|---:|---:|---:|
| Replay | 209 | 321 | 297 | 60 | 206 |
| Append-only | 104 | 256 | 135 | 240 | 97 |
| Hard Forgetting | 210 | 361 | 240 | 300 | 210 |
| Versioned RAG | 360 | 572 | 600 | 360 | 360 |
| Temporal Resolver | 540 | 840 | 660 | 360 | 540 |
| SOOK CPU gate (수정 전) | 540 | 840 | 660 | **276** | 540 |
| SOOK CPU gate (동점 처리 수정 후) | 540 | 840 | 660 | 360 | 540 |
| Oracle | 540 | 840 | 660 | 360 | 540 |

- **jitter**: 같은 이야기를 무작위 간격, 처음 보는 조건명(weekend, holiday)과 관계명으로 만든다.
- **chain**: 첫 정정을 다시 철회하는 두 번째 정정을 추가한다.
- **postpone**: 정정이 효력일을 뒤로 미룬다. 원 효력일과 새 효력일 사이를 묻는 쌍에서 Versioned RAG는 답 값도 틀린다(답 일치 600/660). 원래 템플릿에서는 옛 공지와 정정의 값이 같아 이 오류가 답 값에 드러나지 않았다.
- **unlinked**: 같은 효력일에 대해 나중에 도착한 공지가 `supersedes` 링크 없이 다른 값을 준다. 나중에 기록된 주장이 우선한다는 Resolver의 기록 시각 순서를 gold로 썼다.
- **distractors**: 같은 주체의 다른 관계, 다른 주체의 같은 관계 기록 8개를 추가한다.

수정 전 gate가 unlinked에서 틀린 84건은 두 공지의 특징과 확률(0.9449)이 같아 `TemporalGate.select`의 `max((score, memory_id))`가 ID 문자열이 큰 쪽을 고른 경우이다. 정정 질의 기준으로 gold의 ID가 더 큰 32개 family는 32/32, 작은 28개 family는 0/28이었다. TimelineGen train 324질의에는 효력일이 같은 적격 기록 쌍이 한 번도 없어서, 기록 시각 특징을 추가해도 가중치가 0에 머문다. 그래서 특징 대신 동점 처리를 바꿨다. 점수가 같으면 나중에 기록된 기록을 고르고, 그래도 값이 다른 후보가 남으면 보류한다(`tests/test_temporal.py`의 `test_gate_ties_follow_record_time_not_identifiers`). starter, TimeConflict, 다른 네 시나리오의 결과는 수정 후에도 같다.

## 3. seed와 family 수 (`seed_sweep.py`)

seed 911, 777, 1, 2, 3, 42, 2024와 family 30·50에서 test 근거 일치를 셌다.

| family | Replay | Append-only | Hard Forgetting | Versioned RAG | Resolver | gate |
|---:|---|---:|---:|---:|---:|---:|
| 30 (test 108질의) | 40–42 | 18 | 42 | 72 | 108 | 108 |
| 50 (test 180질의) | 65–70 | 30 | 70 | 120 | 180 | 180 |

Replay를 제외하면 seed마다 같은 값이고, 같은 world 유형(early/late)의 에피소드는 9개 질의의 정오 패턴이 모두 같았다. 따라서 규칙 기반 방법에게 TimelineGen의 dev와 test는 서로 다른 두 에피소드를 반복한 것과 같고, dev와 test 수치가 같은 것도 이 때문이다. 질의 수를 표본 크기로 보고 신뢰구간이나 유의성을 계산하면 안 된다. Qwen처럼 날짜·장소 문자열을 읽는 모델은 에피소드마다 입력이 달라 dev와 test 값이 다르다(7절).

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

## 5. 외부 데이터 재현

`fetch_external.py`로 받은 15개 파일이 모두 lock의 크기·SHA-256과 일치했다. `prepare_data.py`의 결과도 [데이터 문서](../data/README.md)와 같다. TimeConflict는 버전별 987 에피소드 1,974질의(제외 13건), MemConflict는 30행 3,750질문, MINTEval은 595행 15,631질문, LongMemEval-S는 500질문, AToKe는 26,458행 63,745질문, MemoryAgentBench는 146행 3,671질문(Conflict Resolution 8행 800질문)이다. `evaluate_external.sh`의 LongMemEval-S BM25는 Recall-any@1 296/419, Recall-any@5 372/419, Recall-all@5 311/419, Recall-any@10 388/419로 starter와 같다.

## 6. 원시 날짜·링크에서 학습한 gate (`relational_gate.py`)

Resolver 규칙을 계산한 특징 없이, 후보 a의 키·조건·유효기간 사실과 다른 공개 기록 b와의 원시 관계만 입력으로 준다. 원시 관계는 효력일과 기록일 중 어느 쪽이 나중인지, 어느 쪽이 다른 쪽을 `supersedes`하는지, 조건이 같은지, 그리고 b 자신의 키·조건·유효기간 사실이다. 쌍 인코더(MLP)를 b에 대해 sum·max로 모으고, 학습되는 보류 점수와 경쟁시킨다. TimelineGen train만으로 학습하고 seed 5개씩 돌렸다. "+ 철회 표시"는 a를 철회한 공개 기록이 있는지를 a의 특징에 직접 더한 변형이다.

| 변형 | TimelineGen test (108) | jitter (540) | chain (840) | postpone (660) | unlinked (360) | distractors (540) |
|---|---:|---:|---:|---:|---:|---:|
| 원시 관계만, 최소–최대 (평균) | 108–108 | 540–540 | 831–840 (837.0) | 624–645 (634.4) | 180–360 (315.6) | 410–539 (487.2) |
| + 철회 표시, 최소–최대 (평균) | 108–108 | 536–540 (539.2) | 835–840 (839.0) | 605–655 (633.0) | 195–360 (327.0) | 431–493 (454.8) |
| Temporal Resolver | 108 | 540 | 840 | 660 | 360 | 540 |

10개 run 모두 TimelineGen test를 다 맞혔으나 OOD에서는 run마다 다른 곳에서 틀렸다. postpone에서는 매번 5–55개, distractors에서는 1–130개를 틀렸고, 학습에 같은 효력일의 경쟁 기록이 없는 unlinked는 두 run에서 절반 가까이 틀렸다. TimelineGen test만으로는 규칙을 학습한 모델과 템플릿에 맞춘 모델을 구별할 수 없다. 학습된 선택기를 비교하려면 템플릿 밖 평가가 필요하다.

## 7. Qwen3-1.7B paired SFT (`run_qwen.sh`)

[paired SFT 문서](paired-sft.md)의 명령을 CPU에서 그대로 실행했다. 72 step 학습에 6분 22초, 질의당 추론에 약 1.3초가 걸렸다. dev/test 결과와 질의 위치별 분석은 paired SFT 문서에 있다.

| 모델 | dev (108) | test (108) |
|---|---:|---:|
| Qwen3-1.7B 원본 | 17 | 21 |
| paired SFT | 52 | 58 |
| Versioned RAG / Temporal Resolver | 72 / 108 | 72 / 108 |

템플릿 밖 시간선은 시나리오마다 10 family(20 에피소드)를 `--eval-families 10`으로 골라 원본과 SFT 모델에 같은 표본을 썼다. 같은 표본에서의 Temporal Resolver 점수를 함께 적는다.

| 시나리오 (질의) | 원본 근거 일치 | SFT 근거 일치 | SFT E2 | SFT E4 | SFT 억제 대상 선택 ↓ | 원본 → SFT 보류 | Versioned RAG | Resolver |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TimelineGen test (108) | 21 | 58 | 8/12 | 6/12 | 46 | 3/12 → 0/12 | 72 | 108 |
| jitter (180) | 37 | 83 | 4/20 | 6/20 | 90 | 1/20 → 0/20 | 120 | 180 |
| chain (280) | 49 | 107 | 7/40 | 7/40 | 156 | 5/20 → 0/20 | 190 | 280 |
| postpone (220) | 60 | 95 | 7/20 | 4/40 | 115 | 6/20 → 0/20 | 200 | 220 |
| unlinked (120) | 35 | 36 | 3/20 | 1/20 | 83 | 11/20 → 0/20 | 120 | 120 |
| distractors (180) | 20 | 49 | 0/20 | 2/20 | 114 | 0/20 → 0/20 | 120 | 180 |

SFT는 unlinked를 제외한 모든 시나리오에서 원본보다 높지만 Versioned RAG보다 낮다. 학습한 두 쌍의 정확도는 템플릿을 벗어나면 크게 떨어진다. E2는 TimelineGen test에서 8/12였으나 날짜 간격만 바꾼 jitter에서 4/20, 방해 기록을 더한 distractors에서 0/20이었다. E4도 test 6/12에서 jitter 6/20, postpone 4/40으로 낮아졌다. 1 epoch 72쌍 학습의 개선은 대부분 학습 템플릿의 날짜 배치에 대한 것이다. unlinked에서 원본은 보류 질의 11/20을 맞혔으나 SFT 후에는 0/20이 되었다.

## 8. 코드에서 확인한 문제와 조치

1. **gate의 동점 처리** (`src/sook/models.py` `TemporalGate.select`): 특징이 같은 후보를 불투명한 `memory_id`의 문자열 순서로 골랐다. **수정함**(2절).
2. **`scripts/evaluate_external.sh`의 인터프리터 대체 경로 누락**: `.venv`가 없으면 `./.venv/bin/python: not found`로 멈췄다. `evaluate.sh`와 같이 `python3`로 대체하도록 **수정함**.
3. **paired SFT 평가 대상 제한**: `paired_sft evaluate`가 TimelineGen dev/test만 받아 OOD 파일을 평가할 수 없었다. train이 아닌 모든 held-out split을 받도록 **수정함**. train 데이터는 여전히 거부한다(`tests/test_paired_sft.py`).
4. **E3는 현재 모든 방법에서 E2와 같다**(문서에 명시). Qwen 두 모델도 같았다. 질의 사이에 상태를 갖는 방법이 들어오기 전에는 별도 정보가 없다.
5. **`suppression_leakage`의 대상**: 억제 대상은 gold가 아닌 같은 주체의 공개 기록 전부이다(다른 관계, 조건부 기록 포함). 묵은 버전만 세는 지표가 아니다.
6. **paired SFT 학습 쌍에 보류 정답이 없다**: 학습 후 보류 질의 정답이 test 3/12에서 0/12로 떨어졌다. 보류·조건부 질의를 학습 쌍에 넣을지 정해야 한다.
7. **CPU에서는 다른 프로세스와 코어를 나누면 크게 느려진다**: 4 vCPU에서 다른 프로세스가 코어 하나를 쓰는 동안 4스레드 bf16 추론은 질의당 11초였고, 단독 실행 시 0.76–1.3초였다. 행렬곱 하나가 2스레드 11.5ms에서 4스레드 178ms로 느려졌다. CPU 실행 중에는 다른 계산을 함께 돌리지 않는다.

## 재현

```sh
sh scripts/setup.sh
.venv/bin/python -m pip install -e '.[sft]'
sh scripts/fetch_external.sh
.venv/bin/python scripts/prepare_data.py
sh scripts/evaluate.sh
sh scripts/evaluate_external.sh
PYTHONPATH=src:. .venv/bin/python experiments/audit/gate_ablation.py
PYTHONPATH=src:. .venv/bin/python experiments/audit/ood_stress.py
PYTHONPATH=src:. .venv/bin/python experiments/audit/seed_sweep.py
PYTHONPATH=src:. .venv/bin/python experiments/audit/timeconflict_named_date.py
PYTHONPATH=src:. .venv/bin/python experiments/audit/relational_gate.py
sh experiments/audit/run_qwen.sh 10
```

Hugging Face 파일은 `us.aws.cdn.hf.co`로 리다이렉트된다. 네트워크 허용 목록이 있는 환경에서는 이 호스트도 열어야 한다. 이 환경에서는 Xet 전송이 멈춰 `HF_HUB_DISABLE_XET=1`로 모델을 받았다. paired SFT 파이프라인만 점검할 때는 `experiments/audit/tiny_qwen.py <폴더>`로 만든 모델을 `--model <폴더> --device cpu`로 지정한다.
