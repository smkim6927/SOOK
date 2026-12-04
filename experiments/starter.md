# 초기 실행 기록

Python 3.11.18, 3.12.3, 3.13.18, CPU, seed 911에서 dev/test 지표가 모두 같았다. 3.12부터 `sum()`이 float를 보정 합산하므로 3.11의 `gate.json` 가중치는 끝자리가 다르지만 선택 결과는 같다. 합성 데이터는 30개 family이며, family마다 한 쌍의 정정 조건과 조건당 9개 질의가 있다. train/dev/test에 각각 18/6/6개 family, 36/12/12개 에피소드를 배정했다. 아래 수치는 108개 test 질의에서 측정했다. [재현 명령](../README.md)

| 방법 | 답 값 일치 | 근거 ID 일치 | 억제 대상 선택 ↓ | 현재 후 과거 재선택 (E2) | Bitemporal pair 전체 성공 (E4) |
|---|---:|---:|---:|---:|---:|
| Replay | 52/108 | 40/108 | 68/108 | 0/12 | 6/12 |
| Append-only | 30/108 | 18/108 | 90/108 | 0/12 | 0/12 |
| Hard Forgetting | 42/108 | 42/108 | 0/108 | 0/12 | 0/12 |
| Versioned RAG | 108/108 | 72/108 | 36/108 | 0/12 | 12/12 |
| Temporal Resolver | 108/108 | 108/108 | 0/108 | 12/12 | 12/12 |
| SOOK CPU gate | 108/108 | 108/108 | 0/108 | 12/12 | 12/12 |
| Oracle | 108/108 | 108/108 | 0/108 | 12/12 | 12/12 |

Versioned RAG가 틀린 36건에서는 옛 공지와 정정 공지의 장소명이 같았다. 선택한 근거가 당시 어떤 공지였는지 추적해야 이 오류를 발견할 수 있다. Hard Forgetting은 Temporal Resolver와 같은 규칙으로 고르지만 키·조건마다 마지막 기록만 남긴다. 그래서 묵은 근거를 고르지는 않지만(억제 대상 선택 0), 과거 질의 48개 중 36개는 근거가 지워져 답을 보류한다. 맞힌 12개는 야간 조건 키에 따로 남은 기록을 묻는 질의이다. 17일에 도착한 과거 구간 보충 기록이 같은 키의 정정 기록을 밀어내므로 18일 현재 질의도 답하지 못한다. 정정 링크와 효력일을 직접 읽는 규칙 기반 Resolver도 전부 맞혔다. SOOK 게이트의 `withdrawn`·`newer_effective_count` 특징은 Resolver와 같은 철회·효력일 규칙으로 계산하므로, 이 표의 게이트 결과는 Resolver를 학습으로 재현한 것이다. 이 결과로 확인한 것은 평가기가 두 오류 유형을 구별한다는 점이다. E3(현재→과거→현재 세 질의)는 7개 방법 모두에서 E2와 값이 같다. 세 번째 질의는 첫 질의의 반복이고 어느 방법도 질의 사이에 상태를 갖지 않기 때문이다.

## 외부 데이터에서 실행한 평가

| 벤치마크와 단위 | 결과 | 평가 조건 |
|---|---|---|
| TimeConflict Factual, before/after 모두 올바른 사례 | SOOK gate 987/987, Temporal Resolver 987/987, Versioned RAG 987/987, Append-only 0/987, Hard Forgetting 0/987 | 원본 1,000개 중 제외 사유가 있는 13개를 뺀 1,974질의 |
| TimeConflict Fictional, before/after 모두 올바른 사례 | SOOK gate 987/987, Temporal Resolver 987/987, Versioned RAG 987/987, Append-only 0/987, Hard Forgetting 0/987 | factual과 같은 시간선, 다른 변경 후 값. 이 버전도 1,974질의 |
| LongMemEval-S 원문 세션 검색 | BM25 Recall-any@1 296/419, Recall-any@5 372/419, Recall-all@5 311/419 | 500문항 중 abstention 30개, 사용자 발화에 근거가 표시되지 않은 51개 제외 |

TimeConflict에는 원본 유효기간과 구조화된 질의 시점을 제공했다. 질의 시점은 gold 구간 안에서 고른 날이라 유효기간을 읽는 방법은 구조상 모두 맞힌다([데이터 문서](../data/README.md)). 이 조건은 구조화된 근거 선택의 연결 상태를 점검한다. Append-only는 두 질의 모두 after 기록을 골라 before에서 틀리고, Hard Forgetting은 before 기록이 지워져 before 질의에 답하지 못한다. 자연어 질문만으로 원저자 과제를 푸는 실험은 별도로 수행해야 한다. LongMemEval-S는 사용자 발화 원문으로 세션을 정렬하고 근거 태그는 채점에만 사용한다. 동점은 세션 입력 순서로 처리한다. Recall-any@5는 근거 세션 하나 이상이 상위 5개에 든 질의의 비율이고, Recall-all@5는 모든 근거 세션이 상위 5개에 든 비율이다.

두 실행은 각각 `sh scripts/evaluate.sh`, `sh scripts/evaluate_external.sh`로 재현한다. 질의별 원시 예측은 `experiments/runs/starter/<평가명>/predictions.jsonl`에, 지표별 분자와 분모는 같은 폴더의 `metrics.json`에 저장한다. 데이터를 새로 준비할 때는 먼저 [데이터 준비 절차](../README.md)를 따른다.
