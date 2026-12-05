# TimelineGen-NL: 필드 대신 공지 문장

구조화 TimelineGen에서는 효력일·종료일·조건·정정 링크가 필드로 주어져, Temporal Resolver가 정답의 정의가 된다. 학습 방법이 Resolver를 이길 수 없다. 게다가 다양화 train 420질의 중 정정 링크가 정답을 정하는 질의는 3개뿐이다(결정 요소 라벨, [프로토콜](../docs/protocol.md)). TimelineGen-NL은 같은 이야기의 각 기록을 공지 문장으로 바꾸고 필드를 숨긴다. 선택기는 기록 ID, 게시일, 문장만 본다. gold와 필드는 채점과 구조 오라클을 위해 파일에 남는다.

공지는 모든 필드를 말로 담는다. 효력일은 게시일 기준 상대 표현("in 5 days", "this Friday", "two weeks from now")이나 날짜로, 종료는 마지막 날로, 조건은 교대조로 적는다. 정정 대상은 그 공지의 게시일과 값으로 가리킨다("Correction to the notice of yesterday about Elm"). 문형집은 둘이다. `seen`은 train·dev와 test·heldout 원본에 쓰고, `unseen`은 test·heldout의 `-unseen` 사본에만 쓴다. 두 문형집은 템플릿도 날짜 형식도 공유하지 않는다. `narrate.parse`는 두 문형을 모두 읽고, 다섯 이야기 유형의 공지 6,560건을 필드 그대로 복원한다(테스트로 고정). 따라서 오답은 판독 실패에서만 나오고, 과제가 모호해서 틀리는 경우는 없다.

```sh
sh experiments/nl/run.sh cpu   # 데이터 생성, 공지 변환, 판독 기준선
sh experiments/nl/run.sh       # 이어서 Qwen3-1.7B: seen 문형 학습, seen/unseen 평가, seed 3개
```

## 판독 기준선 (2026-12-05, CPU)

| 판독기 | 입력 |
|---|---|
| `nl_rule_seen` | 학습 문형만 아는 규칙 리더 + Resolver. 읽지 못한 공지는 "게시일부터 유효, 종료·조건·정정 없음"으로 둔다 |
| `nl_recency` | 질의 대상의 공지 중 가장 늦게 게시된 것. 문장 속 날짜는 무시 |
| `nl_rule_full` | 모든 문형을 아는 리더. 문장만으로 정답이 정해짐을 보이는 확인용 |
| `temporal_resolver` | 숨긴 필드를 직접 읽는 구조 오라클 |

근거 ID 일치:

| 판독기 | test (140) | test-unseen | heldout (190) | heldout-unseen |
|---|---:|---:|---:|---:|
| `nl_rule_seen` | 140 | **57** | 190 | **91** |
| `nl_recency` | 29 | 29 | 54 | 54 |
| `nl_rule_full`, 구조 오라클 | 140 | 140 | 190 | 190 |

unseen 문형에서 `nl_rule_seen`의 세부 지표:

| split | 현재 | 과거 회상 | 정정 후(as-known) | 보류 | E2 | E4 | `link` 결정 |
|---|---:|---:|---:|---:|---:|---:|---:|
| test-unseen | 12/44 | 33/68 | 0/16 | 12/12 | 0/16 | 0/16 | 0/2 |
| heldout-unseen | 24/50 | 40/90 | 7/30 | 20/20 | 2/20 | 7/30 | 0/10 |

family 단위 비교(`evaluation/compare.py`)에서 `nl_rule_full`과 `nl_rule_seen`의 차이는 test-unseen에서 +0.583 [0.542, 0.628]이었다. 6개 family 모두 같은 방향이라 sign-flip p는 0.031이다. heldout-unseen에서는 +0.463 [0.315, 0.604]였고, 10개 family 모두 같은 방향이라 p는 0.002이다.

## 해석과 한계

- 학습 문형에 맞춘 규칙은 문형이 바뀌면 현재·과거 질의를 모두 놓치고, 짝 지표(E2, E4)는 0에 가깝다. 보류 질의는 "게시일부터 유효"라는 대체 규칙 덕에 맞는다.
- 이 결과는 학습이 필요하다는 증거가 아니다. 생성기를 뒤집는 완전 파서(`nl_rule_full`)는 항상 만점이다. 실제 경쟁자는 프롬프트 LLM 추출기 + Resolver이다. 이 비교와 종단 SFT는 HF 접근이 되는 환경에서 `run.sh`로 돌린다([계획](../tasks/plan.md) Task 8·9).
- 문형이 두 묶음뿐이고, 행사 날짜 연결, 서명본/초안 같은 권위 차이, 여러 기록에 흩어진 근거는 아직 없다. `experiment/public-time-evidence` 브랜치의 공개 공지 평가가 이 현상들을 다룬다. 통합 방식은 계획의 Task 6이다.
- test 6 family, heldout 10 family이다. 학습 방법끼리 비교하려면 생성기 v2에서 family와 `link` 결정 질의를 늘려야 한다(Task 5).
