# TimelineGen-NL: 필드 대신 공지 문장

구조화 TimelineGen에서는 효력일·종료일·조건·정정 링크가 필드로 주어진다. 그래서 Temporal Resolver가 곧 정답의 정의이고, 학습 방법이 Resolver를 이길 수 없다. TimelineGen-NL은 같은 이야기의 각 기록을 공지 문장으로 바꾸고 필드를 숨긴다. 선택기가 보는 것은 기록 ID, 게시일, 문장뿐이다. gold와 필드는 채점과 구조 오라클용으로 파일에 남긴다. `-nl` 데이터에서 필드를 읽는 방법(`versioned_rag`, `hard_forgetting`, `sook_gate`)은 runner가 실행을 거부한다. 구조 오라클인 `temporal_resolver`만 예외이다.

공지는 모든 필드를 말로 담는다.
- **효력일:** 게시일 기준 상대 표현("5 days from today", "this Friday", "two weeks from now") 또는 날짜.
- **종료:** 마지막 날.
- **조건:** 교대조.
- **정정 대상:** 그 공지의 게시일과 값("Correction to the notice of yesterday about Elm").

**문형집은 두 가지이다.**
- `seen`: train·dev에 쓰고, test·heldout 원본에도 쓴다.
- `unseen`: test·heldout의 `-unseen` 사본에만 쓴다.
- 두 문형집은 템플릿도 날짜 형식도 공유하지 않는다.

**`-discourse` 사본은 정정을 이전 공지에 기대어 적는다.**
- 값이 같은 정정은 시작일만 옮긴다("it now takes effect 8 days earlier", "the start is pushed back by 3 days"). 이 경우 효력일은 대상 공지의 효력일에 이동 일수를 더한 날이다.
- 값이 다른 정정은 바꾸는 값만 말한다("..., replacing the change to Aspen"). 이 경우 대상은 같은 대상·관계에서 그 값을 가진 가장 최근의 이전 공지이다.

생성할 때 `parse`와 `compose`로 모든 공지를 다시 읽는다. 필드와 링크가 그대로 복원되지 않으면 생성을 멈춘다. 테스트는 이야기 유형 5개, 20 family, 문형집 2개, 일반/discourse 2가지 조합의 공지 6천여 건을 확인한다. 따라서 오답은 판독 실패에서만 나오고, 과제가 모호해서 틀리는 경우는 없다.

```sh
sh experiments/nl/run.sh cpu   # 데이터, 판독기, 필드 정확도, 필드 오류 곡선 (약 10초)
sh experiments/nl/run.sh llm   # + 프롬프트 Qwen3 판독기 0-shot/4-shot (HF 필요)
sh experiments/nl/run.sh       # + discourse 공지로 학습한 종단 Qwen3-1.7B 선택기, seed 3개
```

## 판독기 (2026-12-05, CPU)

| 판독기 | 내용 |
|---|---|
| `nl_generic` | **규칙 기준선.** 생성기 템플릿을 모르는 일반 날짜 문법(TIMEX식, 게시일 기준 정규화)과 단서어("effective/from/as of", "through/until", "Correction/Update" 머리말)로 필드를 채운 뒤 Resolver를 돌린다 ([`baselines/generic_reader.py`](../baselines/generic_reader.py)) |
| `nl_rule_seen` | 바닥선. seen 템플릿만 읽고, 나머지 공지는 "게시일부터 유효, 종료·조건·정정 없음"으로 둔다 |
| `nl_recency` | 질의 대상에 대한 공지 중 가장 늦게 게시된 것. 문장 속 날짜는 무시한다 |
| `nl_rule_full` | 생성기를 뒤집는 완전 파서. 문장만으로 정답이 정해진다는 것을 확인하는 용도이며, 비교 대상이 아니다 |
| `temporal_resolver` | 숨긴 필드를 직접 읽는 구조 오라클 |

### 근거 ID 일치 (E2 / E4는 묶음 전체 정답)

| split | `nl_generic` | `nl_rule_seen` | `nl_recency` | 완전 파서·오라클 |
|---|---|---|---|---|
| test (140) | 140 · 16/16 · 16/16 | 140 | 29 | 140 |
| test-unseen | **140** · 16/16 · 16/16 | 57 · 0/16 · 0/16 | 29 | 140 |
| test-discourse | **96** · 4/16 · 8/16 | 140 | 23 | 140 |
| test-discourse-unseen | **96** · 4/16 · 8/16 | 53 · 0/16 · 0/16 | 23 | 140 |
| heldout (190) | 190 · 20/20 · 30/30 | 190 | 54 | 190 |
| heldout-unseen | **190** | 91 · 2/20 · 7/30 | 54 | 190 |
| heldout-discourse | **150** · 10/20 · 20/30 | 190 | 54 | 190 |
| heldout-discourse-unseen | **150** · 10/20 · 20/30 | 95 · 2/20 · 7/30 | 54 | 190 |

### 공지 단위 필드 정확도 (질의 대상의 공지만, `evaluation/fields.py`)

| split | 판독기 | 필드 완전 일치 | 효력일 | 정정 링크 재현율 |
|---|---|---:|---:|---:|
| test-unseen | `nl_generic` | 1.000 | 1.000 | 1.000 |
| test-unseen | `nl_rule_seen` | 0.158 | 0.171 | 0 |
| test-discourse(-unseen) | `nl_generic` | 0.789 | 0.855 | **0** |
| heldout-discourse(-unseen) | `nl_generic` | 0.889 | 0.889–0.900 | **0** |

family 단위 비교: 완전 파서와 `nl_generic`의 차이

| 데이터 | 단위 | 차이 [95% 구간] | sign-flip p |
|---|---|---|---|
| test-discourse-unseen | 질의 | +0.322 [0.294, 0.350] | 0.031 (6/6 family) |
| test-discourse-unseen | E2 묶음 | +0.833 | 0.031 |
| test-discourse-unseen | E4 짝 | +0.500 | 0.031 |
| heldout-discourse-unseen | 질의 | +0.167 [0.067, 0.267] | 0.063 |

heldout에서는 postpone 5개 family에서만 차이가 나고, unlinked family에는 정정이 없다.

## 필드 오류 곡선 (`evaluation/noise.py`, 구조화 test, 20 seed 평균)

판독기의 실수를 필드 오류로 직접 주입하고 저장소별 결과를 본다. gold는 그대로 둔다.

| 오류 | p | Resolver 근거 · E2 · E4 · 과억제 | Versioned RAG (p=0) | Hard forgetting (p=0) |
|---|---|---|---|---|
| 효력일 ±1–7일 | 0.05 | 0.982 · 0.969 · 0.959 · 0.016 | 0.729 · 0.250 · 0.875 · 0 | 0.357 · 0 · 0 · 0.250 |
| | 0.10 | 0.961 · 0.956 · **0.878** · 0.028 | | |
| | 0.40 | 0.880 · 0.803 · 0.709 · 0.134 | | |
| 정정 링크 누락 | 0.10 | 0.963 · 0.900 · 0.978 · 0 | | |
| | 0.40 | 0.891 · 0.694 · 0.963 · 0 | | |
| 마지막 날 누락 | 0.10 | 0.971 · 0.894 · 0.975 · 0.106 | | |
| | 0.40 | 0.901 · 0.566 · 0.897 · **0.434** | | |

링크를 모두 지우면 Resolver는 train 296/420, test 102/140, heldout 180/190이 된다.

## 해석

- **현재 NL 과제(일반·unseen)는 템플릿을 모르는 일반 판독기로 풀린다.** 따라서 "seen/unseen 문형 일반화"만으로는 학습이 필요하다는 주장을 세울 수 없다. 이는 적대적 검토의 지적이고 재현했다. 기존 표의 `nl_rule_seen`은 규칙 기준선이 아니라 바닥선이다.
- **discourse 정정은 게시일 기준 날짜 태거와 머리말 기반 링크로 풀리지 않는다.**
  - 정정 링크 재현율이 0이다.
  - E2는 4/16, E4는 8/16이다.
  - 이 실패가 보여 주는 것은 공지를 하나씩 따로 읽는 추출의 한계이다. 공지 사이의 참조를 저장소 맥락으로 풀어야 한다. 학습이 필요하다는 증거는 아니다. 현상을 아는 사람이 규칙 두 줄을 더하면 풀린다.
- **비파괴 저장소는 판독 오류에 강하다.**
  - 효력일 오류 40%에서도 E2가 0.80이다. 같은 지표가 Versioned RAG는 0.25, 파괴적 갱신은 0이다.
  - E4는 효력일 오류 약 10%에서 Versioned RAG 수준(0.875)으로 떨어진다.
  - 마지막 날을 놓치면 과억제가 파괴적 갱신(0.25)보다 커진다.
  - 그러므로 판독기의 목표치는 효력일 오류 10% 미만이고, 종료일 재현율이 우선이다.
- **남은 한계와 다음 단계:** [한계와 발전 방향](../docs/limitations.md), [계획](../tasks/plan.md).
