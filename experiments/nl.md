# TimelineGen-NL: 필드 대신 공지 문장

> **읽는 법 (2026-12-07).** 이 문서의 수치는 모두 합성 데이터 TimelineGen에서 나왔다. 생성기가 정답과 문장을 함께 만들므로, 이 수치는 도구와 지표가 의도대로 동작하는지 보는 통제 점검이다. 방법의 효과를 판단하는 근거가 아니다. 판단은 공개 벤치마크 결과([experiments/benchmarks.md](benchmarks.md))로 한다.

구조화 TimelineGen에서는 효력일·종료일·조건·정정 링크가 필드로 주어진다. 그래서 Temporal Resolver가 곧 정답의 정의이고, 학습 방법이 Resolver를 이길 수 없다. TimelineGen-NL은 같은 이야기의 각 기록을 공지 문장으로 바꾸고 필드를 숨긴다.

- **선택기가 보는 것:** 기록 ID, 게시일, 문장뿐이다.
- **파일에 남는 것:** gold와 필드. 채점과 구조 오라클용이다.
- **필드 읽기 차단:** `-nl` 데이터에서 필드를 읽는 방법(`versioned_rag`, `hard_forgetting`, `sook_gate`)은 runner가 실행을 거부한다. 구조 오라클인 `temporal_resolver`만 예외이다.

## 공지가 담는 것

| 필드 | 문장 예 |
|---|---|
| 효력일 | "5 days from today", "this Friday", "three days prior to publication", 날짜 |
| 마지막 날 | "through 14 March 2023", "until January 5 inclusive" |
| 조건 | "on night shifts", ", holiday shift only" |
| 정정 대상 | "Correction to the notice of yesterday about Elm: ..." |
| 상태 `status` | "Draft, not yet in force: ...", "Unsigned proposal: ..." |
| 사건 기준 `anchor` | "effective the day before the dock inspection" + 나중의 "Calendar: the dock inspection was 4 days before today." |

**문형집은 두 가지이다.**
- `seen`: train·dev에 쓰고, test·heldout 원본에도 쓴다.
- `unseen`: test·heldout의 `-unseen` 사본에만 쓴다.
- 두 문형집은 템플릿도 날짜 형식도 공유하지 않는다.

**`-discourse` 사본은 정정을 이전 공지에 기대어 적는다.**
- 값이 같은 정정은 시작일만 옮긴다("it now takes effect 8 days earlier"). 효력일은 대상 공지의 효력일에 이동 일수를 더한 날이다.
- 값이 다른 정정은 바꾸는 값만 말한다("..., replacing the change to Aspen"). 대상은 같은 대상·관계에서 그 값을 가진 가장 최근의 이전 공지이다.

**공개 공지 브랜치에서 옮긴 이야기 두 개는 짝 세계를 쓴다.** 두 세계는 날짜와 이름을 모두 공유하고 한 가지만 다르다. 같은 질의에 `contrast` 표시를 붙여, 두 세계 답을 한 단위로 채점한다(`compare.py --unit contrast`).
- `followup`: 같은 시작일의 나중 명령이 한 세계에서는 서명본, 다른 세계에서는 초안이다.
- `linked`: 시작일이 "검사 전날/다음 날"이고, 날짜는 나중의 일정 공지로만 정해진다. 그 공지가 나오기 전에는 명령이 알려져 있어도 효력을 가질 수 없다.

**생성 검사:** 생성할 때 `parse`와 `compose`로 모든 공지를 다시 읽는다. 필드·상태·사건 기준·링크가 그대로 나오지 않으면 생성을 멈춘다. 따라서 오답은 판독 실패에서만 나온다.

```sh
sh experiments/nl/run.sh cpu   # v2 데이터(150 + 20 family), 판독기, 필드 정확도, 필드 오류 곡선 (약 30초)
sh experiments/nl/run.sh gpu   # + Qwen3-1.7B/8B 프롬프트 판독기(0/4-shot), 종단 SFT 3 seed (A100 40GB)
```

결과 요약은 [results.md](nl/results.md)에 모인다.

## 판독기

| 판독기 | 내용 |
|---|---|
| `nl_generic` | **규칙 기준선.** 템플릿을 모르는 일반 날짜 문법(게시일 기준 정규화)과 단서어로 필드를 채우고 Resolver를 돌린다. 단서어는 "effective/from/as of", "through/until", 정정 머리말, 맨 앞의 "draft/unsigned" 절이다. 다른 공지에 있는 사건으로 날짜를 정하지는 않는다 ([`baselines/generic_reader.py`](../baselines/generic_reader.py)) |
| `nl_rule_seen` | 바닥선. seen 템플릿만 읽는다 |
| `nl_recency` | 질의 대상에 대한 가장 최근 공지 |
| `nl_rule_full` | 생성기를 뒤집는 완전 파서. 문장만으로 정답이 정해진다는 것을 확인하는 용도이며, 비교 대상이 아니다 |
| `llm_reader` | 프롬프트 Qwen3 판독기. 공지마다 필드 JSON을 쓰고, 사건 기준 시작일은 (사건, 일수)로 두었다가 일정 공지를 읽으면 날짜를 정한다 ([`baselines/llm_reader.py`](../baselines/llm_reader.py)). GPU 단계에서 돌린다 |
| `temporal_resolver` | 숨긴 필드를 직접 읽는 구조 오라클 |

## v2 결과 (2026-12-07, CPU)

데이터는 test 30 family(588질의)와 heldout 20 family(380질의)이다.

### 근거 ID 일치 · E2 · E4

E2는 현재 질의와 과거 회상 질의를 둘 다 맞힌 비율, E4는 같은 대상 날짜를 두 정보 마감에서 묻는 짝을 둘 다 맞힌 비율이다. 표의 방법은 모두 질의 사이에 상태가 없어 E3이 E2와 같다.

| split | `nl_generic` | `nl_rule_seen` (바닥선) | 완전 파서·오라클 |
|---|---|---|---|
| test | 0.990 · 1.000 · 0.917 | 1.000 | 1.000 |
| test-unseen | 0.990 · 1.000 · 0.917 | 0.483 · 0.19 · 0.17 | 1.000 |
| test-discourse-unseen | **0.752 · 0.444 · 0.583** | 0.485 | 1.000 |
| heldout-unseen | 1.000 | 0.532 | 1.000 |
| heldout-discourse-unseen | **0.789 · 0.500 · 0.667** | 0.526 | 1.000 |

- test의 `nl_generic` 오답 6개는 모두 `linked` 이야기에서 나온다. 일정 공지 뒤에도 명령의 시작일을 게시일로 둔다.
- `followup`의 초안은 일반 판독기도 맨 앞 "unsigned/draft" 절로 읽어 낸다.

### 공지 단위 필드 정확도 (질의 대상의 공지만)

| split | `nl_generic` 완전 일치 | 효력일 | 사건 기준 | 정정 링크 재현율 |
|---|---:|---:|---:|---:|
| test-unseen | 0.958 | 0.958 | 0.958 | 1.000 |
| test-discourse-unseen | 0.792 | 0.840 | 0.958 | 0 |

### family 단위 비교: 완전 파서와 `nl_generic`의 차이 (test-discourse-unseen, 30 family)

| 단위 | 차이 [95% 구간] | sign-flip p |
|---|---|---|
| 질의 | +0.217 [0.163, 0.270] | 1e-5 |
| E3 묶음 | +0.533 [0.367, 0.700] | 1e-5 |
| E4 짝 | +0.400 [0.333, 0.467] | 1e-5 |
| 짝 세계 (`linked`·`followup` 12 family) | +0.500 [0.250, 0.750] | 0.031 |

heldout-discourse-unseen의 질의 단위 차이는 +0.167 [0.100, 0.233]이고 p=0.002이다.

### 필드 오류 곡선 (`evaluation/noise.py`, 구조화 v2 test, 20 seed 평균)

**비교 기준 (오류 없음, p=0):**

| 방법 | 근거 | E2 | E4 | 과억제 |
|---|---|---|---|---|
| Versioned RAG | 0.796 | 0.444 | 0.944 | 0 |
| 파괴적 갱신 | 0.405 | 0 | 0.083 | 0.417 |

**Resolver (근거 · E2 · E4 · 과억제):**

| 오류 | p=0.10 | p=0.40 |
|---|---|---|
| 효력일 ±1–7일 | 0.966 · 0.941 · **0.930** · 0.040 | 0.863 · 0.774 · 0.719 · 0.140 |
| 정정 링크 누락 | 0.974 · 0.928 · 0.995 · 0 | 0.918 · 0.774 · 0.981 · 0 |
| 마지막 날 누락 | 0.982 · 0.934 · 0.982 · 0.066 | 0.928 · 0.704 · 0.936 · **0.296** |
| 초안을 서명본으로 | 0.996 · 0.989 · 0.989 · 0 | 0.987 · 0.965 · 0.965 · 0 |
| 사건 기준 무시 | 0.999 · 1.000 · 0.993 · 0 | 0.997 · 1.000 · 0.973 · 0 |

## 해석

- **일반 공지와 unseen 문형만으로는 학습이 필요하다는 주장을 세울 수 없다.** 템플릿을 모르는 판독기가 거의 다 푼다.
- **공지 간 참조는 공지 하나씩 읽는 판독기로 풀리지 않는다.** 정정의 상대 이동, 값으로만 가리킨 대체, 나중에 날짜가 정해지는 사건 기준 시작일이 여기에 든다. 30 family 모두에서 같은 방향의 차이가 났다. 다만 현상을 아는 사람의 규칙(완전 파서)은 푼다. 그래서 판독 난이도 주장은 실문장 세트와 LLM 판독기 결과로 해야 한다.
- **비파괴 저장소는 판독 오류에 강하다.**
  - 효력일 오류 40%에서도 E2가 0.774이다. Versioned RAG는 오류가 없어도 0.444이다.
  - E4는 효력일 오류 약 10%에서 Versioned RAG의 오류 없는 수준(0.944) 아래로 내려간다.
  - 마지막 날을 놓치면 과억제가 커진다.
  - 그래서 판독기의 목표는 효력일 오류 10% 미만, 종료일 재현율 우선이다.
- **v1(30 family) 결과는 같은 방향이었다.** test-discourse-unseen에서 `nl_generic`은 96/140이었다.
- **다음 단계:** [한계와 발전 방향](../docs/limitations.md), [계획](../tasks/plan.md).
