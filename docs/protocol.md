# 초기 실험 정의

## 입력과 정답

기억은 `subject, relation, value, text, valid_from, valid_until, recorded_at, supersedes, source_id`와 불투명한 `memory_id`를 갖는다. 조건부 예외에는 `condition`이 붙는다. `valid_at`은 질문이 가리키는 날짜이고(TimeConflict는 예외로, gold 구간에서 고른 기준일이다. [데이터 문서](../data/README.md) 참고) `known_at`은 사용 가능한 정보의 마감 날짜이다. 시간 해상도는 일(day)이다. 평가기는 관측 마감까지의 기록을 저장소에 추가한 뒤 같은 저장소로 다음 질의를 처리한다. 게이트에는 질의와 공개된 기록만 전달한다. gold ID, 억제 대상 목록, 실험 그룹은 채점에 사용한다.

TimelineGen에는 두 가지 생성 방식이 있다. 기본(고정 이야기)은 모든 family가 아래 사례를 같은 상대 날짜에 둔다. `--stories`를 주면 family마다 이야기 유형 하나와 날짜 간격, 관계명, 조건명을 새로 뽑고, 같은 관측 마감을 공유하는 질의 묶음의 순서도 섞는다. 유형은 `retro`(아래 사례), `chain`(첫 정정을 다시 철회), `distractors`(같은 주체의 다른 관계·다른 주체의 같은 관계 기록 8개 추가), `postpone`(정정이 효력일을 뒤로 미룸), `unlinked`(같은 효력일을 `supersedes` 링크 없이 다시 공지)이다. 유형은 split마다 고르게 배정하고, `--heldout-stories`로 지정한 유형은 별도 `heldout` split에만 넣는다. 이 방식의 에피소드에는 같은 관측 마감에서 대상 날짜만 바꾼 쌍(`valid_time_pair`)이 두 개 더 있다. 조건부 예외의 마지막 날과 그다음 날, 첫 기록 이전 날(보류)과 첫 기록의 날이다. [실행 결과](../experiments/stories.md)

두 날짜가 필요한 사례는 다음과 같다. 최초 공지는 변경 효력일을 12일로 잡았다. 16일에 도착한 정정이 효력일을 9일 또는 11일로 바꾼다. 10일의 지정 장소를 물으면, 15일까지 알던 정보로는 두 조건에서 모두 원래 장소가 정답이다. 16일까지 알게 된 정보를 쓰면 9일 조건에서만 답이 바뀐다. 정정 이전 기록은 그대로 보존한다.

| 실험 | 조작과 채점 단위 | 현재 실행 위치 |
|---|---|---|
| E1 Temporal Conflict | 동일 사건의 before/after에서 근거 ID를 각각 선택한다. pair 점수는 둘 다 맞은 사건 비율이다. | TimeConflict factual, fictional 각각. TimelineGen `--stories`의 대상 날짜 쌍도 같은 지표로 센다 |
| E2 Reversible Suppression | 현재 질의에서 적절한 근거를 선택한 후 과거 질의에서 묵은 근거를 되살렸는지 두 선택을 함께 확인한다. | TimelineGen |
| E3 Stateful Switching | 같은 마감 시각과 같은 저장소에서 현재 → 과거 → 현재 세 질의를 모두 맞힌 비율이다. 세 번째 질의는 첫 질의의 반복이므로, 질의 사이에 상태를 갖지 않는 방법에서는 E2와 값이 같다. | TimelineGen |
| E4 Bitemporal Reasoning | 대상 날짜를 고정하고 정보 마감만 바꾼 두 응답을 함께 채점한다. 정정 후 답이 바뀌는 쌍과 유지되는 쌍도 각각 집계한다. | TimelineGen |

## 게이트와 비교군

초기 SOOK는 질의·레코드의 키, 어휘 유사도, 유효기간, 조건 일치, 정정 관계와 상대적 효력일 순서를 입력으로 받는 작은 로지스틱 분류기이다. TimelineGen train의 질의–기억 쌍에 대해 이진 교차엔트로피 경사로 가중치를 학습한다. `g >= 0.5`인 후보를 `relevance + log(g)`로 정렬하고 후보가 없으면 판단을 보류한다. 점수가 같은 후보 중에서는 나중에 기록된 것을 고르고, 그래도 값이 다른 후보가 남으면 보류한다. 기록 ID 순서는 선택에 쓰지 않는다. 학습된 매개변수는 10개이다. 게이트는 질의마다 다시 계산하고 기록은 같은 저장소에 보존한다.

| 방법 | 선택 방식 |
|---|---|
| Replay | 관측한 전체 기록에서 키와 어휘의 관련도가 가장 높은 근거를 고른다. |
| Append-only | 모든 기록을 보존하고 같은 키·호환 조건에서 가장 최근에 도착한 기록을 고른다. |
| Hard Forgetting | 키·조건마다 새 기록이 오면 직전 기록을 버린다. 남은 기록에 Temporal Resolver와 같은 규칙을 쓰므로 Resolver와는 삭제 여부만 다르다. |
| Versioned RAG | 유효기간이 맞는 후보 중 더 구체적인 조건, 더 최근 효력일, 더 최근 기록 시각 순으로 선택한다. |
| Temporal Resolver | 같은 순위를 사용하면서 관측 마감까지 명시적으로 철회된 이전 버전을 후보에서 제외한다. |
| Oracle | gold ID를 그대로 반환해 지표와 데이터 계약을 검증한다. |

`answer_accuracy`는 답 값 또는 올바른 보류를, `evidence_accuracy`는 선택한 근거 ID 또는 올바른 보류를 센다. `suppression_leakage`는 공개된 경쟁 기록이 있는 질의 중 명시된 억제 대상 ID를 반환한 비율이다. 같은 값을 담은 잘못된 버전도 근거 오류에 해당한다. 적용할 쌍이 없는 지표는 분모 0과 `rate: null`로 표시한다. `factor:<라벨>`은 질의마다 정답을 정하는 규칙 요소별 정확도이다. 라벨은 관측 마감까지의 모든 기록으로 정한다. 유효기간 필터와 가장 늦은 기록 시각만으로 gold가 나오면 `valid_time`이다. 그렇지 않으면 Resolver에서 정정 링크(`link`), 조건 우선(`condition`), 효력일 순서(`effective_date`)를 하나씩 뺐을 때 답이 바뀌는 첫 요소를 라벨로 삼는다. 하나만 빼서는 바뀌지 않으면 `combined`이고, gold가 보류이면 `abstain`이다(`evaluation/factors.py`). 라벨은 구조화 규칙 기준이라 공지 판독기의 링크 누락은 `valid_time` 칸에 나타난다. 판독 오류는 공지 단위 필드 정확도(`evaluation/fields.py`)로 귀속한다. `over_suppression`은 전환 묶음에서 현재 질의는 맞고 과거 회상만 틀린 비율이다. 방법 비교는 family 단위로 한다(`evaluation/compare.py`; `--unit switch|pair|contrast`는 E3 묶음(상태 없는 방법에서는 E2와 같음)·E4 짝·짝 세계의 같은 질의를 전체 정답 단위로 센다). `mean_stored_records`는 질의 시점의 평균 보유 레코드 수이다. Qwen3 평가는 padding을 제외하고 모델에 입력된 토큰 수를 기록한다. 선택 시 마지막 위치에서 후보별 logit을 한 번 읽는다.

## Qwen3-1.7B paired SFT

각 TimelineGen train 에피소드의 질의를 학습 묶음으로 나누고, 한 묶음의 프롬프트를 한 optimizer step에서 처리한다. 정답 글자 한 토큰에 대한 전체 어휘 cross-entropy를 평균하며, 입력 사이에 별도의 contrastive loss는 사용하지 않는다. 기본값 `--train-probes all`은 에피소드의 모든 질의를 쓴다. 대상 날짜를 고정하고 정보 마감만 바꾸는 E4 쌍, E3 전환의 첫 현재 질문과 과거 질문(E2 쌍), 대상 날짜만 바꾸는 쌍은 한 묶음으로 두고 나머지 질의(보류, 조건부 예외, 복귀)는 하나씩 묶는다. E3의 세 번째 질문은 첫 질문과 입력이 같으므로 뺀다. 고정 이야기 train 36개 에피소드에서는 216묶음(288질의)이다. 첫 실행에 쓴 `--train-probes e2e4`는 E4 쌍과 E2 쌍만 학습한다(72쌍).

프롬프트에는 원 질문과 마감 시각까지 관측된 기록의 키·값·유효기간·게시일·조건·정정 링크가 들어간다. 불투명한 기록 ID를 정렬해 선택지 A–Y에 대응시키고 Z를 보류로 정의한다. 기록과 질의의 gold·억제 목록·세계 이름은 입력에서 제외한다. 원본 Qwen과 LoRA 모델 모두 동일한 프롬프트와 선택지 집합에서 다음 글자의 logit이 가장 큰 기록을 선택한다. 비교군과 같은 평가기가 근거 ID, 답 값 및 쌍 전체 성공을 집계한다.

기본 모델은 `Qwen/Qwen3-1.7B`의 고정 revision이다. Q·V projection에 rank 8 LoRA(α=16)를 적용하고 AdamW, 학습률 0.0002, seed 911, 1 epoch를 사용한다. 평가는 각 에피소드의 모든 질의를 사용한다. 고정 이야기에서는 독립 family 분할도 생성 템플릿을 공유하므로, 일반화는 `--stories` 데이터의 test와 heldout split에서 확인한다. [실행 상태](../experiments/paired-sft.md)

## 공지 문장 (TimelineGen-NL)

`benchmarks/timelinegen/narrate.py`는 기록을 공지 문장으로 바꾸고 구조화 필드를 숨긴다. 선택기는 기록 ID, 게시일, 문장만 받으며, `-nl` 데이터에서 필드를 읽는 방법은 runner가 거부한다(구조 오라클 `temporal_resolver` 제외). 문장에는 값, 게시일 기준 효력일, 마지막 날, 조건, 정정 대상이 모두 들어가고, 두 문형집(`seen`, `unseen`)은 서로 겹치지 않는다. `-discourse` 사본은 정정을 이전 공지에 기대어 적는다(시작일을 N일 옮기기, 바꾸는 값만 말하기). 기록의 `status`가 draft이면 저장은 하되 효력이 없고, `anchor`가 있으면 그 사건의 기록이 마감 전에 알려졌을 때만 시작일이 정해진다(`followup`, `linked` 이야기, 짝 세계는 `contrast` 단위). 생성할 때 모든 공지를 `parse`·`compose`로 다시 읽어 필드와 링크가 그대로 나오지 않으면 멈춘다. 규칙 기준선은 템플릿을 모르는 일반 판독기 `nl_generic`이고, 프롬프트 LLM 판독기는 `baselines/llm_reader.py`이다. `paired_sft`는 `-nl` 데이터에서 기록 표 대신 게시일과 문장, 그리고 Resolver 규칙 설명을 보여 주며, 학습과 평가는 같은 입력 형식이어야 한다. `evaluation/noise.py`는 구조화 기록에 판독 오류(효력일 이동, 링크·마지막 날 누락)를 주입해 저장소별 내성을 잰다. [실행 결과](../experiments/nl.md), [한계와 발전 방향](limitations.md)

## 공개 벤치마크 QA

방법의 효과는 공개 벤치마크로 판단한다. TimelineGen은 통제 점검용이다. `evaluation/bench_qa.py`는 MemConflict, LongMemEval-S, MemoryAgentBench Conflict Resolution, MINTEval, AToKe(문맥형으로 재구성)를 사례·날짜 붙은 문맥 항목·질문으로 읽는다(`benchmarks/qa.py`). 같은 LLM으로 `full`, `rag`, `mem_latest`, `mem_append`, `mem_bitemporal`을 비교한다. 기억 3종은 같은 사실 추출을 쓰고 저장 방식만 다르다. 채점은 결정론적이다(정규화 포함 일치, 완전 일치, 토큰 F1). LLM judge는 쓰지 않는다. 구간과 검정은 사례 단위로 한다. [실험 설계와 실행](../experiments/benchmarks.md)

## 후속 실험

이번 단계는 구조화된 시각·정정 링크가 주어졌을 때의 비교 기준을 마련한다. 자연어에서 효력일을 추출하는 모델, contrastive/switching loss, TransMem 서비스 비교, GRPO는 후속 실험이다. 고정 이야기 분할은 family를 격리하되 모든 split에서 같은 생성 템플릿을 사용한다. `--stories` 분할은 날짜 간격과 이야기 유형을 바꾸지만, 기록은 여전히 구조화된 필드로 주어진다. 자유로운 문장 해석은 별도 평가가 필요하다.
