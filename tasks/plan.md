# 구현 계획: Compositional Temporal Dependency (CTD) — 2026-12-08 주제 수정

> 이 절이 현재 계획이다. 아래 "필드를 숨긴 시간 기억 평가…"(12/5–12/7)는 이전 방향이며 기록으로 남긴다. 그 Phase 2–3의 미완료 작업은 CTD 관문 결과에 따라 다시 고른다.
> 브랜치 `ctd-eval`에서 진행하고, 결과를 본 뒤 main에 머지한다. 평가 틀은 [docs/ctd_framework.md](../docs/ctd_framework.md)에 있다.

## 개요
여러 사건 시점과 여러 규정 버전이 함께 작용할 때, 적용할 버전 조합과 판단을 정하는 문제를 다룬다. LLM judge와 사람 평가는 쓸 수 없어서 모든 지표가 결정론적이다.
- 공개 벤치마크: FiscalQA Pro, TEMPO, TGQA, CoTempQA로 개별 능력을 본다.
- SOOK-JTD (합성, 진단): 공동 적용과 정정 전파를 본다.
- SOOK-KR (실제 법령 버전, 규칙으로 정한 정답): 공동 적용과 정정 전파를 본다.

## 작업

### Phase 0 — 자원과 평가기 (12/7–12/9)
- [x] 결정론적 QA 채점, causal extraction, 설정 hash, 동일 예산 (`3991b01`)
- [x] 검색 지표와 기준선 실행기: BM25, BGE-M3, Qwen3-Embedding, 날짜 필터 (`3991b01`)
- [x] FiscalQA Pro (lock 고정), TEMPO 변환기, TGQA·CoTempQA 실행기 (`aff410e`)
- [ ] SOOK-KR v1: legalize-kr 조문 버전, T1–T4, BEIR 형식
- [ ] SOOK-JTD v1: L1–L6, 요인 sweep, held-out 조합, 지표, 규칙 기준선
- [ ] SOOK-JTD 차수 통제와 독립 검증 (브랜치 `jtd-interaction-order`): 복합 조항 fires/near miss 통제와 pivotal 확인, `first_event` 기준선, `scripts/validate_jtd.py` 실패 0
- [ ] SOOK-JTD LLM 실행기 `evaluation/jtd_llm.py` (direct, CoT, extract-then-execute의 추출 anchor / oracle anchor): 대역 생성기 테스트 완료, A100 실행 대기
- [x] SOOK-JTD v2 (`feature/temporal-latent-reasoning`): 연산자, neutral 문구집, OOD split 5종, calibration split, 검증 실패 0 (v1.1 바이트 동일)
- [x] CTD 신경 패키지 `src/sook/ctd` (입력/목표 분리, 두 트랙, 상호작용 5종, 보정, 탐침), 테스트 통과, CPU smoke
- [ ] A100 smoke (`experiments/ctd/smoke_gpu.sh`): Qwen3-Embedding-0.6B, LLM extract-then-execute, NL 트랙 평가
- [ ] A100 진단 (`STAGES=diagnostics`) → 독립·집합 모델이 진단 split에서 실패하는지 확인한 뒤에만 고차 모델 본 학습
- [ ] 평가 프로토콜 동결 (고차 상호작용·RLCR 학습 전)
- [ ] 공개 벤치마크·기준선 검증 보고서 (12/8)

### Phase 1 — 진단과 관문 G1 (12/9–12/12)
- [ ] A100: TEMPO, FiscalQA, SOOK-KR 검색형에서 BM25, BGE-M3, Qwen3-Emb 0.6B·4B를 날짜 필터 유무로 실행
- [ ] A100: Qwen3-8B로 TGQA, CoTempQA, SOOK-JTD, SOOK-KR을 직접 답변·CoT로 실행 (T0, T1)
- [ ] 기호 파이프라인 기준선: LLM 추출 → 규칙 Resolver (T3)
- [ ] 차수 k별 결합 정확도와 Π p_i 비교 → G1 판정

### Phase 2 — 방법 (G1 통과 시, 12/12–12/22)
- [ ] 시간 역할 인코더와 상호작용 변형(MLP, bilinear, attention, 저랭크 고차) — 매개변수 맞춤, 3 seed
- [ ] 공동 버전 손실 → 반사실 손실 → 보정 손실을 하나씩 추가
- [ ] G2 판정 (held-out 조합)

### Phase 3 — 외부 검증과 집필 (12/23–1/4)
- [ ] G3: FiscalQA, TEMPO, SOOK-KR, 가능하면 LexTemporis
- [ ] G4 (보정), ablation, 12/27 동결, ARR 익명 사본

## 위험
| 위험 | 영향 | 대응 |
|---|---|---|
| LexTemporis(2611.24055)가 (1)–(3)을 이미 다룸 | 높음 | 신규성은 (4) 정정 전파를 같은 사례에 묶는 것과 요인 분리 진단으로 좁힌다 |
| 날짜 필터·규칙이 대부분을 푼다(FiscalQA BM25+날짜 0.79) | 높음 | 학습 필요성은 기준 시점 결정, 공동 적용, 자연어 판독에서만 주장한다. G1이 실패하면 benchmark + analysis 논문으로 간다 |
| 고차 상호작용이 CP 분해(HOFM, TNTComplEx)와 같은 형태 | 중간 | 구조를 새롭다고 하지 않고, 경험적 발견으로만 주장한다 |
| 4주 일정 | 높음 | 데이터와 진단을 먼저 확보하고, 방법은 관문 뒤에 붙인다 |


---

# 구현 계획: 필드를 숨긴 시간 기억 평가와 판독 오류에 강한 이중 시간 기억 (2026-12-05 → 2027-01-04, 12-07 갱신)

**근거 문서**
- 문제 분석·문헌 조사 보고서 "SOOK 시간 기억 해결책 조사"(2026-12-05)
- 적대적 검토(2026-12-05, 아래 "검토 반영")
- [한계와 발전 방향](../docs/limitations.md)
- [NL 결과](../experiments/nl.md)

## 개요

구조화 필드가 주어지면 Temporal Resolver가 정답의 정의이다. 필드를 글 속에 숨겨도 생성기 문장이 단순하면 일반 판독기가 다시 만점을 낸다(검토 지적, 재현함). 그래서 주장은 두 갈래로 세운다.

1. **판독 오류 내성.** 같은 판독 오류가 있을 때 비파괴 이중 시간 저장 + 규칙 해소가 파괴적 갱신·검색·종단 학습보다 현재·과거·as-known을 함께 지키는지, 그리고 그러려면 판독기가 어느 정확도에 이르러야 하는지 본다.
2. **판독의 난이도.** 공지 간 참조와 실문장에서 일반 판독기·프롬프트 판독기·학습 판독기가 얼마나 차이 나는지 본다.

12/8에 프롬프트 판독기 결과로 어느 쪽에 무게를 둘지 정한다.

## 이미 된 것 (브랜치 `nl-notices`)

| 커밋 | 내용 |
|---|---|
| `f69e1f5` | 결정 요소 라벨 |
| `4fefc70` | TimelineGen-NL |
| `d14c4a0` | family 단위 비교 도구 |
| `95bd844` | Qwen 선택기의 공지 텍스트 모드 |
| 이번 커밋 | 아래 "검토 반영"의 수정과 추가 |

**이번 커밋의 수정과 추가**
- **수정:** 윤일 크래시, seen 비문, 링크 매칭(relation, 자기 자신 제외), `-nl`에서 필드 읽기 차단, `abstain` 라벨, 생성 시 전 공지 재판독 검사.
- **추가 (판독기·데이터)**
  - 일반 판독기 `nl_generic`. 이것이 규칙 기준선이다.
  - discourse 공지(시작일 이동, 값으로만 가리키는 대체).
  - 공지 단위 필드 정확도(`evaluation/fields.py`).
  - 필드 오류 곡선(`evaluation/noise.py`).
  - 프롬프트 LLM 판독기(`baselines/llm_reader.py`).
- **추가 (평가·프롬프트)**
  - 묶음 단위 비교(`compare.py --unit switch|pair`).
  - 과억제 지표.
  - 텍스트 프롬프트에 규칙(POLICY) 명시.

## 설계 결정

- **gold는 생성기가 정한다. 생성할 때 모든 공지를 다시 읽어 필드와 링크가 그대로 나오지 않으면 생성을 멈춘다.** 그래서 오답은 판독 실패에서만 나온다.
- **규칙 기준선은 `nl_generic`이다.** 게시일 기준 날짜 태거와 단서어, 머리말 링크로 이루어진다. `nl_rule_seen`은 바닥선이고, 완전 파서는 sanity check용이다.
- **1차 지표:** 공지 단위 필드 정확도와 링크 P/R, E2·E4 묶음 정답, 과억제, 결정 요소·현상별 정확도. 독립 단위는 family이다.
- **사용자 브랜치 `experiment/public-time-evidence` (12/7 통합 완료):**
  - 병합 후 현상을 TimelineGen 이야기 `followup`(초안/서명, `status`)과 `linked`(사건 기준일, `anchor`)로 옮겼다. 숫자 단어 상대일은 unseen 문형으로 옮겼다.
  - 짝 세계는 `contrast` 단위로 채점한다. 스냅샷 모듈은 은퇴했다.
- **스키마:** 이중 시간 축(유효·기록 시간)은 그대로 두고 `status`, `anchor`를 추가했다. `authority`는 다음 단계이다([한계와 발전 방향](../docs/limitations.md) 3절).
- **자원:** A100 40GB는 다른 SOOK 환경에서 12/7부터 쓸 수 있다. 이 세션 컨테이너에는 GPU가 없고 HF도 막혀 있다.

## 작업 목록 (상세는 [todo.md](todo.md))

### Phase 1 — CPU, 12/5–12/8
- [x] Task 1: 결정 요소 라벨
- [x] Task 2: TimelineGen-NL과 판독 기준선
- [x] Task 3: family 단위 비교 도구 (+ 묶음 단위)
- [x] Task 4: Qwen 선택기의 공지 텍스트 모드 (+ 규칙 명시)
- [x] Task 4b: 검토 반영 (일반 판독기, discourse, 필드 정확도, 오류 곡선, LLM 판독기)
- [x] Task 6: 사용자 브랜치 현상 통합 (`8768aae` 병합, `7777ed6` 이식)
- [x] Task 5 일부: v2 데이터 150 + 20 family (현상 할당량은 남음)

### Gate R1 (12/9): 공개 벤치마크로 판정
- [ ] A100 환경에서 `sh experiments/benchmarks/run.sh` 실행. 공개 벤치마크 5종에서 기억 저장 방식 5종을 비교한다(Qwen3-8B, 이어서 1.7B). `results-<model>.md`를 커밋하고, 예측 tar.gz는 대화로 받는다
- [ ] 미리 정한 가설 H1–H5([experiments/benchmarks.md](../experiments/benchmarks.md))로 판정한다. 합성 TimelineGen 결과는 통제 점검으로만 쓴다
- [ ] (보조) `sh experiments/nl/run.sh gpu`
- [ ] 아래 반증 기준으로 판정하고 사람이 검토

### Phase 2 — 12/8–12/16
- [ ] Task 5: 생성기 v2. family 확대, 현상 할당량, link 결정 질의 확대. 새 이야기 구조가 필요해 규모 L이다
- [ ] Task 8: discourse 학습 종단 SFT, 3 seed (`run.sh all`)
- [ ] Task 9: 학습 판독기 (LoRA로 필드 JSON 출력) vs 프롬프트 판독기, 같은 저장소
- [ ] Task 13: 실문장 바꿔쓰기 세트 (100–200공지, 표본 검수)
- [ ] Task 14: 판독 후보 k개와 불일치 시 보류 (한계 L3)
- [ ] Task 15: 권위(`authority`, `rumor` 이야기)와 철회(`status: withdrawn`)

### Phase 3 — 12/17–12/26
- [ ] Task 11 (축소): MemConflict static·conditional 소부분집합
- [ ] 헤드라인 표: 저장소 3종 × 판독기 3종, 오류 곡선, 결정 요소·현상별

### Phase 4 — 12/27–1/4
- [ ] 12/27 동결, 집필, ARR 익명 사본

### 잘라낸 작업
- Task 7(날짜 프로브)은 30분짜리로만 남긴다.
- Task 10(τ 보류)과 Task 12(GRPO)는 뺀다.
- 실데이터 150K–275K 토큰 대규모 실행도 뺀다.

## 반증 기준 (Gate R1, 12/8)

| 가설 | 접는 조건 |
|---|---|
| 공지 간 참조가 판독을 어렵게 한다 | 프롬프트 8B 4-shot이 discourse-unseen에서 필드 완전 일치 ≥ 0.95이고 E2/E4가 오라클의 2%p 이내이면 접는다. 그 경우 "판독 오류 내성 + 진단" 측정 논문으로 가고, 판독 난이도는 실문장 세트에서만 주장한다 |
| 학습 판독기가 프롬프트 판독기보다 격차를 줄인다 | family 단위 sign-flip p ≥ 0.05(≥ 10 family, 3 seed)이면 기각한다 |
| 비파괴 저장이 판독 오류에 강하다 | 같은 판독기에서 E2·E4가 파괴적 갱신·Versioned RAG보다 낮으면 기각한다. 현재 오류 주입 결과는 지지한다 |
| 생성기 v2가 지름길을 끊는다 | v2 test에서 두 줄 지름길 > 80% |

## 위험과 대응

| 위험 | 영향 | 대응 |
|---|---|---|
| 합성 현상도 결국 규칙으로 풀린다 | 높음 | 판독 난이도 주장은 실문장 세트로 하고, 합성은 통제 실험으로만 쓴다 |
| 프롬프트 판독기가 곧바로 만점 | 높음 | 주장 1(오류 내성·판독 목표치)로 무게를 옮긴다 |
| 사용자 브랜치와 중복 | 중간 | Task 6에서 통합한다. 결정 전에는 그 브랜치를 수정하지 않는다 |
| 이 환경은 HF 차단·GPU 없음 | 중간 | CPU 단계는 여기서, `llm`/`all` 단계는 HF 환경에서 돌린다 |
| family 수 부족 | 높음 | v2에서 test ≥ 30, heldout ≥ 20 family로 늘린다 |

## 열린 질문

- `experiment/public-time-evidence`를 main에 따로 병합할지, narrate로 통합할지.
- 실문장 세트를 바꿔 쓸 주체(LLM 또는 사람)와 검수 인원.
- A100 사용 가능일(8B 판독기).
