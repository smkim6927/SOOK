# 구현 계획: Temporal Latent Reasoning — 관문 G0–G5 (2026-12-08 밤 갱신)

> 이 절이 현재 계획이다. 근거: 12/8 A100 smoke와 그 분석([experiments/ctd/smoke-gpu-1208.md](../experiments/ctd/smoke-gpu-1208.md)), 통합 개발 지시문(리뷰 P0–P3). 아래 "CTD — 12/8 주제 수정"과 그 이전 절은 기록이다.

## 12/9 갱신 — 우선순위 1–4 구현(브랜치 `feature/priorities-1209`)과 확산 병행안
- [x] P1 LLM 조항 전사: `guided`(문구집 대응표 + 예시), `staged`(조항만 다시 묻는 2단계), `<mode>_retry`(오류 메시지로 한 번 재질의), `--reuse`, 오류 보고 `evaluation/jtd_errors.py`. 기존 프롬프트·캐시 키 불변(테스트로 고정)
- [x] P2 G3: `interaction_budget`(5종을 같은 매개변수 수로), `experiments/ctd/g3_budget.sh`(seed 911/777/42), `report --aggregate`(평균 ± 표준편차)
- [x] P3 G2: `sook.ctd.probe_time`(날짜 회귀·순서·사건 대 시행일, 해시·순열·파싱 대조, test_ood_time 외삽)
- [x] P4 G4: `calibration_targets`(version/decision/hybrid 분리), `evaluate run --recalibrate`, OOD 평균 ECE 표
- [ ] A100: `sh experiments/ctd/run_1209.sh` (errors → llm → g3 → probe → recalibrate)
- [x] **12/10 결정: 처음 문제(LLM의 시간 지식 붕괴와 정정 전파)로 재고정.** main = 작은 LM(Qwen3-1.7B) + v3 쌍 기저 + TwinPO + keep/revise 선택적 수정, ACL 2027. SlotDiff(`docs/34-diffusion-method.md`)는 main에서 내림. 현재 계획은 `docs/35-research-map.md`
- [ ] A100은 `STAGES="llm"`만 실행 (g3·probe·recalibrate는 새 GPU 시간 쓰지 않음)
- 근거 보고서: `reports/SOOK 이산 확산 방법 설계.md`, `reports/SOOK 공개 시간 데이터 감사.md`(G1 조건부 통과: known-at·정정 전파·증명 감독은 공개 데이터에 없음)

## 상태
- **G0 정확성 — 완료(이번 merge).** 미래 정보(가시 버전만으로 의존 계산, item 문장만 노출), 재개 시 고정 참조 보존, 유한 손실·gradient와 invalid 입력 집계, run 식별(설정·데이터·특징화·지표)과 encoder revision 고정. 감사 `sook.ctd.audit`, 테스트 `test_ctd_{leakage,resume,stability,identity}.py`. v2 결과는 수정 전후 비트 단위로 같다.
- **A100 smoke 해석:** 26 step 예산을 잰 수치였다(해시 인코더로 재현). 1,800 step에서 full 표현은 unary도 IID 0.92, attention(1.05M 매개변수) 0.95, 고차 0.92이며 OOD ops·arity에서 고차가 가장 낮다. 시간 특징 없는 표현은 0.22–0.27. LLM 추출은 조항·lenity 전사가 병목이고 실행기는 정상이다.
- **판단(리뷰 산출물 16):** 손으로 만든 후보 기준 특징이 있는 structured 트랙에서는 고차 상호작용의 이점이 없다. 기여의 중심을 자연어에서 시간 관계를 배우는 표현(G2)과 조합 일반화로 옮기고, 고차 상호작용은 예산을 맞춘 G3 비교에서 다시 본다. 이기지 못하면 음성 결과로 보고한다.

## 다음 관문 (merge 뒤 새 브랜치)

### A100 재실행 (12/9) — `sh experiments/ctd/smoke_gpu.sh`
- [ ] 전체 train × 12 epoch로 상호작용 5종·표현 4종, 누출 감사, LLM 응답 재채점(oracle-clause, 오류 분해)
- [ ] 결과로 G2·G3의 기준선 수치를 정한다

### G1 데이터 (12/9–12/12, 브랜치 `feature/sook-trd`)
- [ ] 공개 데이터 감사 `docs/temporal_dataset_audit.md`: TGQA, TG-LLM, MAVEN-ERE, MATRES, ProofWriter, TempReason(학습 후보), CoTempQA·TimeBench·TRAM·TEMPO(평가 전용). 공식 위치·라이선스·revision·스키마·split·중복·SOOK head와의 호환. 없는 라벨을 만들지 않는다(MATRES 순서 ≠ valid/known time).
- [ ] 호환되는 것만 어댑터(`benchmarks/adapters/`), 과제 마스크
- [ ] SOOK-TRD 스키마(`sook-trd-v1`, input / supervision / evaluation_metadata 분리, 문자 offset, 정밀도, 구간, 증거 집합, 대체 증명)와 생성기·검증기. JTD 생성기·해석기·검사기 재사용. T1–T7. T7에는 v2에 없던 "규칙이 읽는 늦은 사건·숨은 조항·늦은 정정"을 넣는다.
- [ ] smoke 데이터 → 스키마·참조·라벨·split 무결성·문장-기호 대응 검증

### G2 표현 (12/12–12/17)
- [ ] 설정 분리: input_track / representation / encoder_mode / pretrain_objective / preference_objective
- [ ] Track A strict text-only(gold 역할·날짜 차이·연산자·의존 없음, 후보도 gold 참조 없이), Track B raw metadata, Track C NL 추출, Track D structured(현재 모델) 유지
- [ ] A0 frozen → A1 projection → A2 contrastive → A3 multitask(grounding·역할·관계) → A4 LoRA → A5 + TPOUR. 추론기는 고정

### G3 추론 (12/17–12/22)
- [ ] 상호작용 예산 통제(같은 매개변수·계산 예산, 불가능하면 둘 다 보고), B0–B6(역할 인식·질의 조건 고차 포함)
- [ ] 국소 vs 전역 조합 선택: 국소 선택이 실패하는 사례가 있는지 먼저 확인한 뒤에만 구현
- [ ] extract-then-execute와 같은 후보 풀에서 비교

### G4 보정 (12/22–12/26)
- [ ] 목표 분리: 버전 할당 / 신경 답 / hybrid / 근거. C0 raw, C1 temperature, C2 logistic, C3 latent head. IID·OOD 전부, 임계값은 calibration·dev에서만

### G5 잠재 분석 (12/26–12/29)
- [ ] 통제 과제를 둔 탐침, 입력 수준 반사실과 잠재 개입 분리, 무작위 대조, 실제 배열 저장

### 동결·집필 (12/27–1/4)

## 위험
| 위험 | 영향 | 대응 |
|---|---|---|
| 텍스트 전용 표현이 손 특징에 크게 못 미침 | 높음 | 그 격차 자체를 결과로 보고하고, Track B·C로 어디서 잃는지 나눈다 |
| 공개 데이터 라이선스·스키마가 맞지 않음 | 중간 | 막히면 보고하고 대체하지 않는다. SOOK-TRD가 주 학습원 |
| attention 우위가 크기 때문일 수 있음 | 중간 | G3 예산 통제 비교 |

---

# 구현 계획: Compositional Temporal Dependency (CTD) — 2026-12-08 주제 수정

> 12/8 밤 위 "관문 G0–G5" 절로 대체된 기록이다(A100 smoke는 12/8 실행, 분석은 experiments/ctd/smoke-gpu-1208.md). 아래 "필드를 숨긴 시간 기억 평가…"(12/5–12/7)는 그 이전 방향이다.
> `ctd-eval`과 `feature/temporal-latent-reasoning`은 12/8 G0 검증 뒤 main에 머지했다. 평가 틀은 [docs/ctd_framework.md](../docs/ctd_framework.md)에 있다.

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

## 12/10 저녁: 진단과 학습으로 전환 (사용자 결정)

- 최초성은 주장하지 않는다. 추가 survey는 중단하고, Related Work를 쓸 때만 보완한다.
- RQ는 세 개다. RQ1 수정과 보존의 구분, RQ2 실패 위치, RQ3 학습 메커니즘이다. 자체 데이터의 구조적 OOD는 필수이고, 외부 일반화는 선택이다.
- 주 방법은 SIR(Selective Impact Revision)이다.
  - 구성: 영향 집합 감독(텍스트 + 헤드) + 세계별 DPO(revise) + 지름길 음성 DPO(preserve)
  - 모델: Qwen3-8B, 학습 seed 777(전 조건). 주 비교(sir, dpo, cad)만 seed 911 추가(12/11 결정)
  - 파라미터: 전 조건 LoRA, SIR은 r16 + 헤드, 비교군은 r17
  - 비교군: sft0, cad, cad+, dpo, twinpo, twinipo, grpo
  - ablation 4개
- 설계: `docs/37-sir-method.md`. 실행: `experiments/lm/run.sh` (브랜치 `feature/diagnose-and-train`).
- 진단: ExAnte, Belief-R(Retraction·AGM-Bench는 데이터 비공개라 대체), ALTER(hints, explicit, shuffled), AToKe 재분석, JTD solve(오라클 읽기), JTD 2×2(컷오프 × 정정).

- [x] `STAGES="data diag factorial atoke"`: 진단 결과 (12/11 W&B 확인)
- [x] 12/11 첫 학습이 `import torch._dynamo`에서 실패. 원인: `.venv-lm`이 PyPI 최신 torch(2.15, CUDA 13.2)를 받음. 해결: `scripts/setup_train_env.sh`가 `.venv-bench`의 torch·transformers 위에 peft·accelerate만 얹어 `.venv-lm`을 다시 만든다. run.sh train 단계에 GPU·import 사전 점검 추가
- [ ] A100: `sh scripts/setup_train_env.sh`
- [x] `STAGES="train eval report"`: 전 조건 seed 777 (12/13 완료). 결과와 가설 판정은 37번 8절: cad+가 최고, SIR은 시작점보다 낮음(H1·H2·H3 기각)
- [ ] 777 결과를 보고 `SEEDS=911 CONDS="sir dpo" SFT0=no`
- [ ] 결과로 37번 5절의 가설 판정, 논문 Method·Experiments 초안

## 12/13: CFR (확신도 보정 + 실패→성공 수리) 구현

- 설계: `docs/38-calibrated-failure-repair.md`. 3단계: CAD → 지도 단계(초안 + 확신도, 손상된 초안의 수리) → RLCR 단계.
- [x] `src/sook/lm/cfr.py`: 손상(자기 초안·지름길·상대 세계·마스크), 재검토 표시, 수리 프롬프트, 확신도 목표, RLCR 보상, 보정·수리 지표
- [x] `src/sook/lm/drafts.py`, `Generator.sample`: cad r17 자기 초안 K=4 (temperature 0.7)
- [x] `train.py`: conf, repair, cfr-sup, cfr-nopen, cfr-noown(2단계), cfr, rlcr-only(3단계)
- [x] `evaluate.py`: 선택적 수리 추론(τ=0.5, sweep 0.7·0.9), ECE·Brier·AURC, p·r·b·s, 편집률, CFR 표
- [x] run.sh: 2단계 전에 초안 자동 생성, 3단계 시작점 연결
- [ ] A100: `STAGES="train eval report" CONDS="conf repair cfr-sup cfr rlcr-only cfr-nopen cfr-noown" SFT0=no`
- [ ] 결과로 38번 5절 H7–H13 판정

## 12/14: 실험 계획 확정 (docs/40)

- 결정: 방법 논문, OpenRouter API 모델(학습 없음), Llama-3.1-8B-Instruct, guided는 부록, ablation 별도 계획
- [x] OpenRouter 백엔드 (`Generator(backend="openrouter")`, `--backend openrouter --api-extra`), run.sh `api` 단계, `scripts/api_cost.py`
- [x] 평가·진단 답을 256개마다 저장 (API 실패 시 손실 최소화)
- [ ] CFR seed 777 판정 → 40번 3절 개선안 하나 선택
- [ ] API 모델 선정·가격 확인 → `STAGES="api report"`
- [ ] Llama-3.1-8B-Instruct: HF 접근 승인 확인, base 진단 → cad, cad+, 최종 방법
- [ ] 새 f-test 생성 (생성기 seed 변경), 최종 평가 1회
- [ ] ablation A1–A5(진행 중), C1·C2, D1(생성기 표기 옵션 구현)
