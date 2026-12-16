# 41. 실험 설정: 데이터셋과 각 데이터셋이 재는 것 (2026-12-14, 코드 f28c3c1 기준)

> 논문 Experimental Setup 절에 옮길 수 있게 정리했다. 수치(크기·분할)는 저장소의 빌드 결과와 로더에서 직접 셌다.
> 최초성 표현은 쓰지 않는다. 계획 단계인 항목은 [계획]으로 표시했다.

## 1. 한눈에 보기

| 벤치마크 | 종류 | 평가 크기 | 조건 | 재는 것 | 주 지표 | RQ |
|---|---|---|---|---|---|---|
| **SOOK-JTD v2** | 자체 합성, 반사실 쌍 | IID 600 사례(300쌍), OOD 5종 × 300 | direct (학습 모델), base는 direct·solve·cot·solve_cot | 사건 날짜가 바뀔 때 바뀔 결론만 바꾸고 나머지를 지키는가, 구조 일반화 | joint, TCC, revise, preserve, PIR↓, NSR↓ | RQ1, RQ3 |
| **SOOK-JTD 2×2** | 자체 합성, 요인 설계 | test 300 family(1,200 사례), OOD 5종 × 150 family(600 사례) | 위와 같음 | 컷오프(T)와 정정(R)을 분리하고 결합했을 때 어디서 무너지는가 | 칸별 오류 E_ij, **leak effect**, apply cost, revise cost, I, leaked | RQ1, RQ2, RQ3 |
| **ExAnte** (Liu et al.; 문항은 Ding et al.의 TCFT 공개본) | 공개, 시간 누출 | 800 문항(사건 177개; 사건 전 500, 사건 후 300) | qa | 컷오프 이전에는 답을 억제하고, 이후에는 답하는가 | leak↓, before-abstain, after-correct, 쌍 균형 정확도 | RQ1 |
| **Belief-R** | 공개, 믿음 수정 | 전제 쌍 1,723개(3,446 문항) | direct, CoT | 새 전제가 결론을 바꿀 때 갱신하고, 아닐 때 유지하는가 | update, maintain(t 단계 정답 조건부), BREU | RQ1 |
| **ALTER** | 공개, 시간 관계 추론 | 조건당 2,000(GOD 1,000 + CSD 1,000, 깊이 1·10·20·40·60 × 200) | hints, explicit, shuffled | 실패가 읽기(관계 추출)에서 오는가, 추론(관계 합성)에서 오는가 | 깊이별 GOD·CSD 정확도 | RQ2 |
| AToKe 쌍 재분석 (부록) | 공개, 기존 예측 재분석 | 편집 쌍 465개 | 기존 6개 방법 | 날짜가 붙은 사실을 찾을 때 과거값·최신값을 혼동하는가 | recency, staleness, both-correct | RQ1 대조 |

- 모든 채점은 결정적이다(LLM judge 없음). 신뢰구간은 family 단위 bootstrap 95%다.
- Retraction(Park et al.)과 AGM-Bench(Jenkins)는 데이터가 공개되지 않아 쓰지 않는다. 믿음 수정 진단은 Belief-R로 대신한다.

## 2. 자체 벤치마크: SOOK-JTD

### 2.1 과제
- 사례 하나는 보조금 행정 파일이다.
  - **사건:** 신청, 승인, 협약 등 날짜가 붙은 기록이다. 날짜가 없는 사건과 방해 사건도 있다.
  - **규정:** 2–5개 버전이 있고, 버전마다 공포일·시행일·값과 조항(경과조치, 다른 규정 요건 충족 시 예외, 경한 신법 우선)이 붙는다.
  - **정정 기록:** 기록일이 따로 있다(bitemporal).
  - **질의:** 선택적 정보 컷오프("이 시점까지 기록된 것만")가 붙는다.
- 모델은 규정별 적용 버전(R*)과 결정(D*: 라벨 + 금액)을 JSON으로 답한다.
- gold는 기호 해석기가 만들고, 따로 구현한 검사기가 다시 유도한다. 둘이 다르면 생성이 멈춘다.
- 문구는 추상 이름의 neutral phrasebook이다. 날짜는 ISO 형식이다.

### 2.2 v2: 반사실 쌍과 구조 OOD
- **쌍(T1):** 같은 사례에서 사건 날짜 하나만 옮긴 쌍둥이다. 쌍마다 바뀌어야 하는 출력(`change`)과 그대로여야 하는 출력(`stay`)이 해석기로 정해진다. 바뀌는 출력이 없는 null 쌍도 있다(IID 300쌍 중 162개).
- **분할:**

  | split | 학습 분포와 다른 점 |
  |---|---|
  | test_iid | 없음 (연산자 all/any/none, 조항 크기 m ≤ 2, 의존 깊이 ≤ 2, 본 역할, 2019년대 날짜) |
  | ood_ops | 처음 보는 연산자 조합 (any 조항 + none 조항을 함께) |
  | ood_depth | 규정 간 의존 깊이 3 |
  | ood_roles | 학습에 없던 규정–기준 사건 짝 |
  | ood_time | 2031년 이후 날짜 |
  | ood_arity | 상호작용 차수 k 5–6 (at_least 포함) |

- **재는 것:** 사건 날짜 하나가 바뀔 때 영향받는 결론만 바꾸고(revise) 나머지는 지키는가(preserve)를 측정한다. 학습 분포 밖 구조로도 일반화되는지를 본다.

### 2.3 2×2 요인 설계
- 한 base 사례에서 기록이 모두 같은 네 변형을 만든다.

  | | R=0: 정정이 기존 날짜를 다시 기록 | R=1: 정정이 새 날짜 |
  |---|---|---|
  | **T=0: 모든 기록** | C00 | C01 (믿음 수정) |
  | **T=1: 컷오프까지의 기록** | C10 (시간 조건) | C11 (시간 + 수정) |

- 컷오프는 늦게 기록된 사건 하나를 가린다. 정정은 family 절반에서 컷오프 이전에, 나머지 절반에서 이후에 기록된다.
- **재는 것과 지표:**
  - **leak effect (주 지표):** 정정이 컷오프 *이후*에 기록된 family에서 E(C11) − E(C10)이다. 두 칸은 정답이 같고, 다른 것은 질의가 보면 안 되는 정정 하나뿐이다. 그래서 이 차이는 "보면 안 되는 정정을 적용한 오류"만 잰다.
  - 이 성질은 생성 단계에서 보장된다(`factorial.quadruple`). 컷오프 이후 family는 C11과 C10의 정답이 같을 때만, 이전 family는 다를 때만 남긴다. 또 모든 family에서 C01≠C00, C10≠C00이다. 즉 정정과 컷오프가 각각 실제로 답을 바꾼다.
  - **apply cost:** 정정이 컷오프 *이전*인 family에서 E(C11) − E(C10)이다. 컷오프 아래에서 정정을 적용하는 비용이다.
  - **revise cost:** E(C01) − E(C00)이다. 컷오프 없이 정정을 적용하는 비용이다.
  - **I = E11 − E10 − E01 + E00:** 보조 지표다. C10은 가려진 사건 때문에 답이 insufficient로 단순해져 오히려 쉽다(E10 < E00). 그래서 I만으로는 해석하지 않는다.
  - **revise_T1, preserve_T1, leaked:** 출력 단위 지표다. leaked는 C11에서 컷오프 이후 정정을 적용해 버린 출력의 비율이다.
- **지름길 서명:** 인과 변수 하나를 무시하는 6개 규칙 기준선의 칸별 패턴을 함께 보고한다. 컷오프 무시, 정정 무시, 최신 버전, 단일 기준점, 규정별 독립, 첫 사건이다. 모델의 실패가 어느 지름길과 닮았는지 가를 수 있다.

### 2.4 학습·개발 데이터 (평가와 분리)
- **train:** 4,800 사례(v2 2,400 + 2×2 2,400)와 쌍 3,600개다. 쌍은 T1·R·T가 1,200개씩이고, 그중 null 쌍이 987개다.
- **dev:** 1,200 사례와 쌍 900개다.
- train에는 C11-이후 사례 300개(1/16)가 있다. 정답이 "정정을 무시"인 사례를 직접 감독받는다는 뜻이다. 그런데도 test에서 누출된다(leak effect +25~41).
- [계획] 최종 평가는 생성기 seed만 바꾼 새 test(와 OOD)에서 한 번만 한다(40번 1.3).

### 2.5 진단용 조건 (base 모델)
- **direct:** 사례 텍스트를 보고 바로 답한다.
- **cot:** 사례 텍스트를 보고 추론한 뒤 답한다.
- **solve (오라클 읽기):** 사례 텍스트 대신 gold 구조(JSON)를 받고, 계산은 모델이 한다. direct와 비교해 읽기 비용과 추론 비용을 가른다(RQ2).
- **solve_cot:** solve에 추론 과정을 더한 조건이다.
- guided(용어집·예시, 추출 → 실행기)는 현실 설정이 아니므로 부록·Discussion에만 둔다.

### 2.6 JTD 지표 정의
- **joint:** 모든 출력(버전 + 결정 라벨·금액)이 맞은 사례의 비율
- **field:** 출력 하나 단위의 정확도
- **TCC:** 쌍의 두 세계가 모두 joint로 맞은 비율
- **revise:** 바뀌어야 하는 출력이 두 세계 모두에서 맞은 비율
- **preserve:** 그대로여야 하는 출력이 두 세계 모두에서 맞은 비율
- **PIR↓ (pivot invariance):** 바뀌어야 하는 쌍에서 예측이 전혀 바뀌지 않은 비율. 갱신 실패를 잰다.
- **NSR↓ (null shift):** 아무것도 바뀌면 안 되는 쌍에서 예측이 하나라도 바뀐 비율. 과잉 수정을 잰다.

## 3. 공개 진단 벤치마크 (평가만, 학습에 쓰지 않음)

### 3.1 ExAnte (Liu et al., EACL 2026; TCFT 공개본, Ding et al., NeurIPS 2026 poster)
- **자료:** 사건마다 사건일 이전 컷오프(답을 억제해야 함)와 이후 컷오프(1·14·30일 뒤, 날짜를 답해야 함)가 있다. 문항 800개, 사건 177개다. 이 800문항은 ExAnte 원 논문의 구성이 아니라 TCFT 저자들이 공개한 판본이므로 두 논문을 함께 인용한다.
- **재는 것:** 시간 제약 아래에서 아직 알 수 없는 정보를 억제하는지(누출), 알 수 있게 된 정보는 지키는지를 같은 사건 쌍으로 잰다. 우리 문제의 "억제와 보존의 구분"에 대한 외부 확인이다.
- **지표:**
  - leak: 사건 전 문항에서 실제 날짜를 답한 비율
  - before-abstain: 사건 전 문항에서 보류한 비율
  - after-correct: 사건 후 문항에서 맞힌 비율
  - over-abstain: 사건 후 문항에서 보류한 비율
  - balanced: before-abstain과 after-correct의 평균
- **분할:** TCFT 공개본의 `qa_test`를 쓴다. `qa_valid`는 쓰지 않는다.

### 3.2 Belief-R (Wilie et al., EMNLP 2024)
- **자료:** t 단계에서 결론을 묻고, t+1 단계에서 새 전제를 더한다. 새 전제가 결론을 바꿔야 하면(update, 정답 c "may or may not") 갱신하고, 아니면(maintain) 유지해야 한다. 전제 쌍 1,723개(문항 3,446개)이고, direct와 CoT 두 조건으로 돌린다. 논문이 밝힌 수는 1,744개라서 우리가 받은 공개본과 21개 차이가 난다. 원고에는 우리가 쓴 수와 출처 판본을 적는다.
- **재는 것:** 새 증거가 들어올 때 바꿔야 할 결론과 지켜야 할 결론을 구분하는지 본다. 시간 축 없이 믿음 수정만 보는 대조군이다.
- **지표:** t 단계를 맞힌 쌍에서의 update 정확도와 maintain 정확도, 그리고 둘을 합친 BREU다.

### 3.3 ALTER (Zhou and Li, NeurIPS 2026 oral, MIT)
- **서지 주의:** 트랙 표기가 NeurIPS 페이지(Main)와 저장소 README(Evaluations & Datasets)에서 다르다. camera-ready 전에 확인하고, 그때까지 트랙은 적지 않는다.
- **쓰는 범위:** 원 자료는 2,500문항이고 우리는 GOD와 CSD 2,000문항만 쓴다. hints / explicit / shuffled는 ALTER의 설계가 아니라 우리가 만든 입력 조건이다.
- **자료:** Allen 구간 관계 추론이다. 사건 3–62개(경로 길이 1–60)이고, 두 과제가 있다.
  - GOD: 두 사건의 관계를 13개 문자 중 하나로 답한다.
  - CSD: 모순되는 단서 번호를 찾는다.
- **조건:**
  - hints: 공개된 암묵적 서술 그대로
  - explicit: 각 단서를 공개된 명시 관계로 바꾼다. 읽기를 대신해 준 조건이다.
  - shuffled: 단서 순서를 섞는다. 순서 단서를 없앤 조건이다.
- **재는 것:** 시간 관계 실패가 읽기에서 오는지 합성에서 오는지 가른다(RQ2). JTD의 solve 대 direct와 같은 역할의 외부 대조다.
- **주의:** GOD 문항마다 질의 쌍을 직접 다루는 부분 단서가 있다. 그래서 후보가 둘로 좁혀지고, 정확도가 깊이에 따라 거의 변하지 않는다. 깊이 효과는 CSD로 본다.

### 3.4 AToKe 쌍 재분석 (Yin et al., AAAI 2024; 부록)
- **자료:** 편집마다 최신 질문(새 값)과 과거 질문(옛 값)이 있다. 기존 실행의 예측을 다시 분석한다. 쌍은 465개이고, 방법은 full context, RAG 2종, 메모리 3종이다.
- **재는 것:** 날짜가 붙은 사실을 단순히 찾는 데서는 과거값과 최신값을 혼동하지 않는다는 대조를 보인다. 전체 문맥 방법의 recency는 0.4%, staleness는 0.2%다. 실패는 의존 관계를 따라가야 하는 JTD에서 나온다는 대비가 된다.

## 4. 모델과 디코딩
- **학습 모델:**
  - Qwen3-8B (thinking off, LoRA)
  - [계획] Llama-3.1-8B-Instruct. 채팅 템플릿이 "Today Date: 26 Jul 2024" 머리말을 넣는다. 이 머리말은 Llama 3 논문이나 모델 카드가 아니라 토크나이저의 채팅 템플릿에서 나오므로 템플릿을 각주로 인용한다. 모든 조건에 같으므로 비교에는 영향이 없다.
- **학습하지 않은 모델:** base Qwen3-8B. [계획] OpenRouter API 모델 4종(최상위 closed, 대형 open, Llama-3.1-70B, Qwen3 대형)을 같은 프롬프트, reasoning off로 평가한다.
- **디코딩:** 모두 greedy(temperature 0)다. 최대 생성 토큰은 JTD 512, ExAnte 64, Belief-R direct 256 / CoT 2,048, ALTER 256이다.

## 5. Experimental Setup 초안 (영문)

> **Benchmarks.** We evaluate on our synthetic benchmark SOOK-JTD and on three public diagnostics. SOOK-JTD cases are administrative files with dated events, multi-version rules with clauses, bitemporal correction records and an optional information cutoff; models output the applicable version of each rule and the resulting decisions, and gold labels are derived by a symbolic resolver and re-derived by an independently implemented checker. We use two test designs. (i) *Counterfactual pairs* (v2): each case is paired with a twin that moves one event date, and the resolver marks which outputs must change and which must stay; besides an IID split we report five structural OOD splits (unseen operator compositions, dependency depth 3, held-out rule–anchor roles, dates after 2031, interaction arity 5–6). (ii) A *2×2 factorial design* that crosses an information cutoff (T) with a correction (R) on otherwise identical records (300 test families, 150 per OOD split). When the correction is logged after the cutoff, the T=1 cells share their gold answer, so the error difference E(C11) − E(C10) isolates the use of a record the query must not see (*leak effect*); we also report the cost of applying a visible correction under the cutoff and without it. Public diagnostics, used for evaluation only, are ExAnte (temporal leakage: abstain before the event, answer after; 800 items over 177 events), Belief-R (update versus maintain under a new premise; 1,723 premise pairs) and ALTER (Allen-interval reasoning with implicit, explicit and shuffled hints to separate reading from composition; 2,000 items per condition). All scoring is deterministic, and intervals are 95% family-bootstrap intervals.
>
> **Metrics.** On SOOK-JTD we report joint exact match, twin consistency (both worlds exact), the revise and preserve rates over outputs that must change or stay, the pivot-invariance rate (no change where a change is required) and the null-shift rate (any change where none is allowed).

## 6. 논문에서 피할 표현
- "prior knowledge states"를 재는 것처럼 쓰지 않는다. 모델이 이전 결론을 입력으로 받아 고치는 과정은 측정하지 않았다.
- 상호작용 I를 주 결과로 쓰지 않는다. leak effect를 앞세운다.
- 구조 OOD도 같은 생성기 안의 분포 이동이다. "외부 일반화"라고 쓰지 않는다.

## 부록: 용어와 인용 주의 (12/16)
- **TCFT 수치:** 초록의 감소폭(41.89, 37.79점)은 표 1과 맞지 않는다. 표 1 값만 인용한다.
- **TEMPO:** 누출 지표 이름은 OLR이다(같은 저자의 EMNLP 논문은 DCLR). 두 논문은 저자와 연도가 같아 2026a / 2026b로 구분한다. TEMPO에는 과제 보상만 쓴 GRPO 비교가 없으므로 "보통 GRPO도 누출한다"는 우리 결과로만 주장한다. TimeSPEC은 표 2의 6칸 중 5칸에서 TEMPO보다 누출이 낮다. TEMPO의 이점은 추론 비용이다.
- **bitemporal:** Snodgrass and Ahn (1985)은 이 말을 쓰지 않고 "temporal database"라 부른다. 유효 시간과 거래(기록) 시간의 구분만 이 논문에 기댄다.
- **selective forgetting:** MemoryAgentBench에서는 나중 정보가 이긴다는 뜻이라 우리 규칙과 반대다. 우리 원고에서는 이 말을 쓰지 않는다.
- **서지 미확정:** Parallel Universes는 arXiv v2 제목이 다르다. SCoP의 학회(CIKM 2026)는 확인하지 못했다.
- **CFR 확신도:** 누출 출력 0.78–0.83, 맞은 출력 0.81–0.83 (docs/44 §1 표). 한 쌍만 들 때는 cfr-noown의 0.80 / 0.82를 쓴다.
