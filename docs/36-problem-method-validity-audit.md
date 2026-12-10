# 36. SOOK 문제·방법 타당성 감사 (2026-12-10)

> **범위.** 35번 연구 지도(처음 문제로 재고정)를 정답으로 가정하지 않고, 문제 정의 → 경험적 근거 → 연구 공백 → 제안 방법 → 검증 실험이 논리적으로 이어지는지 ACL 리뷰어 입장에서 감사했다.
> - 코드와 실험 결과는 바꾸지 않았고 GPU도 쓰지 않았다.
> - 측정은 CPU에서 v2 데이터와 결정론적 기준선으로만 했다. 스크립트는 저장소 밖 `/tmp/audit`에 두었고, 결과 수치는 이 문서에 옮겼다.
>
> **기준.** 저장소 `smkim6927/SOOK`, 브랜치 `feature/priorities-1209`, 커밋 `111aa42`. 데이터는 `data/processed/jtd-v2`(release 2.0, seed 911).
>
> **표기.** 모든 주요 판단에 다음 꼬리표를 붙였다.
> - [측정] 코드 또는 실제 결과로 확인
> - [문헌] 선행연구 원문으로 확인
> - [이론] 유도하거나 증명함
> - [가설] 실험으로 확인해야 함
> - [미확인] 근거나 접근 권한 부족
> - [반증] 현재 근거와 모순됨

---

## 1. Executive Summary

1. **"Temporal Knowledge Collapse"는 지금 근거로 쓰기에는 과한 이름이다.** [반증]
   - 지금 SOOK-JTD가 재는 것은 문맥 안에서의 복합 시간 추론 오류다. 파라미터 지식의 붕괴도, 저장된 기억 상태의 보존·재활성화도 아니다.
   - 공개 벤치마크 결과는 이 이름과 맞지 않는다. Qwen3-8B에 문맥 전체를 주면 AToKe(문맥형 재구성)에서 과거 질문 0.854, 갱신 질문 0.858로 최신값 쏠림이 거의 없다.
   - 쏠림이 크게 나타난 곳은 최신값만 남기는 기억 설계였다(`mem_latest`, 과거 질문 0.004). 이 결과는 구조상 예상된 것이다.
   - 문헌도 이 이름에 불리하다. [문헌-초록]
     - "Knowledge collapse"는 이미 다양성 감소를 뜻한다. Peterson 2024, Wright et al., ACL 2027 테마 제목이 모두 그 뜻으로 쓴다.
     - PTC는 "지식은 있는데 답이 틀린다"를 보였다.
     - DKI는 문맥 안 다중 갱신에서 **가장 이른 값**을 선호한다고 보고했다. 최신값 쏠림과 반대 방향이다.
     - 반대로 파라미터 편집에서는 최신 편집이 과거 값을 덮어쓰는 현상이 확인되어 있다(CHRONOEXPERT, Findings EMNLP 2026). 즉 "collapse"는 **파라미터 설정에서만** 근거가 있고, 그 설정은 CHRONOEXPERT가 이미 방법까지 내놓았다.
   - 따라서 문제는 "bitemporal 믿음 수정(as-of belief revision)"으로 좁혀 다시 정의하는 편이 정확하다. 2절과 4절에서 다룬다.
2. **C1("LLM의 실패는 계산이 아니라 읽기·연결에서 난다")은 지금 근거로 주장할 수 없다.** [반증]
   - 세 수치(0.05, 0.40, 0.975)는 같은 40건에서 나와서 서로 짝지어 비교할 수 있다. [측정]
   - 그러나 추출 후 실행 조건에서는 계산을 결정론적 실행기가 하므로, LLM의 계산 능력은 한 번도 측정되지 않았다.
   - direct 조건은 금액 산술까지 한꺼번에 요구한다.
   - 주장할 수 있는 범위는 "실행기를 붙인 파이프라인에서 조항 전사가 오류를 지배한다"(n=40)뿐이다.
3. **다섯 가지 실패 유형 중 어느 것도 LLM에서 직접 측정된 적이 없다.** [측정]
   - PIR·NSR은 결정론적 지름길 기준선에서만 계산했다. LLM 예측은 40건 smoke뿐이고 쌍 지표가 없다.
   - 유형 정의는 원인(입력 요인 누락)과 증상(과잉 수정)이 섞여 있다.
   - 지름길과 예측이 같다는 것은 행동 일치일 뿐, 그 지름길을 썼다는 증거가 아니다.
   - 다섯 유형 중 넷에는 이미 이름 붙은 선행연구가 있다. [문헌-초록]
     - ①②: ChronoScope "present-day drift"
     - ③: belief inertia
     - ④: AGM-Bench minimal-change 위반, Retraction 46.7%
     - ⑤: binding
   - 새로운 축은 **유효 시간과 기록 시간의 분리, 그리고 소급 정정**뿐이다(4.7).
4. **v2 데이터는 처음 문제의 핵심을 거의 시험하지 않는다.** [측정]
   - 관측 컷오프와 정정이 있는 사례는 전체의 16.7%(한 수준)뿐이다.
   - 컷오프를 무시하는 지름길(`as_of_now`)도 정확도 0.917이다.
   - twin 생성기는 정정 대상 사건과 컷오프를 넘는 이동을 일부러 피한다(`generator.counterfactual`, 607–632행).
   - 정답이 바뀌는지는 표면 특징(이동 크기, 역할)만으로 0.777까지 맞힐 수 있다. 다수 답 기준은 0.54다.
5. **TwinPO는 수학적으로 "문맥별 DPO 두 개의 margin을 더한 뒤 sigmoid 하나를 씌운 것"과 같다.** [이론]
   - 따라서 한 세계가 틀려도 다른 세계의 margin이 크면 손실이 작아지는 상쇄가 생긴다.
   - 두 세계 모두 제3의 오답을 내도 손실이 변하지 않는다.
   - "답 사전 편향 불변"은 CE와 구별되는 성질이지만 문맥별 DPO와 구별되는 성질은 아니다.
   - 이론만 보면 정확도(TCC)에서는 문맥별 DPO가 TwinPO보다 유리할 가능성이 있다. [가설]
   - **선행연구가 이미 있다.** [문헌-원문]
     - 같은 함수 형태가 **C²-DPO**(arXiv 2608.12158, 식 8)에 있다.
     - 2×2 twin 구성, sigmoid를 따로 씌운 쌍 손실, Z 소거 논증은 **SymMPO**(arXiv 2506.11712, 식 7–9, 부록 B)에 있다.
   - "새 목적함수"는 main 기여가 될 수 없다.
6. **무효과 항(전체 분포 불변)은 잘못 정의되어 있다.** [이론]
   - 근거가 바뀌면 확신도도 합리적으로 바뀔 수 있다.
   - LM에서 바뀐 필드 뒤의 유지 필드는 서로 다른 gold prefix에 조건화되므로, 두 분포는 원래 같지 않다.
7. **Keep/Revise는 지금 정의로는 출력 형식이다.** [이론]
   - must_change/must_stay는 정답의 변화이지 모델이 저장한 판단을 고쳐야 하는지가 아니다.
   - 이전 결론이 틀렸던 경우, 정정이 연달아 오는 경우, 과거 질의가 다시 오는 경우를 분리해야 방법이 된다.
8. **결정: A(TwinPO를 main으로 유지)는 No-Go.**
   - **권고는 B′:** 문제를 bitemporal 믿음 수정으로 다시 정의하고, 원래 TimelineGen의 E2·E3·E4를 v3에 되살린다. 학습은 "개입 쌍에서 배우기"를 원리로 두고 CAD, 문맥별 DPO, TwinPO를 같은 조건에서 비교하는 분석형 기여로 바꾼다.
   - **대안 C:** 상태 구성 감독(TG-LLM 계열)을 쌍과 함께 쓴다.
   - **어느 쪽이든 먼저 F0을 통과해야 한다.** F0은 GPU 추론만으로 LLM 자체의 쌍 민감도를 재는 관문이다(9절).
   - F0에서 LLM이 컷오프·정정 쌍에 둔감하지 않으면, 처음 문제를 LLM 문맥 추론이 아니라 기억 시스템 수준에서 다시 세워야 한다.
   - **트랙:** 테마(Homogenization and Knowledge Collapse)에는 맞지 않는다. 일반 트랙(QA 또는 Symbolic Reasoning)을 권한다(4.1). ARR 마감은 2027-01-04다.

---

## 2. Original Research Problem

### 2.1 개념 구분

| 개념 | 핵심 대상 | SOOK(JTD v2)과의 관계 |
|---|---|---|
| Catastrophic forgetting | 순차 학습 중 파라미터에서 과거 과제 성능을 잃음 | 다르다. JTD는 문맥 추론이고 순차 학습이 없다 [측정] |
| Knowledge collapse (테마 의미) | 모델·사회 수준에서 출력과 지식 다양성이 동질화됨 | 최신값 쏠림은 좁은 유사물일 뿐이다. JTD는 사례별 오류를 재고 다양성은 재지 않는다 [이론] |
| Temporal reasoning failure | 날짜 비교, 구간, 순서 추론 실패 | **JTD direct 결과에 가장 정확한 이름**이다 [측정] |
| Temporal knowledge conflict | 파라미터 지식과 문맥, 또는 시점 사이의 충돌(PTC 등) | 처음 RMS 팔이 다뤘고 지금은 없다 [측정] |
| Temporal knowledge updating/editing | 사실을 갱신하면서 이력을 보존(AToKe) | 하네스에서 문맥형으로 재구성해 평가했다. 파라미터 편집은 하지 않는다 [측정] |
| Contextual knowledge conflict | 문맥 안의 상충 기록 | 정정 기록이 있는 JTD L6에 해당하고, 전체의 16.7%다 [측정] |
| Belief revision | 새 정보가 오면 믿음을 최소로 수정 | 정정 전파와 과잉 수정(NSR)이 여기에 해당한다 |
| Temporal knowledge retrieval | 시점에 맞는 문서 검색(TPOUR, TEMPS) | 다르다. 검색이 아니라 판단을 다룬다 |
| Long-term memory updating | 대화·에이전트 기억의 갱신(MemConflict, LongMemEval, MemoryAgentBench) | 처음 TimelineGen과 `mem_*` 비교가 다뤘다. JTD에는 없다 [측정] |
| Bitemporal reasoning | 유효 시간과 기록 시간을 함께 고려 | TimelineGen E4, JTD의 `known_at`. JTD에서는 일부만 다룬다 [측정] |

**실패의 원천을 구분할 수 있는가.**
- 날짜 비교 능력 부족, 문서 내 참조(조항 → 사건 ID) 해석 실패, 시점에 맞는 지식 활성화 실패는 지금 실험으로 분리되지 않는다. [측정]
  - direct 조건은 셋을 모두 섞고, 금액 산술까지 섞는다.
  - extract 조건은 참조 해석을 JSON 스키마 준수 능력과 섞는다.
- 파라미터 수준인지 문맥 구성 수준인지도 구분해야 한다. JTD는 사건 이름이 의미 없는 중립 문구집이라 파라미터 지식이 개입할 여지가 거의 없다. 따라서 JTD에서 관찰되는 것은 **문맥 안의 시간 상태를 잘못 구성하는 오류**다. [이론]

**이름 제안**
- 문제 이름은 "**bitemporal 믿음 수정 (bitemporal belief revision)**" 또는 "as-of 믿음 수정"으로 한다.
- 문맥 안의 실패는 "**시간 상태 구성 오류 (temporal state misconstruction)**"로 부른다.
- 처음 SOOK 용어 "Temporal State Collapse"는 기억 시스템이 덮어쓰기로 이력을 잃는 현상에만 쓴다.
- "Knowledge collapse"는 정의어로 쓰지 않는다. 테마 트랙에서는 이미 다양성 감소를 뜻한다(4.1). [문헌-초록]
- 기존 용어에 기대는 다른 이름 후보 [문헌-초록]:
  - "Bitemporal as-of reasoning": 시간 DB의 valid time과 transaction time 용어
  - "Time-scoped belief revision over dated documents": AGM 믿음 수정 용어
  - 실패 ①에는 ChronoScope의 "present-day drift"를 그대로 쓴다.

### 2.2 실패 유형 검증

**공통 정의.**
- 해석기를 $R$로 둔다. 인과 변수 $k$를 무시하도록 바꾼 해석기가 지름길 $h_k$다(`baselines/jtd_baselines.py` `METHODS`).
- 개입 쌍 $(x,x')$에서 정답의 변화는 $y\ne y'$로 나타난다.
- 정책 $\pi$의 PIR과 NSR은 다음과 같다.
  - PIR $=P(\hat y=\hat y'\mid y\ne y')$
  - NSR $=P(\hat y\ne \hat y'\mid y=y')$

**v2 쌍에서 지름길 기준선을 다시 측정한 결과** [측정, `/tmp/audit/pairs.py`, 결정론]

| 지름길 | train 원본 정확도 | train PIR | train NSR | test_iid PIR | test_iid NSR | ood_ops PIR | 바뀌었지만 오답 (train) |
|---|---|---|---|---|---|---|---|
| latest_version | 0.302 | **1.000** | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 |
| single_anchor | 0.468 | 0.713 | 0.017 | 0.710 | 0.019 | 0.707 | 0.093 |
| independent | 0.647 | 0.177 | 0.020 | 0.174 | 0.031 | 0.267 | 0.218 |
| as_of_now | **0.917** | **0.000** | 0.041 | 0.000 | 0.062 | 0.000 | 0.000 |
| stale | 0.833 | 0.024 | 0.005 | 0.014 | 0.006 | 0.147 | 0.110 |
| first_event | **0.931** | 0.053 | 0.005 | 0.022 | 0.000 | 0.160 | 0.029 |

- 쌍 수: train 1,200(바뀜 547, 유지 653), test_iid 300(138/162), ood_ops 150(75/75).
- 32번 문서의 train 수치와 같다.

| 유형 | 엄밀한 정의 | 최소 사례 | LLM 예측에서의 근거 | 구분 조건 | 평가의 성격 |
|---|---|---|---|---|---|
| 최신값 쏠림 | 기준 시점과 무관하게 가장 최근 버전·값을 고름($h_{latest}$와 일치) | 기준 사건이 v2 구간에 있는데 v4를 답함 | **없음** [측정] | 날짜를 아예 읽지 않으므로 PIR=1이 구조상 정해진다 | 행동 일치. 날짜에 둔감하면 무엇이든 같은 패턴을 보인다 [이론] |
| 기준 시점 무시 | 관측 컷오프 뒤 기록까지 씀($h_{as\_of\_now}$) | 컷오프 뒤 정정을 반영함 | **없음** | v2에서는 컷오프가 의미 있는 사례가 드물다(정확도 0.917, PIR 0) | v2로는 측정이 불가능하다 [측정] |
| 정정 무시 | 정정 기록을 무시함($h_{stale}$) | 정정 후에도 이전 날짜로 판단함 | **없음** | 정정이 있는 사례는 16.7% | v2 쌍은 정정 대상을 건드리지 않는다(607행) [측정] |
| 과잉 수정 | 유지되어야 할 출력을 바꿈(NSR) | 무관한 사건 날짜 이동에 다른 규칙 답이 바뀜 | **없음** | 원인이 아니라 증상이다. 어떤 오해석에서도 생길 수 있다 | 증상 지표 [이론] |
| 결합 오류 | 조항이나 규칙에 엉뚱한 사건을 묶음($h_{first\_event}$, $h_{single\_anchor}$) | 조항의 두 번째 사건을 무시함 | **없음** | v2 쌍은 결합 자체를 바꾸지 않는다(T3·T4 없음) | 행동 일치 |

**판정**
- 다섯 유형은 같은 층위가 아니다. [이론]
  - 1–3과 5는 어떤 인과 변수를 누락했는가를 묻는 **원인 가설**이다.
  - 4(과잉 수정)와 PIR은 **증상**이다.
- 그래서 유형 대신 두 축으로 재구성하기를 권한다.
  1. **개입 유형별 민감도 프로파일**: 변수 $k$를 바꾸는 쌍에서 PIR과 NSR을 잰다.
  2. 같은 쌍에서 **정확도 조건부 지표**를 잰다. TCC와 "바뀌었지만 오답" 비율이다.
- "모델이 지름길 $h_k$를 쓴다"고 말하려면 행동 일치로는 부족하다. 최소한 다음이 필요하다. [이론]
  - (a) $h_k$와 $R$이 갈리는 사례에서만 일치율을 잰다.
  - (b) 같은 사례에서 "무작위 오답과 일치할 확률"을 대조로 둔다.
  - (c) 변수 $k$만 바꾼 개입에 대한 민감도와 함께 본다.
- **관계** [이론]
  - 답이 바뀌는 쌍에서 PIR>0이면 그 쌍에서 최소 한 세계는 틀린다. 따라서 TCC_change ≤ 1−PIR이다.
  - 마찬가지로 TCC_stay ≤ 1−NSR이다.
  - 즉 PIR·NSR이 낮은 것은 필요조건일 뿐 충분조건이 아니다. 오답에서 다른 오답으로 바뀌어도 PIR은 낮아진다. train `independent`는 0.218, ood_ops `independent`는 0.560이 그런 경우다.
  - 그래서 **주 지표는 TCC**, PIR과 NSR은 진단 지표로 둔다.

### 2.3 처음 의도가 지금 설계에 남아 있는가

| 처음 개념 | 처음 구현 | JTD v2 / 35번 계획 |
|---|---|---|
| Temporal State Collapse | TimelineGen 기억 방법들(Hard Forgetting, Append-only 등)의 E2 붕괴 [측정: `docs/protocol.md`] | 없음 |
| Selective Forgetting | Hard Forgetting 대 Resolver(삭제 여부만 다름) | 없음 |
| Reversible Memory Suppression | E2(현재 질의 후 과거 질의에서 묵은 근거를 되살림), `suppression_leakage` | **없음** |
| Historical Knowledge Preservation | 정정 이전 기록 보존, `over_suppression` | 부분적. JTD 컷오프(16.7%) |
| Time-conditioned Memory Activation | E3(같은 저장소에서 현재 → 과거 → 현재) | **없음** |

**세 능력을 함께 검증할 수 있는가**
- (i) 과거에 맞던 지식을 현재 질문에는 쓰지 않는가: JTD는 버전 선택으로 다룬다. [측정]
- (ii) 과거 시점 질문에서 그 지식을 다시 쓰는가: JTD에는 같은 사례에 다른 기준 시점을 묻는 쌍이 없다. TimelineGen E2에는 있었다. [측정]
- (iii) 소급 정정을 반영하면서 정정 전 as-known 판단을 보존하는가: JTD는 한 사례에 컷오프 하나만 묻는다. 같은 사례에서 두 컷오프를 묻는 E4형 쌍이 없다. TimelineGen에는 있었다. [측정]
- **결론** [반증]: 35번의 "처음 문제로 돌아간다"는 결정에 비해, 지금 데이터(JTD v2)는 처음 문제의 핵심 능력 (ii)·(iii)을 재지 않는다. v3의 T2(컷오프 이동)는 (iii)의 절반만 되살린다. (ii)를 되살리려면 같은 사례 안에 기준 시점이 다른 질의 쌍을 넣어야 한다.
- SOOK-TRD는 계획만 있고 구현은 없다. [측정: `tasks/plan.md` 29행. 코드에 `trd` 없음]
- **처음 용어들도 이미 쓰이고 있다.** [문헌]
  - "Selective forgetting": MemoryAgentBench의 역량 이름 [기억]
  - "Historical knowledge preservation": AToKe의 핵심 목표 [이전 노트]
  - "Time-conditioned" 지식: Dhingra et al. 2022 [기억]
  - 덮어쓰기 붕괴, 과거 보존, 시점별 활성화의 세 개념이 파라미터 편집에서 하나의 방법으로 묶여 있다. CHRONOEXPERT(Findings EMNLP 2026)의 CTI 진단과 시간 조각별 전문가 라우팅이다. [문헌-원문]
  - 정확히 일치하는 "reversible memory suppression"은 찾지 못했다. 다만 전용 검색은 하지 않았다. [미확인]
  - 따라서 처음 개념은 **용어가 아니라 E2·E3·E4형 질의 쌍이라는 측정 설계로** 살려야 한다.

---

## 3. Validity of Empirical Evidence

**출처** [측정]
- direct와 extract 수치는 `experiments/ctd/smoke-gpu-a100-1208.md` 37–42행에서 왔다. A100 smoke 실행이고 `--limit 40`, test_iid와 test_ood_arity를 썼다.
- oracle-clause 0.975 / 0.875는 12/9 W&B 재채점 run(`jtd/extract_oracle_clause/*`)에서 읽었다. 이번 감사에서는 다시 열어 보지 못했다. [미확인: 재확인]
- A100의 `experiments/ctd/llm-errors-smoke.md`는 아직 읽지 않았다. [미확인]

| 조건 | test_iid | 95% Wilson 구간 | test_ood_arity | 구간 |
|---|---|---|---|---|
| direct | 2/40 = 0.05 | [0.014, 0.165] | 0/40 | [0, 0.088] |
| extract → execute | 16/40 = 0.40 | [0.263, 0.554] | 8/40 = 0.20 | [0.105, 0.348] |
| extract_oracle_clause | 39/40 = 0.975 | [0.871, 0.996] | 35/40 = 0.875 | [0.739, 0.945] |

**점검 결과**
- **같은 사례인가?** 같다. 같은 split의 처음 40건이고, 같은 모델 Qwen3-8B(revision 고정), 같은 채점기 `jtd-joint-v1`이다. [측정: `evaluation/jtd_llm.py` `run`] 따라서 짝지어 비교할 수 있다.
  - McNemar 정확 검정: extract가 direct보다 낫다(최소 14건의 불일치가 모두 한쪽, p ≈ 1e-4).
  - oracle_clause가 extract보다 낫다(23 대 0이면 p ≈ 2e-7). [측정 + 계산]
  - 다만 n=40이라 구간이 넓다.
- **gold clause는 무엇을 주는가?** `oracle_clause(data, gold)`는 규칙별 lenity와 버전별 조항 전체를 gold로 바꾼다. 조항 전체란 조항 종류, 나열된 사건 ID, 연산자, at_least의 min, 예외 대상 규칙이다. [측정: `evaluation/jtd_llm.py`]
  - 조항의 참·거짓은 주지 않으므로 정답을 직접 주지는 않는다.
  - 그러나 사례의 **의존 구조 전부**를 준다. 남는 것은 기준 사건 결합, 날짜, 값, 정정, 질문뿐이다.
  - extract 조건의 실행 오류 13건(test_iid)은 대부분 잘못 전사된 조항이 없는 ID를 가리켜서 난 것으로 보인다. [가설: llm-errors-smoke.md로 확인]
- **나머지 오류를 따로 쟀는가?** 쟀다. 전사 오류 종류(absent / missing / spurious / wrong:필드)는 진단에 기록된다. 그러나 smoke 40건의 분해는 아직 읽지 않았다. 시간 비교 오류는 실행기가 하므로 0이다. [측정]
- **실행기 정확도와 LLM 추론을 혼동했는가?** **그렇다.** [반증]
  - extract 계열에서는 계산을 기호 실행기가 한다. 그래서 "계산은 문제가 아니다"는 LLM에 대한 주장이 될 수 없다.
  - direct의 실패는 조항 해석, 날짜 비교, 의존 순서, 금액 산술이 한꺼번에 섞인 결과다.
- **주장할 수 있는 것** [측정]
  - Qwen3-8B는 직접 답하기에서 거의 실패한다(n=40).
  - 실행기를 붙이면 전사가 오류를 지배하고, 조항 전사가 그중 가장 크다. 3.1의 전체 split 결과(n=300–600)로 확인되었다.
- **주장할 수 없는 것**
  - LLM이 시간 계산을 할 줄 안다.
  - LLM의 실패 원인이 읽기에 있다.
  - LLM이 붕괴 유형을 보인다.
- **기존 로그를 재사용하는 추가 진단** (9절 F0)
  - ① P1 llm 단계의 extract/guided/staged 예측은 test_iid 600건에 쌍 300개를 포함하므로, 쌍 지표를 다시 계산할 수 있다(CPU).
  - ② direct와 CoT를 전체 split에서 한 번 실행해 쌍 지표를 얻는다(추론만).
  - ③ **LLM-execute 조건**: gold 구조 JSON과 규칙 설명을 주고 답만 내게 한다. 읽기를 없애고 LLM의 계산만 재는 조건이다(추론만).

### 3.1 P1 전체 결과 (2026-12-10 추가) [측정]
- **출처:** A100 `experiments/ctd/llm-errors-p1.md`(`evaluation.jtd_errors`, run `experiments/runs/jtd-llm-p1`)와 W&B run `jtd/*/test_ood_arity`.
- **조건:** Qwen3-8B, release v2 중립 문구집. test_iid는 600건이고 원본 300건과 twin 300건이다. OOD split은 각 300건이다.

| 조건 | test_iid | ood_arity | ood_depth | ood_ops | ood_roles | ood_time |
|---|---|---|---|---|---|---|
| extract | 0.258 | 0.287 | 0.097 | 0.123 | 0.230 | 0.213 |
| guided | 0.792 | 0.760 | 0.320 | 0.673 | 0.840 | 0.823 |
| guided_retry | 0.807 | 0.777 | 0.350 | 0.723 | 0.840 | 0.830 |
| staged | 0.247 | 0.283 | 0.087 | 0.117 | 0.210 | 0.220 |
| staged_retry | 0.448 | 0.287 | 0.087 | 0.140 | 0.390 | 0.407 |

- 조항을 gold로 바꾼 조건(arity, W&B 기준): extract_oracle_clause 0.86, guided_oracle_clause 0.827.

**해석**
1. **smoke 40건은 extract를 과대평가했다.** test_iid에서 0.40이던 값이 600건에서는 0.258이다. 1절과 3절의 n=40 수치는 이 표로 대체한다.
2. **guided에서 오류 분해(전체 중 비율):**
   - 스키마 실패: 8.5%(iid), 45%(depth)
   - 조항 일부 오류: 15.5%(iid), 33%(depth)
   - 조항 전부 정답: 76%(iid), 22%(depth)
   - 조항이 전부 맞으면 joint는 split에 관계없이 **0.987–1.000**이다. 날짜, 기록, 정정, 컷오프의 전사는 거의 오류가 없다. **남는 병목은 규칙 구조(조항) 읽기다.**
3. **개선 요인:** guided가 extract보다 크게 나은 이유는 예시와 용어집으로 보인다. 근거는 두 가지다.
   - gold가 none인 자리에 조항을 지어내는 오류가 1,907건에서 27건으로 줄었다(iid).
   - 단계 분리(staged)는 extract와 거의 같다.
4. **남은 약점:** 다른 규칙을 가리키는 예외(exemption) 조항이다.
   - exemption 정확도는 depth 0.586, time 0.748이다.
   - 모델은 exemption을 transitional로 잘못 쓰거나, 스키마에 없는 연산자 'condition'을 지어낸다(depth에서 39건).
   - 의존 깊이가 깊을수록 무너진다. 이것은 시간 문제가 아니라 **구조 결합(binding) 문제**다.
5. **연구 질문에 대한 의미** [이론]:
   - LLM은 실행기가 계산하는 파이프라인에서 시간 기록을 제대로 읽는다.
   - 따라서 처음 문제(시간에 따라 유효한 지식의 선택과 보존)의 실패가 있다면, **읽기가 아니라 추론 단계**에 있다.
   - 이것을 가르는 F0b(direct, CoT 전체 split)와 F0c(gold 구조 → LLM이 답 계산)가 다음 결정 관문이다.
   - 이 표만으로는 "LLM이 시간 추론에 실패한다"도, "실패하지 않는다"도 말할 수 없다.

---

## 4. Research Gap and Related Work

> **확인 수준.** [문헌] 꼬리표에 확인 수준을 덧붙인다.
> - **원문**: 본문 HTML 또는 PDF를 읽었다. 식과 표 번호는 그 페이지 기준이다.
> - **초록**: 초록이나 랜딩 페이지만 읽었다.
> - **기억**: 이번에 다시 확인하지 않았다. 학회와 세부 내용은 인용 전에 확인해야 한다.
>
> 이번 세션의 셸 프록시는 arXiv와 ACL Anthology를 막았다. 그래서 시간 축 문헌(4.2–4.4)은 **모두 초록 수준**이다. 목적함수 문헌(4.5)은 대부분 원문을 읽었다. 근거 노트는 `research_notes/SOOK 문제 방법 타당성 감사/`의 두 파일이다.

### 4.1 ACL 2027 테마 트랙과의 적합성
- **CFP** [문헌-초록]: 공식 CFP는 aclweb.org portal의 "ACL 2027 First Call for Papers"다.
  - 교토, 2027년 8월 17–22일. ARR 마감은 **2027년 1월 4일**이다.
  - 테마는 "**Homogenization and Knowledge Collapse in LLMs**"다. 출력과 인식의 다양성 감소, "generative monoculture", 고우도 답으로 수렴하는 현상, 언어 간 획일화를 다룬다.
  - 테마 본문에는 "temporal"이 없다.
- **판정** [이론]: SOOK의 문맥 내 시간 판단 오류는 사례별 정확도의 문제이고, 다양성 문제가 아니다. **테마 트랙에 맞지 않는다.**
  - 이어 붙일 고리는 "최신값(고우도 답) 쏠림 = mode collapse"뿐이다. 그런데 이것은 실패 유형 하나에만 해당한다. 게다가 DKI(4.3)는 문맥 안에서 반대 방향(가장 이른 값 선호)을 보고했다.
  - **권고 트랙:** Question Answering, NLP and Symbolic Reasoning, Interpretability and Analysis. 기억 쪽으로 기울면 LLM Agents도 맞다.

### 4.2 축 1 — 시간 추론과 기준 시점 QA

| 연구 | 연도·학회 | 겹치는 점 | 차이 | 위협 | 확인 |
|---|---|---|---|---|---|
| ChronoScope (Atri, Johnson, Hartvigsen) arXiv 2604.23051, 코드 공개 | 2026, 학회 미표기 | as-of, 구간, 변화점 질문. 주 오류를 "**present-day drift**"로 명명: 과거 답을 아는데도 현재 답을 냄. 큰 모델일수록 더 심함 | 파라미터(Wikidata), 대화 턴. 기록 시간, 컷오프, 정정, 과잉 수정 없음 | **높음**(실패 1·2를 새 유형으로 주장할 수 없음) | 초록 |
| Stale-Document Poisoning (Ahmed, Galke Poech, Röttger) arXiv 2609.31342 | 2026, 미표기 | 날짜가 붙은 공식 문서 317개 반전 사례. 증거는 고정하고 평가 날짜만 바꿈. "그 증거가 아직 유효한가"를 판단해야 함 | 시간 축 하나. 기록 시간 컷오프, 소급 정정 없음 | **중–높음** | 초록 |
| SituatedQA, TimeQA, TempReason | 2021–2023 | 기준 시점 조건부 QA | 컷오프, 정정 없음 | 기반 문헌 | 기억 |
| TGQA/TG-LLM (Xiong et al.) | ACL 2024 | 텍스트 → 시간 그래프 SFT | 목적함수 위협 없음. 상태 구성 감독(대안 C)의 직접 선행 | 낮음(문제) / 높음(대안 C) | 이전 노트 |
| Complex-TR, TDBench, FiscalQA Pro, LexTemporis | 2024–2026 | 다중 홉 시간 결합. DB 기반 정답. 버전 말뭉치 as-of | 컷오프, 정정 없음. FiscalQA는 C-oracle 약 99%로, 어려움이 검색에 있음 | 낮음–중 | 이전 노트 |
| TODAY (Feng et al.) | ACL 2023 | 같은 사건 쌍에 작은 문맥 변화를 줘 관계 변화를 봄. **시간 추론에서 twin 데이터 설계의 가장 가까운 선례** | 손실 함수는 확인하지 못함 | 중(데이터 설계) | 초록 |

### 4.3 축 2 — 시간 지식 충돌, 갱신, 편집

| 연구 | 연도·학회 | 겹치는 점 | 차이 | 위협 | 확인 |
|---|---|---|---|---|---|
| **DKI** (Qiao et al.) arXiv 2603.12271 | 2026, 미표기 | 같은 사실을 문맥 안에서 여러 번 갱신. **가장 이른 값의 정확도는 유지되고 최신 값의 정확도가 떨어짐** | 방향이 SOOK 실패 1(최신값 쏠림)과 **반대**. 질의 유형, 날짜 표기, 문서 장르 차이로 설명해야 함(검증 안 됨) | **높음**(실패 1의 경험적 주장) | 초록 |
| When Facts Change (Wallat, Nejdl, Sikdar) | **Findings ACL 2026** (Anthology 확인) | 파라미터와 문맥의 시간 충돌. 큰 모델은 충돌을 감지하지만 답을 바꾸지 않음 | 다중 버전 문서, 컷오프, 정정 없음. 같은 제목의 evolveQA(2510.19172)와 구별해 인용할 것 | 중 | 초록 |
| PTC (Hossain et al.) arXiv 2606.20959 | 2026, 미표기 | "Right knowledge, wrong answer". 날짜 접두어로 61–81% 복구 | 파라미터. 오래된 값을 선호(SOOK과 반대). "지식이 붕괴했다"는 주장을 약하게 만듦 | 중 | 초록 |
| RAG or Learning? (Liu, Cao, Li) | **Findings ACL 2026** (Anthology 확인) | 변하는 지식에서의 시간 비일관성. 시간 인지 검색 **Chronos** 제안 | 갱신 적응이지 과거 as-of가 아님 | 중(Chronos는 기준선 후보) | 초록 |
| AToKe/METO (Yin et al.) arXiv 2312.05497 | AAAI 2024(기억) | **처음 SOOK 용어 "Historical Knowledge Preservation"과 직접 겹침** | 가중치 편집 | 높음(처음 framing) / 낮음(지금 framing) | 이전 노트 |
| Dhingra et al., TempLAMA | TACL 2022 | 시간 조건부 지식. "Time-conditioned activation"이 새 개념이 아님 | 파라미터 | 높음(처음 framing) | 기억 |
| RippleEdits (Cohen et al.) | TACL 2024 | 과잉 수정 = locality 실패, 전파 누락 = ripple 실패라는 용어 | 편집 | 용어 | 기억 |

**CHRONOEXPERT** [문헌-원문: Anthology PDF를 요약 도구로 읽음, 2026-12-10 사용자 제공 링크]
- **서지:** Li, Jin, Song 외. *CHRONOEXPERT: A Temporal Mixture-of-Experts for Knowledge Editing in Large Language Models.* Findings of EMNLP 2026, 38943–38959쪽, Anthology 2026.findings-emnlp.1823.
- **문제:**
  - 같은 주어–관계에 편집을 차례로 하면, 아직 유효한 과거 값을 최신 편집이 덮어쓴다(§4.2).
  - 이 현상을 **catastrophic temporal interference(CTI)**라 부르고, 모든 편집기가 시간 구조 질의에서 "collapse"한다고 보고한다.
  - 원인 진단: 시간 조각들의 주어 토큰 키가 거의 평행하다(Temporal Key Collinearity). LLaMA-2-7B 13층에서 같은 체인 안의 코사인 평균이 0.9895다. 식 2–3으로 설명한다.
- **방법:**
  - 기반 모델을 고정하고, 시간 조각마다 LoRA 전문가 하나를 둔다. 라우터가 질의를 한 조각으로 **강하게 라우팅**한다(식 4–5).
  - 학습은 엔티티·시간 양방향 CE와 locality KL이다(식 6). 선호 최적화는 쓰지 않는다.
- **결과(표 3):** TKE-Bench-1K(AToKe-ME 기반, 체인 1,000개, 질문 21,856개)에서 Overall 87.35 / 85.69 / 89.50(GPT-J / LLaMA-2 / LLaMA-3.1)이다. AlphaEdit+METO는 26.39 / 32.67 / 24.16이다.
- **SOOK과의 관계** [이론]:
  - 처음 SOOK의 **파라미터 기억 framing과 가장 직접 겹친다.** "최신 편집이 과거 유효값을 덮어씀"은 Temporal State Collapse이고, "과거 조각에 계속 접근 가능"은 Historical Knowledge Preservation이며, "질의 시점에 맞는 전문가 라우팅"은 Time-conditioned Memory Activation이다.
  - 그래서 처음 RMS 파라미터 팔을 되살린다면 이 논문이 **가장 강한 기준선이자 위협**이다.
  - 지금의 문맥 내 bitemporal framing과는 다르다. 기록 시간 컷오프와 소급 정정이 없고, 정정이 닿지 않는 결론의 보존(NSR)도 재지 않는다. 이 framing에 대한 위협은 낮다.
  - **실패 ①의 방향**에 대해서도 정리가 된다. 최신값 덮어쓰기는 **파라미터 편집**에서는 확인된 현상이다(CHRONOEXPERT, AToKe). 그러나 **문맥 안**에서는 DKI가 반대 방향을 보고했다. "collapse"라는 말은 파라미터 설정에만 근거가 있다.
- 같은 갈래의 연구로 TRACE(Liu, Xie, Wong. Findings EMNLP 2026, 2026.findings-emnlp.1045)가 있다. 시간 추론과 연대기적 지식 편집을 함께 보는 벤치마크다. [문헌-검색 결과만]

### 4.4 축 3 — 믿음 수정과 기억 갱신

| 연구 | 연도·학회 | 겹치는 점 | 차이 | 위협 | 확인 |
|---|---|---|---|---|---|
| **AGM-Bench** (Jenkins) | ICLR 2026 **워크숍** 포스터 | AGM 공리 검사. 모델이 Inclusion(최소 변경)과 Preservation을 체계적으로 위반하고, 반복 수정에서 belief inertia와 "collateral damage"가 생김 | 시간 축이 없는 명제 수준 | **중–높음**(과잉 수정을 새 유형으로 주장할 수 없음) | 초록 |
| Do LMs Rethink After Retraction? (Park, Lim, Choi) arXiv 2611.37980 | 2026, 미표기 | 근거를 철회해도 결론이 유지되어야 하는 경우의 정확도가 46.7%(바뀌어야 하면 93.1%) | 시간 축 없음 | **중–높음**(NSR 실패) | 초록 |
| Resist, Update, Reject (Yang, Yeung) arXiv 2609.22359 | 미표기, 날짜 불일치 | 갱신할지 저항할지를 선호 최적화로 학습. SFT는 실패. matched 0.85 대 unmatched 0.80 | 신뢰도 문제이고 시간 문제가 아님 | 낮음–중(방법) | 원문 |
| Belief-R (Wilie et al.) | EMNLP 2024(기억) | 새 전제로 추론을 수정 | — | 중 | 제목 |
| MemConflict, MINTEval, MEME | 2026, 미표기 | 기억 충돌, 다중 갱신 간섭, 의존 갱신(Cascade 약 3%) | 대화·에이전트 기억. 기록 시간 컷오프, 과거 as-of 없음 | 중 | 초록 |
| LongMemEval, MemoryAgentBench | ICLR 2025, 2025 | 지식 갱신 질의. "**selective forgetting**"을 역량 이름으로 씀 | — | 용어(처음 SOOK의 Selective Forgetting) | 기억 |
| Bitemporal 기억 저장소 (arXiv 2607.26520, TGMS, post-graph-rag, Zep) | 2025–2026 | **유효 시간과 거래 시간을 함께 쓰는 LLM 에이전트 기억** | 시스템과 검색 recall만 잼. LLM 추론은 평가하지 않음 | 중("bitemporal"을 새 단어로 쓸 수 없음) | 초록·제목 |

### 4.5 축 4 — 반사실 쌍과 문맥 조건부 선호 최적화

| 연구 | 연도·학회 | 목적함수(원문 식 번호) | TwinPO와의 관계 | 위협 | 확인 |
|---|---|---|---|---|---|
| **C²-DPO** (Ko et al.) arXiv 2608.12158, 코드 mlvlab/C2-DPO | 2026, 미표기 | 식 5: CPG(x,x′)=Δr̂(x,y_w,y_l)−Δr̂(x′,y_w,y_l). 식 8: L_c=−log σ(CPG) | (y_w,y_l)=(y,y′)이면 **TwinPO 손실과 대수적으로 같다**. x′는 답이 뒤집힌 twin이 아니라 정보를 지운 문맥이다. 표 2: 세 항을 함께 쓸 때 가장 좋고, DPO(x′)만 더하면 나빠짐 | **높음** | 원문 |
| **SymMPO** (Liu et al.) arXiv 2506.11712 | NeurIPS 2025(검색 결과. 논문 페이지에는 표기 없음) | 식 7–8: 두 이미지의 2×2 twin, −log σ 두 개의 합(L_Pair). 식 9: margin 일관성 제곱항. 부록 B: Z 소거 논증 | **TwinPO의 비교군 "문맥별 DPO"가 이미 이 논문의 주 손실**이다. 2×2 twin 구성과 Z 소거 논증도 이미 있다 | **높음** | 원문 |
| mDPO (Wang et al.) arXiv 2406.11839 | EMNLP 2024(미확인) | CoPO: 같은 답, 다른 이미지 | TwinPO의 Δ는 CoPO margin 두 개의 합이다. CoPO 하나만으로는 log Z(x)−log Z(x′)가 남는다 | 중 | 원문 |
| ChartCF arXiv 2605.10855 | 미표기 | 식 2–4: Text-DPO + Image-DPO | 답이 다른 반사실 차트 쌍. sigmoid가 따로 | 중 | 원문 |
| SCOPE arXiv 2608.06377 | 미표기 | 식 5–10: 문맥 조건별 DPO의 가중 합 | **짝지은 데이터 + 문맥별 DPO**. matched가 unmatched보다 나음(80.7 대 72.7) | 중(기준선 설계) | 원문 일부 |
| JPO, RPO, A-DPO | Findings ACL 2025(JPO 확인), 미표기 | 문맥을 가로지르는 sigmoid 하나 | Z가 소거되지 않음(RPO 부록 A가 인정) | 낮음–중 | 원문 |
| Context-DPO arXiv 2412.15280 | Findings ACL 2025(미확인) | 표준 DPO(식 1) | TwinPO의 한 세계 | 낮음 | 원문 |
| TPOUR (Kim et al.) | ICML 2026 | 식 4: 질의 하나, 문서 두 개의 시간 선호 | 문맥을 가로지르는 항이 없음. 전개 방식만 참고 | 낮음 | 원문(로컬 PDF) |
| CAD (Kaushik et al.), Gradient supervision (Teney et al.), Counterfactual invariance (Veitch et al.), **CLP (Garg et al., AIES 2019)**, Joshi & He | 2019–2022 | CAD는 증강 데이터 ERM. CLP는 유지되어야 할 쌍에서 \|f(x)−f(x′)\|에 벌점 | **CLP가 무효과 항의 가장 직접적인 선례**다. "CAD"는 Context-Aware Decoding(Shi et al. 2024)과 약어가 겹친다 | 중 | 기억 |

**결론** [문헌-원문 + 이론]
- TwinPO의 **함수 형태는 C²-DPO의 L_c**에 이미 있다.
- **2×2 twin 구성, sigmoid를 따로 씌운 쌍 손실, Z 소거 논증은 SymMPO**에 이미 있다.
- 남는 신규성은 다음뿐이다.
  - (a) 답이 뒤집히는 twin에 대한 "짝짓기 위의 BT" 유도
  - (b) 시간·텍스트 설정
  - (c) sigmoid 하나 대 둘의 비교 분석. 이 비교를 한 논문은 찾지 못했다.
- 따라서 "새 목적함수"는 main 기여가 될 수 없다.
- 반대로 **(c)를 정면으로 실험하는 것은 공백**이다. 같은 데이터에서 C²-DPO, SymMPO, TwinPO를 비교하면 된다.

### 4.6 실패 유형별 가장 가까운 선행연구와 쓸 용어

| SOOK 실패 | 가장 가까운 선행 | 쓸 용어 |
|---|---|---|
| ① 최신값 쏠림 | ChronoScope(같은 방향, 파라미터), CHRONOEXPERT CTI(편집 덮어쓰기, 파라미터). **DKI는 문맥 안에서 반대 방향** | present-day drift / catastrophic temporal interference(편집) |
| ② 기준 시점 무시 | ChronoScope, Stale-Doc Poisoning, FiscalQA | temporal misgrounding |
| ③ 정정 무시 | Wallat et al., Stale-Doc, AGM-Bench belief inertia | under-revision / belief inertia |
| ④ 과잉 수정 | AGM-Bench(Inclusion/Preservation 위반), Retraction 46.7%, RippleEdits locality | minimal-change violation / collateral revision |
| ⑤ 결합 오류 | Feng & Steinhardt(binding), MEME Cascade | binding error |
| 유효 시간 × 기록 시간 | bitemporal 기억 저장소(시스템만) | bitemporal / point-in-time query |

### 4.6b NeurIPS 2026 (2026-12-10 추가)

> **출처.** NeurIPS 2026 이벤트 목록(`neurips.cc/Downloads/2026`, 이벤트 9,275개)을 10구간으로 나눠 키워드로 훑었다. 선별한 항목만 arXiv와 학회 페이지에서 확인했다. 목록의 뒤쪽 구간은 제목만 제공되어 포스터 URL이 없는 항목이 있다.

**(A) 가장 큰 신규성 위협: as-of / 컷오프 추론이 이미 한 분야가 되었다**

| 연구 | 학회 | 내용 | 확인 |
|---|---|---|---|
| **ExAnte** (Liu, Wei, Shi, Li, Zhang, Dhillon, Mei) | **EACL 2026 long, 1551–1571쪽** (Anthology 확인) | **ex-ante 추론 최초 벤치마크.** 엄격한 컷오프 $t_c$ 아래에서 모델이 미래 지식을 끌어 쓰는지(temporal leakage)를 잰다. 단일 사건 예측과 다중 사건 생성 두 과제 | 초록·Anthology |
| **TCFT** (Ding, Wu, Luo, Liu, Yuan, Wang, USTC) | NeurIPS 2026 목록에 제목이 있다. arXiv 페이지에는 표기가 없고 NeurIPS 체크리스트만 있다 [미확인: 채택 여부] | ExAnte 위에서 **컷오프 준수를 학습**한다. 질의·컷오프·후보 답을 주고 컷오프 이후 누출을 비판(critique)하도록 SFT한다. QA 9,072건, Wiki 5,268건. Qwen2.5-7B 누출률 76.75 → 0.75. 코드 공개(github.com/oceanoceanna/TCFT_2026) | 원문 |
| **PARALLELEVENTS + SYNAPSE** (Zheng, Shao, Ritter, Xu, Georgia Tech) | **NeurIPS 2026 main** (저자 페이지·arXiv 주석 확인) | 2035년까지의 **가상 미래 사건 궤적**을 시뮬레이션해 오염 없이 지식 갱신을 평가한다. SYNAPSE는 모델 생성 데이터 instruction tuning으로 새 지식을 넣고, QA 정확도 +14.23점 | 초록 |
| **Scaling Point-in-Time Language Models** (Kelly, Malamud, Schwab, Xu) | **NeurIPS 2026** (저자 페이지 확인) | 1T 토큰을 연대순으로 걸러 4B 모델을 사전학습해 lookahead bias를 구조적으로 없앤다. 금융 backtest 용도. 모델과 코드 공개 | 초록 |

**함의** [이론]
- **36번 4.7에서 "공백"이라고 한 축의 절반이 이미 차 있다.** "컷오프 K 이전에 알 수 있던 것만으로 답하라"는 과제는 ExAnte가 정의하고 TCFT가 학습까지 했다.
- 둘 다 **누출(leakage)만 재고, 영향받지 않는 결론의 보존은 재지 않는다.** TCFT 논문은 QA를 누출률로만 채점하고 과잉 수정 지표를 따로 보고하지 않는다. [문헌-원문]
- 둘 다 **기록 시간 축과 소급 정정이 없다.** 컷오프는 실제 세계 사건 날짜 하나로 정해지고, 늦게 도착한 정정으로 유효 시간과 기록 시간이 갈라지는 상황이 없다.
- 따라서 SOOK이 남길 수 있는 축은 **"정정이 닿는 결론만 고치고 나머지는 보존"의 쌍 감독**으로 더 좁아진다.
- **투고 전략:** ExAnte를 문제 정의의 선행연구로 인용하고, TCFT를 외부 기준선으로 두어야 한다. 쓰지 않으면 리뷰어가 지적한다.

**(B) 쓸 수 있는 자원과 반증 근거**

| 연구 | 학회 | SOOK에 주는 것 | 확인 |
|---|---|---|---|
| **ALTER** (Zhou, Li) | NeurIPS 2026 poster/139265 | Allen 구간 대수로 만든 암묵적 시간 추론 2,500문항. **"모델이 서술 순서(narrative order) 지름길을 쓴다"**는 결과는 SOOK 명제 1의 외부 근거다. 복잡한 논리 상호작용이 병목이고 언어 이해는 아니라고 보고한다. 코드·데이터 공개 | 초록 |
| **Detecting Outdated Knowledge in LLMs** (Elbadry 외, MBZUAI) | NeurIPS 2026 poster/149138 | 은닉 상태 선형 프로브가 지식 노후를 AUROC 0.80–0.93으로 탐지한다. 정확도·불확실성·일관성 기반 방법은 0.49–0.56으로 우연 수준이다. **드리프트 방향이 정확도·불확실성 방향과 거의 수직**이다. Wikidata 타임라인으로 라벨한 질의 3,511건. 코드 공개(github.com/mbzuai-nlp/geometry-of-staleness) | 초록 |
| **Useful Memories Become Faulty When Continuously Updated by LLMs** (Zhang 외, UIUC) | NeurIPS 2026 목록 | 기억을 LLM이 계속 다시 쓰면 성능이 올라갔다 내려간다. 원본 궤적을 그대로 두는 episodic-only가 경쟁력 있다. **SOOK R4(순차 정정)의 에이전트 기억 판**이다. 코드·데이터 공개(github.com/DylanZSZ/Memory-Collapse-Eval) | 초록 |
| **MEME** (poster/138915), **MINTEval** | NeurIPS 2026 | 이미 4.4에 있다. 학회가 NeurIPS 2026으로 확인되었다 | 목록 |
| 기억 벤치마크 다수 | NeurIPS 2026 | EvoMemBench, GroupMemBench, MemArena, MEMAUDIT, MemContract, OmniMemBench, SMMBench, WorldMemArena 등 10개 이상. **에이전트 기억 평가가 포화 상태**다 | 목록 |
| 지식 편집 다수 | NeurIPS 2026 | MetaKE, MuEdit, DynEdit, Golden Layers, Exposing the Illusion of Erasure, Capacity Allocation at the Source 등. 4.3의 CHRONOEXPERT와 같은 갈래 | 목록 |

**(B2) 9절 실험 계획에 반영할 것** [권고]
- **외부 기준선:** TCFT. ExAnte 데이터와 코드가 공개되어 있어, SOOK v3의 컷오프 쌍(T2)에 바로 붙일 수 있다.
- **F0의 대조 조건:** ALTER의 "서술 순서 지름길"을 JTD 지름길 목록에 추가한다. 사건이 문서에 적힌 순서대로 답하는 기준선이다. v2 기준선에는 없다.
- **F0d의 보강:** `geometry-of-staleness`의 선형 프로브를 JTD에 적용하면, "모델이 지름길을 쓴다"를 행동 일치가 아니라 표현 수준에서 확인할 수 있다. 다만 JTD는 문맥 추론이라 파라미터 노후와는 다른 설정이므로 그대로 옮길 수는 없다. [가설]
- **R4 외부 비교:** `Memory-Collapse-Eval`은 순차 갱신에서 성능이 꺾이는 것을 이미 보였다. SOOK R4의 외부 근거로 인용하고, 같은 현상이 문서 기반 정정에서도 나는지 본다.

**(C) 쓸 수 없는 것**
- TimeWarp(poster/139159)는 웹 UI 변화에 대한 에이전트 강건성이다. 지식이 아니라 화면이 바뀐다. 무관하다. [문헌-초록]
- 시계열 예측, test-time adaptation, 영상 시간 지역화(temporal grounding)는 이름만 겹친다.

**(D) 테마 트랙에 대한 보강 근거**
- "A Theory of Time-Sensitive Language Generation: Sparse Hallucination Beats Mode Collapse"(poster/154885)가 NeurIPS 2026에 있다. 제목만 확인했다. [미확인]
- 시간 민감 생성과 mode collapse를 이론적으로 연결하는 연구가 이미 있다면, ACL 2027 테마(획일화)와 SOOK을 잇는 다리도 이 논문을 거쳐야 한다. 투고 전에 원문을 읽어야 한다.

### 4.7 남는 연구 공백 [문헌-초록 수준에서만 확인]

> **2026-12-10 수정.** 4.6b의 ExAnte와 TCFT를 반영해 아래 공백을 좁혔다.
아래 조건을 모두 갖춘 연구는 찾지 못했다.
- "유효 시간 T 기준, 기록 시간 ≤ K인 기록만 사용"하는 질의에서
- 늦게 도착한 소급 정정이 유효 시간과 기록 시간을 갈라놓는 상황을
- LLM의 **추론**으로 평가하고
- 정정이 닿는 결론과 닿지 않는 결론을 **쌍으로 감독·평가**한 연구

가장 가까운 연구는 다음과 같다.

| 연구 | 가진 것 | 없는 것 |
|---|---|---|
| **ExAnte** (EACL 2026) | 엄격한 컷오프 아래의 질의, 누출 지표 | 기록 시간 축, 소급 정정, 보존·과잉 수정 지표, 쌍 감독 |
| **TCFT** | 위와 같고 **학습 방법까지** 있다 | 같다. 과잉 수정 지표가 없다 [문헌-원문] |
| PARALLELEVENTS (NeurIPS 2026) | 오염 없는 갱신 평가, 가상 미래 궤적 | 기록 시간, 정정, as-of 질의 |
| Stale-Doc Poisoning | 날짜가 붙은 문서, 평가 날짜 변경 | 시간 축 하나 |
| ChronoScope | present-day drift | 파라미터 지식, 시간 축 하나 |
| CHRONOEXPERT | 덮어쓰기 붕괴와 과거 보존 | 파라미터 편집, 컷오프와 정정 없음 |
| AGM-Bench, Retraction | 최소 변경 위반과 과잉 수정 | 시간이 없음 |
| bitemporal 저장소 | 유효 시간 × 기록 시간 | 검색만 평가 |

**즉 두 조각이 각각 존재하고, 합쳐진 적이 없다.** 한쪽은 컷오프 준수(ExAnte, TCFT)이고 다른 쪽은 최소 변경 보존(AGM-Bench, Retraction)이다. SOOK이 방어할 수 있는 기여는 **둘을 한 사례 안에서 쌍으로 감독·평가하는 것**이다.

원문으로 다시 확인해야 할 것: ChronoScope, DKI, Stale-Doc, AGM-Bench, Retraction에 기록 시간 축이 숨어 있는지. 그리고 ExAnte 본문에 보존 지표가 있는지. [미확인]

---

## 5. Mathematical Audit of TwinPO

### 5.1 유도 다시 하기 [이론]

1. **KL 정규화 목적의 최적해**(Rafailov et al. 2023, 식 4–5): $r(c,a)=\beta\log\frac{\pi^*(a|c)}{\pi_{ref}(a|c)}+\beta\log Z(c)$. 문맥 $c$의 모든 답 $a$에 대해 성립한다.
2. **짝짓기 효용:** 바른 짝짓기 $A^+=\{(x,y),(x',y')\}$와 바뀐 짝짓기 $A^-=\{(x,y'),(x',y)\}$의 효용을 보상의 합으로 둔다. Bradley–Terry를 쓰면 $P(A^+\succ A^-)=\sigma(r(x,y)+r(x',y')-r(x,y')-r(x',y))$다.
3. **분배함수 소거:** 1을 대입하면 $\beta\log Z(x)$와 $\beta\log Z(x')$가 양쪽에 한 번씩 나와 소거된다. 필요충분조건은 32번 명제 2와 같다. 두 쪽의 문맥 다중집합이 같아야 한다.
   - 추가 조건이 하나 있다. 두 문맥에서 $y,y'$가 모두 같은 답 공간에 속하고 지지(support)를 가져야 한다. T2에서 보이는 버전 집합이 달라지면 이 조건이 깨질 수 있다.
4. **정리:** $m_c=\log\frac{\pi(y|c)}{\pi(y'|c)}$로 두면 $\Delta=m_x-m_{x'}$이고 손실은 $\mathcal L_{Tw}=-\log\sigma(\beta[(m_x-m_x^{ref})-(m_{x'}-m_{x'}^{ref})])$다.

### 5.2 핵심 항등식: TwinPO = 문맥별 DPO margin의 합에 sigmoid 하나 [이론]

$u_1=\beta(m_x-m_x^{ref})$로 둔다. $x$에서 $y$를 선호하는 DPO margin이다. $u_2=\beta(-m_{x'}+m_{x'}^{ref})$로 둔다. $x'$에서 $y'$를 선호하는 DPO margin이다. 그러면 다음이 성립한다.

$$\mathcal L_{Tw}=\mathrm{softplus}(-(u_1+u_2)),\qquad \mathcal L_{ctx\text{-}DPO}=\mathrm{softplus}(-u_1)+\mathrm{softplus}(-u_2).$$

- 첫 번째 식은 C²-DPO의 L_c(식 8)와 같은 형태다. 두 번째 식은 SymMPO의 L_Pair(식 8)와 같다. [문헌-원문]
- **부등식:** $\sigma(a)\sigma(b)\le\sigma(a+b)$다. $(1+e^{-a})(1+e^{-b})\ge 1+e^{-(a+b)}$이기 때문이다. 따라서 모든 점에서 $\mathcal L_{Tw}\le\mathcal L_{ctx\text{-}DPO}$이고, **TwinPO는 문맥별 DPO 가능도를 완화한 것**이다.
- **식별 가능성:** 두 세계의 라벨을 독립적인 BT 선호로 보면 올바른 가능도는 문맥별 DPO다. 짝짓기 BT는 $u_1+u_2$만 식별하므로 정보를 버린다. [이론]

이 항등식에서 세 가지 결과가 나온다.

- **(a) 상쇄 반례.** $m_x=6$이고 $m_{x'}=1$이라고 하자. 즉 $x'$에서도 $y$를 선호하므로 $x'$에서는 틀렸다. 참조는 0으로 두고 β=1이다.
  - TwinPO 손실은 softplus(−5)=0.0067이다.
  - 문맥별 DPO 손실은 softplus(−6)+softplus(1)=0.0025+1.313이다.
  - **TwinPO는 한 세계가 틀린 상태를 거의 벌하지 않는다.**
  - 기울기 가중치도 공유된다. $\partial\mathcal L_{Tw}/\partial u_i=-\sigma(-(u_1+u_2))$다. 쉬운 세계의 margin이 커지면 어려운 세계도 기울기를 잃는다. 문맥별 DPO에서는 각 세계가 자기 가중치 $\sigma(-u_i)$를 받는다.
- **(b) 제3 답 반례.** $\Delta$는 $y$와 $y'$의 비율만 본다. 두 세계 모두 제3의 오답 $z$에 확률 질량 대부분을 줘도 $\mathcal L_{Tw}$는 변하지 않는다. 문맥별 DPO도 마찬가지다. 그래서 NLL 고정항은 필수다. 32번 문서는 이를 포함하고 있다. [이론]
  - 두 세계 모두 $\{y,y'\}$ 안에서 틀리는 경우, 즉 $m_x<0<m_{x'}$이면 $\Delta<0$이라 손실이 크다. 그 경우는 막힌다.
- **(c) "답 사전 편향 불변"의 범위.** 두 세계에 공통으로 후보 상수 $b$를 더하면 $u_1\to u_1+b$, $u_2\to u_2-b$가 된다.
  - TwinPO는 합에만 의존하므로 불변이다.
  - 문맥별 DPO는 불변이 아니다. 그러나 손실이 볼록하므로, $u_1=u_2$인 균형점에서는 $b$에 대한 기울기가 0이다.
  - CE는 불변이 아니다.
  - 따라서 이 성질은 **CE와의 차이**일 뿐 문맥별 DPO와의 차이가 아니다. 32번 5.6절의 예는 CE와만 비교했다.
  - 이 불변성은 장점이자 약점이다. 전역 답 편향을 **고칠 수도 없다**. 그래서 TwinPO는 정답 위치를 정해 줄 다른 항(NLL, 문맥별 DPO)이 반드시 함께 있어야 한다. C²-DPO도 L_c를 L_DPO(x)와 함께 쓴다(식 10). [이론 + 문헌-원문]

### 5.3 TwinPO가 실패 원인에서 자연스럽게 유도되는가

TPOUR식 전개(목적 → 실패 → 이유 → 새 목적 → 유도 → 기대)를 그대로 따라가 본다.

1. **기존 목적:** 문맥별 MLE.
2. **실패:** 인과 변수 $k$에 대한 둔감함.
3. **이유:** 지름길 $h_k$가 학습 분포에서 $R$과 거의 같으면 MLE 신호가 그 작은 질량에만 온다(32번 명제 1).
4. **새 목적:** 개입이 출력의 로그 오즈를 옮기는 양, 즉 이중 차분을 직접 키운다.
5. **유도:** 이것이 TwinPO다.

여기까지는 성립한다. [이론]

그러나 두 가지가 TwinPO의 특수성을 약하게 만든다.

- **(i) 이중 차분을 키우는 목적은 TwinPO만이 아니다.** 같은 쌍에 건 문맥별 DPO의 margin 합도 정확히 같은 이중 차분이다. NLL(CAD) 역시 갈리는 쌍에서만 신호를 받는다. TwinPO의 고유한 부분은 "sigmoid를 합 바깥에 하나만 씌운다"뿐이고, 5.2(a)에 따르면 이것은 정확도에 불리할 수 있다. [이론→가설]
- **(ii) v2 쌍에는 강한 지름길을 가르는 사례가 거의 없다.** `as_of_now` PIR 0, `stale` 0.024, `first_event` 0.053이다. [측정] 어떤 쌍 목적도 v2에서는 이 지름길들을 배제할 신호를 받지 못한다. 명제 1이 TwinPO 자체가 아니라 **데이터**에 대해 말한다는 뜻이다.

**결론:** "실패 → 이중 차분"까지의 논리는 타당하다. "이중 차분 → TwinPO"는 유일한 선택이 아니며, 문맥별 DPO보다 낫다는 이론적 근거는 없다. [이론]

### 5.4 결정적 선호와 TwinIPO [이론]

- 정답이 해석기에서 결정적으로 나오므로, BT 최적해는 $\Delta\to\infty$다. 이것은 Azar et al.(2024)이 지적한 DPO의 과최적화와 같은 구조다. 짝짓기를 하나의 "항목"으로 보면 IPO 유도가 그대로 적용되어 $(\Delta_\theta-\Delta_{ref}-\tfrac{1}{2\tau})^2$을 얻는다.
- TwinIPO는 정당하다. 다만 5.2(a)의 상쇄 문제는 TwinIPO에도 그대로 남는다. 합만 제약하기 때문이다.
- 상쇄를 없애려면 문맥별 IPO 두 개를 쓰면 된다. 그러면 결국 문맥별 방법으로 돌아간다.

### 5.5 무효과 항

| 대안 | 무엇을 묶나 | 타당성 |
|---|---|---|
| 전체 분포 불변(32번) | 유지 출력의 분포 전체 | **부적절.** [이론] ① 근거가 바뀌면 확신도가 합리적으로 바뀐다. 예: 컷오프가 앞당겨져 같은 답의 근거 일부가 사라지는 경우. ② LM에서는 바뀐 필드 뒤의 유지 필드가 다른 gold prefix에 조건화되므로 원래 같은 분포가 아니다 |
| 정답 라벨 불변 | 두 세계에서 유지 라벨을 맞힘 | NLL이 이미 한다. 추가 항이 필요 없다 [이론] |
| 로그 오즈 불변 | gold 대 경쟁 후보의 로그 오즈 차이를 0으로 | 확신도 변화를 막는다는 점에서 전체 분포 불변과 같은 문제가 있다. 범위만 좁다 |
| margin 기반 | 두 세계에서 gold가 경쟁 후보보다 margin 이상 높음 | **타당.** 정답 보존만 요구하고 확신도 변화는 허용한다 [이론] |
| NLL만 | — | 기준선 |

**선행연구** [문헌]:
- 유지되어야 할 쌍에서 출력 차이에 벌점을 주는 형태는 **Counterfactual Logit Pairing**(Garg et al., AIES 2019)이다. [기억]
- 분포 수준 불변은 Veitch et al.(NeurIPS 2021)이다. [기억]
- margin 일관성 제곱항은 SymMPO(식 9)에 있다. [원문]
- 무효과 항은 새 기여로 주장하기 어렵다.

**권고:** 전체 분포 불변을 빼고, margin 기반 항을 ablation 한 줄로만 둔다. LM에서는 출력 순서를 정할 때 유지 필드를 바뀐 필드보다 앞에 두면 prefix 문제가 줄어든다. [가설]

### 5.6 이론으로 보장되는 것과 실험으로 확인할 것

| 보장 [이론] | 확인할 가설 [가설] |
|---|---|
| 분배함수 소거(조건 충족 시) | TwinPO가 문맥별 DPO보다 TCC가 높다(이론상 반대일 수 있다) |
| 두 세계 공통 후보 상수에 불변 | TwinPO가 PIR은 낮추되 "바뀌었지만 오답"을 늘린다 |
| PIR·NSR > 0 ⇒ 그 쌍의 TCC 손실 | 쌍 학습이 처음 보는 개입 유형으로 일반화된다 |
| NLL 없이는 제3 답 붕괴를 막지 못한다 | margin 기반 무효과 항이 NSR을 줄인다 |

---

## 6. Validity of Selective Revision (Keep/Revise)

- **지금 정의:** 입력은 x′와 이전 결론 y(원본 세계의 gold)이고, 출력은 필드별 keep 또는 revise이며, 감독은 must_change/must_stay다.
  - 이것은 "정답이 바뀌었는가"를 맞히는 과제다.
  - 이전 결론이 gold이면 keep/revise는 사실상 PIR·NSR을 출력으로 바꾼 것이다. 그래서 **출력 형식**에 가깝다. [이론]
- **실제 기억 갱신과의 차이.** 모델이 저장한 판단이 틀렸다면, 정답이 그대로여도 그 판단은 고쳐야 한다. 그러므로 감독은 must_change가 아니라 **"저장된 판단 ≠ 새 정답"**이어야 한다. [이론]

**분리해야 할 조건**

| 조건 | 이전 결론 | 정답 감독 | 재는 것 |
|---|---|---|---|
| R1 Oracle | 원본 gold | 새 gold | 정정 반영(상한) |
| R2 현실 | 같은 모델의 원본 예측 | 새 gold | 실제 파이프라인 |
| R3 오염 | gold 일부를 일부러 틀리게 | 새 gold | 오답 교정. 보존 편향을 본다 |
| R4 순차 | 정정 2–3개가 차례로 도착 | 각 단계 gold | 누적 오류 |
| R5 재활성화 | 정정 후 과거 컷오프 질의 | as-known gold | 처음 문제의 (ii)·(iii) |

**공정한 비교**
- Full Re-solve와 Keep/Revise는 같은 입력을 받아야 한다(x′와 y를 모두 주거나, 둘 다 주지 않거나).
- 생성 토큰 수 예산도 같게 맞춘다.
- "바꾼 출력 수가 적다"는 계산 비용이 줄었다는 뜻이 아니다. LM은 어차피 문맥 전체를 읽는다. 비용을 주장하려면 실제 토큰과 시간을 재야 한다. [이론]

**지표**
- 유지: 바꾸면 안 되는 필드를 그대로 둔 비율. 이전 결론이 맞았던 필드에 한정한다.
- 정정 반영: 바뀌어야 하는 필드를 새 gold로 바꾼 비율. 오답에서 다른 오답으로 바뀐 경우는 실패로 센다.
- 오답 교정: R3에서 틀린 이전 판단을 고친 비율.
- 재활성화: R5의 과거 질의 정확도.
- 전체: 모든 필드를 맞힌 비율(TCC형).

---

## 7. Dataset and Evaluation Audit

### 7.1 v2 진단 [측정]

| 항목 | 결과 |
|---|---|
| family 분리 | 2,850 family 중 여러 split에 걸친 것은 0개 |
| 컷오프·정정이 있는 사례 | train, test_iid, test_ood_time 모두 16.7%(L6 한 수준) |
| twin 개입 | 사건 날짜 이동 하나뿐. 정정 대상 사건과 컷오프를 넘는 이동은 제외(`generator.counterfactual` 607–632행) |
| 바뀜:유지 | train 547:653, test_iid 138:162 |
| **표면 예측 가능성** | 원본 입력을 보지 않고 개입 메타데이터만 쓴 로지스틱 회귀(역할, 이동 크기, 방향, 규칙 수, 정정 유무)가 test_iid에서 바뀜/유지를 0.777로 맞힌다. 다수 답 기준은 0.54. 가장 큰 계수는 log 이동 크기(+1.43)다 (`/tmp/audit/surface.py`) |
| 검사기 독립성 | `checker.py`는 방법이 다른 독립 재유도다. 다만 의미 규약은 같은 문서에서 가져왔다. 예: 컷오프까지 기록된 마지막 주장이 이긴다, 엄격한 "앞선다", insufficient 규칙. 이런 의미 오류는 둘이 함께 틀린다 [측정+이론] |

### 7.2 v3 쌍 기저(T2·T4·T6) 검토

| 유형 | 바꾸는 원인 변수 | 바뀌어야 할 결론 | 유지되어야 할 결론 | 제거하려는 지름길 | 새로 생길 위험 |
|---|---|---|---|---|---|
| T2 컷오프 이동 | `known_at` | 컷오프를 넘는 기록에 의존하는 규칙·결정 | 나머지 | as_of_now | "컷오프가 움직이면 바뀐다". **무관한 기록만 넘는 무효 쌍**이 반드시 필요하다 |
| T4 조항 나열 결합 | 조항의 사건 하나를 다른 사건으로 교체 | 교체로 조항의 참·거짓이 바뀌는 버전의 후손 | 참·거짓이 그대로인 경우 | first_event, 결합 오류 | 교체 사건의 날짜 쪽(시행일 앞/뒤)만 보고 답할 수 있다 → 같은 쪽 교체를 무효 쌍으로 둔다 |
| T6 정정 | 정정 추가·삭제, 기록일을 컷오프 앞뒤로 이동 | 정정 대상이 읽히는 필드면 그 후손 | 무관한 필드의 정정 | stale | "정정이 있으면 바뀐다". 무관한 대상의 정정을 무효 쌍으로 둔다 |

**점검 항목**
- 정답 누출: 쌍의 두 사례는 같은 family이고 같은 split이므로 split 간 누출은 없다. [측정]
- 표면 단서: v2에서 0.777이므로 v3는 **결정적 쌍과 무효 쌍의 이동 크기·역할 분포를 맞춰야** 한다. [측정→권고]
- 어려운 쌍 선택의 편향: 33번 문서대로 평가에는 균등 표본과 선택 표본을 따로 보고한다.
- CAD와 TwinPO의 공정 비교: 같은 쌍, 같은 step 수, 같은 참조 모델을 쓴다(9절).
- 처음 보는 개입 유형: T3·T4를 학습에서 빼고 시험에만 둔다.

**T0(12/13) 대체 조건** [권고]
1. 검사기 불일치 0건.
2. 유형마다 결정적 쌍과 무효 쌍이 50:50이고 이동 크기 분포가 같다. 두 표본 KS 검정의 p > 0.1로 본다.
3. 표면 로지스틱 회귀(7.1과 같은 특징)가 다수 답 + 0.05 이하.
4. 표적 지름길의 v3 PIR이 0.3 이상: T2 쌍에서 `as_of_now`, T6에서 `stale`, T4에서 `first_event`.
5. 같은 사례 안에 기준 시점이 다른 질의 쌍(2.3의 (ii))과 컷오프가 다른 질의 쌍(iii)이 있다.

---

## 8. Revised Proposed Method

### 8.1 선택지 비교

| | A. TwinPO를 main으로 유지 | B′. 문제 재정의 + 쌍 학습 비교 (권고) | C. 상태 구성 감독 + 쌍 |
|---|---|---|---|
| 이론적 타당성 | 약함: 5.2 상쇄, 문맥별 DPO와 차별되는 이론 없음 | 중간: 원리는 "갈리는 개입 쌍에서 이중 차분을 학습"이고, 목적함수는 비교 대상 | 중간–강함: 증거(조항 전사 병목)와 직접 맞음 |
| 신규성 | **목적함수 형태가 C²-DPO L_c와 같고, twin 구성은 SymMPO에 있다** [문헌-원문, 4.5] | 문제(유효 시간 × 기록 시간 × 소급 정정, 4.7), 쌍 기저, 진단, 조건부 지표, sigmoid 하나 대 둘 비교(선행연구에 없음) | TG-LLM(텍스트 → 시간 그래프)과 가깝다. 차별점은 bitemporal 상태와 정정 |
| 검증 가능성 | 높음. 다만 결과가 이론과 반대로 나올 위험 | 높음. 어느 결과가 나와도 논문이 된다 | 중간. 상태 스키마 직렬화가 필요하다 |
| 계산 | 1.7B 3조건 × 3 seed | 같다 | 상태 출력이 길어 토큰 2–3배 |
| 일정 위험(ARR 1/4) | 중간 | **낮음** | 높음 |

### 8.2 권고안 B′의 구성
1. **문제:** bitemporal 믿음 수정. 시스템은 세 가지를 해야 한다.
   - (i) 현재 질의에는 현재 지식을 쓴다.
   - (ii) 과거 기준 질의에는 과거 지식을 다시 쓴다.
   - (iii) 소급 정정을 반영하되 정정 전 as-known 판단을 보존한다.
   - 그리고 영향받는 결론만 고친다.
2. **데이터:** JTD v3 = v2 + T2·T4·T6 + 같은 사례 안의 기준 시점 쌍과 컷오프 쌍(TimelineGen E2·E4를 JTD로 옮김). TimelineGen과 공개 기억 벤치마크(AToKe, MemConflict 등)는 외부 검증으로 쓴다.
3. **진단(주 기여 1):** 개입 유형별 민감도 프로파일과 정확도 조건부 지표(TCC). LLM-execute 조건으로 읽기와 계산을 분리한다.
4. **학습(주 기여 2, 분석형):** 같은 쌍과 같은 예산에서 SFT, CAD, 문맥별 DPO, TwinPO, TwinIPO를 비교한다. 5.2의 항등식과 상쇄를 이론 결과로 제시하고, 실험으로 어느 쪽이 맞는지 판정한다.
5. **선택적 수정:** 6절의 R1–R5로 평가한다. 방법이 아니라 평가 프로토콜로 제시한다.

---

## 9. Minimal Falsification Experiments

**F0. 문제가 실재하는가 (추론만, GPU 2–3시간, 학습 전 필수 관문)**
- F0a: P1 llm 단계 예측(extract, guided, staged)에서 test_iid와 OOD 쌍의 PIR, NSR, TCC를 CPU로 다시 계산한다.
- F0b: Qwen3-8B와 Qwen3-1.7B의 direct와 CoT를 전체 split에서 실행해 같은 지표를 얻는다.
- F0c: LLM-execute 조건. gold 구조와 규칙 설명을 주고 답만 내게 한다.
- F0d: 지름길 일치율을 $h_k\neq R$인 사례에 한정하고, 무작위 오답과의 일치율을 대조로 둔다.
- **반증 조건:** 컷오프·정정 사례(L6)에서 LLM의 TCC가 같은 수준의 다른 사례와 다르지 않고, F0c에서 정확도가 0.9를 넘는다. 이 경우 "읽기 실패" 가설이 남고, bitemporal 고유의 실패는 반증된다.

**F1. 데이터 관문:** 7.2의 T0 대체 조건 1–5(CPU).

**F2. 학습 비교 (0.6B 격자 → 1.7B, 3 seed)**
- 공통 조건: 같은 쌍, 같은 토큰 예산, 같은 참조 모델(1단계 CAD).

| 비교 | 분리하는 것 |
|---|---|
| SFT(원본) vs CAD(원본+쌍) | 쌍 데이터의 효과 |
| CAD vs CAD + 같은 step의 추가 NLL | 학습량 |
| 문맥별 DPO vs TwinPO | 합 sigmoid(결합)의 효과. 5.2의 예측 |
| 문맥별 DPO + margin 불변 vs TwinPO + margin 불변 | 무효과 항과 결합의 상호작용 |
| TwinPO vs 맞춘 무작위 짝(다른 family의 같은 변화 패턴 쌍) | 최소 쌍 구조의 효과 |
| TwinPO vs TwinIPO | 결정적 선호 과최적화 |
| SymMPO식(L_Pair ± margin 제곱항) vs C²-DPO식(L_DPO(x)+L_DPO(x′)+L_c) vs TwinPO | 선행 목적함수와의 공정 비교. 같은 쌍, step 수, β |

- 진단 지표로 각 세계의 정확도를 따로 보고, **$u_1+u_2>0$이면서 $\min(u_1,u_2)<0$인 쌍의 비율(상쇄 비율)**을 보고한다.

- **주 지표:** TCC(두 세계 모두 정답).
- **보조 지표:** PIR, NSR, "바뀌었지만 오답", IID joint, OOD joint, 처음 보는 개입 유형.

**F3. 선택적 수정:** Full Re-solve vs Keep/Revise를 R1–R5에서 비교한다. 입력과 토큰 예산은 같게 맞춘다.

**T1(재설계) 통과 조건**
- TwinPO 또는 선택된 쌍 목적이 CAD보다 OOD TCC가 높다(3 seed, family bootstrap 95% 구간이 0을 넘음, Holm 보정).
- 같은 목적이 문맥별 DPO보다 낮지 않다.
- NSR 증가 ≤ 0.02, IID 하락 ≤ 1점.
- 단일 seed 결과는 탐색 관문으로만 쓴다.

**외부 벤치마크**
- 같은 기반 모델끼리만 비교한다.
- 평가 데이터로 추가 학습했는지 표에 표시한다.
- 지금 결과 중 MemConflict와 MINTEval은 규칙 채점 coverage가 약 0.5라 최종값이 아니다. [측정: `experiments/benchmarks/results-Qwen3-8B-legacy-qa-v3-none.md`]

---

## 10. Go/No-Go Decision

| 결정 | 판정 | 근거 |
|---|---|---|
| "Temporal Knowledge Collapse"를 문제 이름으로 | **No-Go** | 2.1, 1절의 AToKe 문맥 결과 |
| C1(읽기·연결 실패)을 지금 근거로 | **No-Go** | 3절, 실행기 혼동 |
| TwinPO를 main 방법으로(A) | **No-Go** | 5.2·5.3 |
| 무효과 항(전체 분포) | **No-Go** | 5.5 |
| Keep/Revise를 방법으로 | **보류.** 평가 프로토콜로는 Go | 6절 |
| B′(문제 재정의 + 쌍 학습 비교) | **조건부 Go** | F0과 F1 통과가 조건 |
| C(상태 구성 감독) | F0c 결과가 "읽기 실패"이면 B′의 한 비교 조건으로 추가 | |
| ACL 2027 테마 트랙 제출 | **No-Go**. 일반 트랙 권고 | 4.1 |
| 실패 ①을 "최신값 쏠림"으로 주장 | **보류**. DKI의 반대 방향 결과와 맞춰 보기 전까지 | 4.3 |
| 컷오프 준수(ex-ante)를 새 문제로 주장 | **No-Go**. ExAnte(EACL 2026)가 정의했고 TCFT가 학습까지 했다 | 4.6b |
| "정정이 닿는 결론만 고치고 나머지는 보존"을 쌍으로 감독·평가 | **Go**. 두 갈래가 아직 합쳐지지 않았다 | 4.7 |
| TCFT를 외부 기준선으로 포함 | **필수** | 4.6b |

**처음 문제와 제안 방법의 연결은 지금 충분히 강하지 않다.**
- 연결을 강하게 하는 것은 새 손실이 아니다. 두 가지가 필요하다.
  1. 데이터가 처음 문제의 세 능력을 실제로 재는 것(v3 + E2·E4형 쌍)
  2. LLM 자체에서 그 실패를 측정하는 것(F0)
- F0에서 LLM이 컷오프·정정 쌍에 둔감하지 않다면, 처음 문제는 LLM 문맥 추론의 문제가 아니라 **기억·갱신 시스템의 문제**다(TimelineGen과 `mem_*` 결과). 그 경우 논문은 기억 시스템 쪽으로 다시 세워야 한다.

---

## 11. 수정된 논문 구성안 (B′, F0·F1 통과를 가정)

**제목 후보:** *As-of Belief Revision: Diagnosing and Training Language Models to Revise Only What a Correction Changes*

**Introduction**
1. **배경.** LLM 기반 시스템은 개정되는 규정, 정정되는 기록, 갱신되는 기억 위에서 판단한다.
2. **필요한 능력.** 바른 시스템은 세 가지를 해야 한다.
   - (i) 현재에는 현재 지식을 쓴다.
   - (ii) 과거 기준에는 과거 지식을 다시 쓴다.
   - (iii) 소급 정정은 반영하되 정정 전에 알 수 있던 것을 보존한다.
   - 그리고 정정이 닿지 않는 결론은 바꾸지 않는다.
3. **기존 평가의 공백.** 기존 평가는 단일 시점 검색, 파라미터 충돌, 기억 QA를 따로 본다. 관측 시점과 정정을 함께 감독하는 공개 데이터는 없다(G1 감사, Tab 1).
4. **진단 결과.** 개입 쌍으로 LLM의 실패를 개입 유형별 민감도와 쌍 정확도로 잰다. 실패가 어디서 나는지(읽기, 계산, 시점 적용)를 LLM-execute 조건으로 가른다. [F0 결과]
5. **학습 신호의 문제.** MLE는 학습 분포에서 해석기와 거의 일치하는 지름길을 가를 신호를 받지 못한다. 쌍이 지름길과 갈려야 한다(명제 1과 쌍 기저).
6. **학습 원리 비교.** 쌍 학습 목적들을 하나의 이중 차분으로 통일한다. 결합형(TwinPO)과 문맥별 목적의 차이를 이론(상쇄)과 실험으로 보인다.
7. **기여.**
   - ① 문제 정의와 v3 쌍 기저
   - ② 진단 프로토콜과 조건부 지표
   - ③ 쌍 학습 목적의 이론·실험 비교
   - ④ 선택적 수정 평가 프로토콜

**Related Work**
각 단락은 "무엇을 했나 → SOOK과 무엇이 다른가(유효 시간 × 기록 시간, 소급 정정, 쌍 감독)"로 끝낸다.
- **As-of and cutoff-constrained reasoning (가장 가까운 선행):** ExAnte, TCFT, Scaling Point-in-Time LMs. 여기서 SOOK의 차이(기록 시간 축, 소급 정정, 보존 지표)를 명시한다.
- **Temporal reasoning and temporal QA:** SituatedQA, TimeQA, TempReason, TGQA/TG-LLM, Complex-TR, ALTER(서술 순서 지름길), ChronoScope(present-day drift), Stale-Document Poisoning, FiscalQA.
- **Temporal knowledge conflict and updating:** Wallat et al.(Findings ACL 2026), PTC, DKI(반대 방향 편향과의 관계를 명시), RAG or Learning?/Chronos, AToKe, CHRONOEXPERT·TRACE(파라미터 편집의 덮어쓰기와 보존), PARALLELEVENTS, Detecting Outdated Knowledge, Dhingra et al.
- **Belief revision and memory updating:** AGM-Bench, Retraction, Belief-R, Resist/Update/Reject, MemConflict, MINTEval, MEME, LongMemEval, MemoryAgentBench, Useful Memories Become Faulty(순차 갱신 저하), bitemporal 기억 저장소.
- **Learning from counterfactual pairs:** CAD, contrast sets, gradient supervision, CLP, counterfactual invariance, Joshi & He, TODAY.
- **Paired-context preference optimization:** DPO, IPO, **C²-DPO**, **SymMPO**, mDPO, ChartCF, SCOPE, JPO, RPO, Context-DPO.
- **Temporal retrieval (차이점 서술용):** TPOUR, TEMPS.

**Method**
- 3.1 Bitemporal case: 유효 시간, 기록 시간, 컷오프, 정정. 해석기 $R$과 인과 변수 집합.
- 3.2 Intervention basis(T1–T6)와 E2·E4형 질의 쌍. 결정적·무효 균형, 표면 단서 통제.
- 3.3 Metrics: PIR, NSR, TCC와 그 관계(TCC_change ≤ 1−PIR), "바뀌었지만 오답".
- 3.4 Learning from twins:
  - CAD
  - 문맥별 DPO
  - TwinPO(항등식 $\mathcal L_{Tw}=\mathrm{softplus}(-(u_1+u_2))$, 상쇄 명제)
  - IPO 변형
  - margin 불변 항
- 3.5 Selective revision protocol: R1–R5.

---

## 부록 A. 재현

- `/tmp/audit/pairs.py`: 지름길 기준선의 쌍 지표(PIR, NSR, TCC, 바뀌었지만 오답). `baselines.jtd_baselines.predict`를 그대로 쓴다.
- `/tmp/audit/surface.py`: 바뀜/유지의 표면 예측.
- Wilson 구간과 McNemar 정확 검정: 3절의 수치(n=40).

## References

각 항목 끝에는 확인 수준을 적었다. 확인 수준의 뜻은 4절 머리말과 같다. "미표기"는 해당 페이지에 학회가 적혀 있지 않다는 뜻이다. **학회 이름은 투고 전에 Anthology나 OpenReview에서 다시 확인해야 한다.**

**시간 추론, 충돌, 갱신**
- Atri, Johnson, Hartvigsen. *Evaluating Temporal Consistency in Multi-Turn Language Models (ChronoScope).* arXiv 2604.23051, 2026. github.com/yashkumaratri/ChronoScope. 초록
- Ahmed, Galke Poech, Röttger. *Stale-Document Poisoning: When Outdated Retrieval Overrides Correct Model Answers.* arXiv 2609.31342, 2026. 초록
- Qiao et al. *Diagnosing Retrieval Bias Under Multiple In-Context Knowledge Updates in LLMs (DKI).* arXiv 2603.12271, 2026. 초록
- Wallat, Nejdl, Sikdar. *When Facts Change: Temporal Knowledge Conflict Resolution in LLMs.* Findings of ACL 2026, 2026.findings-acl.103. 초록(Anthology)
- Hossain et al. *Right Knowledge, Wrong Answer: Parametric Temporal Conflict (PTC).* arXiv 2606.20959, 2026. 초록
- Liu, Cao, Li. *RAG or Learning? LLM Adaptation under Continuous Knowledge Drift.* Findings of ACL 2026, 2026.findings-acl.546. 초록(Anthology)
- van Adrichem et al. *Do Language Models Consistently Encode the Current Year?* arXiv 2608.15507, 2026. 초록
- Yin et al. *History Matters: Temporal Knowledge Editing in LLMs (AToKe).* arXiv 2312.05497. AAAI 2024. 이전 노트, 학회는 기억
- Li, Jin, Song et al. *CHRONOEXPERT: A Temporal Mixture-of-Experts for Knowledge Editing in Large Language Models.* Findings of EMNLP 2026, pp. 38943–38959, 2026.findings-emnlp.1823. 원문(요약 도구 경유)
- Liu, Xie, Wong. *TRACE: A Fine-Grained Benchmark for Temporal Reasoning and Chronological Knowledge Editing over LLMs.* Findings of EMNLP 2026, 2026.findings-emnlp.1045. 검색 결과
- Liu, Wei, Shi, Li, Zhang, Dhillon, Mei. *ExAnte: A Benchmark for Ex-Ante Inference in Large Language Models.* EACL 2026 (Volume 1: Long Papers), pp. 1551–1571, 2026.eacl-long.72. arXiv 2505.19533. 초록 + Anthology
- Ding, Wu, Luo, Liu, Yuan, Wang. *Teaching Large Language Models When Not to Know: Learning Temporal Critique for Ex-Ante Reasoning (TCFT).* arXiv 2605.14636. NeurIPS 2026 이벤트 목록에 제목이 있다. 채택 여부는 미확인. 코드 github.com/oceanoceanna/TCFT_2026. 원문
- Zheng, Shao, Ritter, Xu. *Parallel Universes for Temporal Evaluation and Knowledge Updating in LLMs (PARALLELEVENTS, SYNAPSE).* NeurIPS 2026 main, arXiv 2609.00184. 초록
- Kelly, Malamud, Schwab, Xu. *Scaling Point-in-Time Language Models.* NeurIPS 2026, arXiv 2607.11889, NBER WP 35247. 초록
- Zhou, Li. *ALTER: An Allen's Algebra-Based Evaluation Framework for Temporal Reasoning of LLMs.* NeurIPS 2026, poster/139265. 초록
- Elbadry, Heakl, Zhang, Bouch, Wang, Nakov, Xie. *Detecting Outdated Knowledge in Large Language Models.* NeurIPS 2026, poster/149138. 코드 github.com/mbzuai-nlp/geometry-of-staleness. 초록
- Zhang, Lin, Wu, Sun, Li, Li, Peng. *Useful Memories Become Faulty When Continuously Updated by LLMs.* NeurIPS 2026 목록, arXiv 2605.12978. 코드 github.com/DylanZSZ/Memory-Collapse-Eval. 초록
- Ishmam, Marino. *TimeWarp: Evaluating Web Agents by Revisiting the Past.* NeurIPS 2026, poster/139159, arXiv 2603.04949. SOOK과 무관(웹 UI 변화). 초록
- Dhingra et al. *Time-Aware Language Models as Temporal Knowledge Bases.* TACL 2022. 기억
- Cohen et al. *Evaluating the Ripple Effects of Knowledge Editing.* TACL 2024. 기억
- Xiong, Payani, Kompella, Fekri. *Large Language Models Can Learn Temporal Reasoning (TG-LLM).* ACL 2024. 이전 노트
- Tan, Ng, Bing. *Towards Benchmarking and Improving the Temporal Reasoning Capability of LLMs (TempReason).* ACL 2023. 기억. *Complex-TR.* arXiv 2311.09821. 이전 노트
- Feng et al. *Generic Temporal Reasoning with Differential Analysis and Explanation (TODAY).* ACL 2023, 2023.acl-long.671. 초록(Anthology)
- Zhang & Choi. *SituatedQA.* EMNLP 2021. Chen et al. *TimeQA.* NeurIPS 2021 D&B. 기억
- Cymbler, Guez, Fabre. *Temporal Misgrounding in Legal RAG (FiscalQA Pro).* arXiv 2608.09393. 이전 노트
- Bae. *LexTemporis.* arXiv 2611.24055. 이전 노트

**믿음 수정과 기억**
- Jenkins. *AGM-Bench: Do LLMs Revise Beliefs Rationally?* ICLR 2026 Workshop on Logical Reasoning of LLMs. openreview.net/forum?id=2s1BujG84C. 초록
- Park, Lim, Choi. *Do Language Models Rethink After Retraction?* arXiv 2611.37980, 2026. 초록
- Yang, Yeung. *Resist, Update, Reject.* arXiv 2609.22359. 원문. 날짜가 ID와 맞지 않음
- Wilie et al. *Belief-R.* arXiv 2406.19764. EMNLP 2024. 학회는 기억
- Tao et al. *MemConflict.* arXiv 2605.20926. Lee et al. *MINTEval.* arXiv 2605.18565. Jung et al. *MEME.* arXiv 2605.12477. 초록
- Wu et al. *LongMemEval.* ICLR 2025. Hu, Wang, McAuley. *MemoryAgentBench.* arXiv 2507.05257. 기억
- Niksarli, Baheti. *A Graph-Native Bitemporal Memory Store for Conversational AI Agents.* arXiv 2607.26520. 초록. Rasmussen et al. *Zep.* arXiv 2501.13956. 기억

**Knowledge collapse(용어 충돌)**
- Peterson. *AI and the Problem of Knowledge Collapse.* arXiv 2404.03502, 2024. 기억
- Wright et al. *Epistemic Diversity and Knowledge Collapse in LLMs.* arXiv 2510.04226. 초록
- ACL 2027 First Call for Papers. aclweb.org/portal/content/acl-2027-first-call-papers. 초록(저장본)

**반사실 쌍과 선호 최적화**
- Rafailov et al. *Direct Preference Optimization.* NeurIPS 2023. Azar et al. *A General Theoretical Paradigm to Understand Learning from Human Preferences (IPO).* AISTATS 2024. 기억
- Ko et al. *Context Blindness in DPO: Context-Calibrated Preference Optimization (C²-DPO).* arXiv 2608.12158. github.com/mlvlab/C2-DPO. 원문
- Liu et al. *Theory-Consistent Symmetric Multimodal Preference Optimization (SymMPO).* arXiv 2506.11712. NeurIPS 2025. 원문, 학회는 검색 결과
- Wang et al. *mDPO: Conditional Preference Optimization for MLLMs.* arXiv 2406.11839. 원문, 학회 미확인
- *ChartCF.* arXiv 2605.10855. *SCOPE.* arXiv 2608.06377. *Abductive Preference Learning.* arXiv 2510.09887. *RPO.* arXiv 2402.10958. *Context-DPO.* arXiv 2412.15280. 원문
- Bansal et al. *Joint Preference Optimization (JPO).* Findings of ACL 2025, 2025.findings-acl.39. 원문 + Anthology
- Kim et al. *Temporal Preference Optimization for Unsupervised Retrieval (TPOUR).* ICML 2026. 원문(로컬 PDF)
- Kaushik, Hovy, Lipton. *Counterfactually-Augmented Data.* ICLR 2020. Teney et al. *Gradient Supervision.* ECCV 2020. Veitch et al. *Counterfactual Invariance.* NeurIPS 2021. Garg et al. *Counterfactual Logit Pairing.* AIES 2019. Joshi & He. ACL 2022. Gardner et al. *Contrast Sets.* Findings EMNLP 2020. 기억

**저장소 근거**
- `evaluation/jtd_llm.py`(`oracle_clause`, `run`)
- `baselines/jtd_baselines.py`(`METHODS`, `predict`)
- `benchmarks/joint_dependency/generator.py`(`counterfactual`, 604–640행)
- `checker.py`
- `evaluation/joint_metrics.py`(약 108행 TCC)
- `experiments/ctd/smoke-gpu-a100-1208.md`(37–42행)
- `experiments/benchmarks/results-Qwen3-8B-legacy-qa-v3-none.md`
- `docs/protocol.md`
- `docs/35-research-map.md`. 32·33번(TwinPO 재설계·계획)은 저장소가 아니라 프로젝트 문서 `claude/experimental-design/`에 있다.
- 커밋 `111aa42`(feature/priorities-1209)
