# 37. 진단과 학습: Selective Impact Revision (SIR) 설계와 실행 계획 (2026-12-10)

> 36번 감사 이후의 연구 방침(12/10 사용자 결정)을 코드로 옮긴 문서다. 최초성은 주장하지 않는다. 기존 시간 추론과 믿음 수정 연구가 따로 다룬 실패가 결합 조건에서 어떻게 나타나는지 진단하고, 그 진단에서 학습 방법을 도출해 검증한다.
>
> **코드:** 브랜치 `feature/diagnose-and-train`
> - 진단: `benchmarks/diagnostics.py`, `evaluation/{diagnose,factorial,atoke_pairs}.py`
> - 데이터: `benchmarks/joint_dependency/factorial.py`, `src/sook/lm/data.py`
> - 학습: `src/sook/lm/{objectives,train,evaluate}.py`
> - 실행: `experiments/lm/run.sh`
>
> **표기:** [측정] 코드·결과로 확인 · [이론] 유도 · [가설] 실험으로 확인할 것

## 1. 문제와 연구 질문

**문제 정의(논문용).** We investigate selective belief revision under temporal constraints, where language models must revise conclusions affected by newly available evidence while preserving unaffected conclusions and prior knowledge states.

| RQ | 질문 | 검증 |
|---|---|---|
| RQ1 | 시간 조건에서 LLM은 수정할 판단과 보존할 판단을 정확히 구분하는가? | 공개 벤치마크(ExAnte, Belief-R, ALTER, AToKe 재분석) + JTD 2×2 |
| RQ2 | 실패는 어느 과정에서 생기는가? (시간 표현, 의존 관계, 추론, 수정 메커니즘) | P1 전사 분석, 오라클 읽기(solve), ALTER hints/explicit/shuffled, 2×2 상호작용 |
| RQ3 | 학습 메커니즘이 선택적 판단 수정을 개선하는가? | JTD IID·구조적 OOD(필수), 공개 벤치마크(선택) |

외부 일반화는 성공 조건이 아니다. **자체 데이터셋의 구조적 OOD는 필수다**(미학습 규칙 역할, 깊이, 연산자, 시간대, 항 수). 자체 데이터 과적합 여부는 Limitation으로 넘기지 않는다.

## 2. 진단 (RQ1, RQ2)

### 2.1 공개 벤치마크 (데이터가 공개된 것만)

| 벤치마크 | 재는 것 | 조건 | 지표 |
|---|---|---|---|
| ExAnte QA (EACL 2026, TCFT 공개본) | 컷오프 이전 정보만 쓰기 | 같은 사건, 컷오프가 사건 전(보류해야 함)과 후(날짜를 답해야 함) | leakage, 보류, after 정답, **쌍 균형 정확도**(억제와 보존의 구분) |
| Belief-R (EMNLP 2024) | 새 전제에 따른 갱신과 유지 | direct, CoT | update / maintain 정확도(t 단계 정답 조건부), BREU |
| ALTER (NeurIPS 2026 E&D) | 복합 시간 관계 추론, 깊이 1–60 | hints(암묵 서술), explicit(명시 관계 = 오라클 읽기), shuffled(순서 단서 제거) | 깊이별 GOD·CSD 정확도 |
| AToKe 재분석 (기존 예측) | 과거 질문에 최신값(recency), 갱신 질문에 옛값(staleness) | 기존 6개 방법 | 쌍 결과 분포 |

- Retraction(Park et al.)과 AGM-Bench(Jenkins)는 데이터가 공개되어 있지 않다. 그래서 Belief-R로 대체했다. [측정: 두 논문 페이지에 코드·데이터 링크 없음]
- ExAnte 공개본의 test 사건 177개는 모두 train에도 있다. 우리는 평가만 하므로 문제가 없지만, TCFT 수치를 인용할 때는 이 점을 명시한다. [측정]
- **ALTER explicit 대 hints:** 읽기와 추론을 가르는 외부 대조다. JTD의 solve 대 direct와 같은 역할을 한다. ALTER 논문은 "언어 이해보다 논리 상호작용이 병목"이라고 보고했다. 우리 P1은 "조항 구조 읽기가 병목"이었다. 두 결과가 같은 모델에서 어떻게 나오는지 직접 비교한다(RQ2).

### 2.2 JTD 오라클 읽기 (`jtd_llm --modes solve solve_cot`)
- 사건 텍스트 대신 gold 구조(JSON)를 주고 모델이 직접 답한다. 계산은 실행기가 아니라 LLM이 한다.
- direct·cot와의 차이 = 읽기 비용, solve의 오류 = 추론 비용이다. 36번 3절에서 지적한 "실행기 혼동"을 없앤 조건이다.

### 2.3 2×2 요인 설계 (`benchmarks/joint_dependency/factorial.py`)

한 base case에서 기록이 모두 같은 네 변형을 만든다.

| | R=0: 정정 C1이 기존 날짜를 다시 기록 | R=1: 정정 C1이 새 날짜 |
|---|---|---|
| **T=0: 모든 기록 사용** | C00 일반 추론 | C01 일반 믿음 수정 |
| **T=1: 컷오프 K까지의 기록** | C10 시간 조건 추론 | C11 시간 + 수정 |

- 차이는 정정의 값과 질의의 컷오프 줄, 두 군데뿐이다. 규칙 구조, 사건 수, 문맥 길이가 같다.
- K는 읽히는 사건 하나의 기록을 가린다. 그래서 T=1이면 항상 답이 달라진다.
- C1은 family 절반에서 K 이전에 기록되어 적용되고, 나머지 절반에서 K 이후에 기록되어 무시해야 한다. 이것이 bitemporal 보존이다.
- **검사:** C01≠C00, C10≠C00, C11≠C10은 C1이 K 이전에 기록될 때만 성립해야 한다. 정답은 resolver가 만들고 독립 checker가 다시 유도한다.
- **규모:** train 600, dev 150, test 300 family. 구조적 OOD 5종(depth, ops, roles, time, arity)은 각 150 family이고, 각 family는 4 case다.
- **지표**
  - 칸별 오류율 $E_{ij}$
  - 상호작용 $I=E_{11}-E_{10}-E_{01}+E_{00}$
  - R=1에서 바뀔 출력의 revise와 유지할 출력의 preserve
  - **leaked**: C11에서 K 이후에 기록된 정정을 적용해 버린 출력의 비율
  - 모두 family bootstrap 95% 구간과 함께 낸다.

**지름길 기준선의 서명** (CPU, `f-test` 300 family) [측정]

| 지름길 | E00 | E01 | E10 | E11 | I | revise(T1) | preserve(T1) | leaked |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| oracle | 0.0 | 0.0 | 0.0 | 0.0 | +0.0 | 100.0 | 100.0 | 0.0 |
| as_of_now (컷오프 무시) | 0.0 | 0.0 | 100.0 | 93.7 | −6.3 | 96.2 | 30.4 | **93.9** |
| stale (정정 무시) | 0.0 | 100.0 | 0.0 | 50.0 | −50.0 | **0.0** | 100.0 | 0.0 |
| latest_version | 95.0 | 86.3 | 100.0 | 97.0 | +5.7 | 45.8 | 14.3 | 40.8 |
| single_anchor | 83.0 | 79.0 | 88.7 | 88.0 | +3.3 | 50.5 | 30.3 | 29.6 |
| independent | 50.0 | 39.3 | 53.7 | 40.3 | −2.7 | 93.4 | 80.6 | 7.8 |
| first_event | 8.0 | 7.0 | 11.0 | 9.0 | −1.0 | 96.7 | 97.0 | 1.7 |

- 지름길마다 다른 서명을 남긴다. 컷오프를 무시하는 독해기는 T=1 전체에서 틀리고 기록 이후 정정을 94% 적용한다. 정정을 무시하는 독해기는 R=1에서 틀린다. 그래서 LLM의 실패가 어느 쪽인지 칸 패턴만으로 가를 수 있다.
- 한 가지 기제만 있는 실패는 $I\le 0$이다. 표에서는 latest_version과 single_anchor만 +3~6이다.
- **$I>0$**(두 조건이 함께일 때 더 실패)이 LLM에서 유의하게 나오면, 결합 문제를 따로 연구할 근거가 된다. 나오지 않으면 그것도 결론이다. [가설]

## 3. 방법: Selective Impact Revision (SIR)

### 3.1 진단에서 방법으로
선택적 수정의 오류는 두 종류로 나뉜다.

$$\text{err}(x\to x')=\underbrace{\textstyle\sum_{f\in C}\mathbb 1[\hat y'_f\neq y'_f]}_{\text{수정 실패(under-revision)}}+\underbrace{\textstyle\sum_{f\in S}\mathbb 1[\hat y'_f\neq y'_f]}_{\text{과잉 수정(over-revision)}}$$

여기서 $C$는 개입이 바꾸는 출력, $S$는 그대로인 출력이다. 진단 서명에 따르면 수정 실패(stale형)와 과잉 수정·누출(as_of_now형)은 서로 다른 인과 변수를 무시해서 생긴다. 그러므로 학습 신호도 두 항을 **따로** 겨냥해야 한다.

### 3.2 구성 요소

쌍 $(x,x')$은 같은 family에서 개입 하나만 다른 두 세계다. v2 twin(사건 날짜), 2×2의 R 쌍(정정), T 쌍(컷오프)이 여기에 해당한다.

1. **NLL**: 두 세계의 gold에 대해 건다. 모든 조건에 공통이다.
2. **Revise: 세계별 DPO** ($C\neq\emptyset$일 때)
   - $\mathcal L_{rev}=\tfrac12[\mathrm{softplus}(-u_1)+\mathrm{softplus}(-u_2)]$
   - $u_1=\beta[(\log\pi(y|x)-\log\pi_{ref}(y|x))-(\log\pi(y^{x'}|x)-\log\pi_{ref}(y^{x'}|x))]$이고, $u_2$는 역할을 바꾼 것이다.
   - [이론] 두 세계의 라벨을 독립 BT 선호로 보면 이것이 정확한 우도다. TwinPO $\mathrm{softplus}(-(u_1+u_2))$는 $\sigma(a)\sigma(b)\le\sigma(a+b)$ 때문에 이 우도를 완화한 것이고, 한 세계의 큰 margin이 다른 세계의 오답을 가린다(36번 5.2). 그래서 SIR은 세계별 DPO를 쓰고, TwinPO는 비교군으로 둔다.
3. **Preserve: 지름길 음성에 대한 DPO**
   - 세계 $w$의 음성은 지름길 $h_k(w)$의 답 중 **$S$에 속한 출력만** 바꾼 답이다. 나머지는 gold로 둔다.
   - $\mathcal L_{pres}=\mathrm{softplus}(-\beta[(\log\pi(y|w)-\log\pi_{ref}(y|w))-(\log\pi(\tilde y_k|w)-\log\pi_{ref}(\tilde y_k|w))])$
   - [이론] twin 음성만으로는 $S$의 출력이 chosen과 rejected에서 같은 값이다. 그래서 대조 기울기가 거의 없고, null 쌍($C=\emptyset$)에서는 0이다. 과잉 수정은 바로 이 출력들에서 생긴다.
   - 지름길 라이브러리는 각각 인과 변수 하나를 무시한다. as_of_now는 컷오프, stale은 정정, latest_version은 버전 선택, single_anchor는 기준 사건, independent는 조항, first_event는 나열 결합을 무시한다. 그래서 음성은 실패 유형별로 그럴듯한 오답이다(TPOUR의 hard negative와 같은 역할).
   - null 쌍에서도 이 항은 학습 신호를 준다. 비교군은 null 쌍에서 NLL만 받는다.
4. **Impact 텍스트**: 답 앞에 영향 집합을 먼저 쓰게 한다. 영향 집합은 사용 가능한 정정마다 바꾸는 출력(resolver의 propagation)과, 컷오프가 바꾸는 출력(모든 기록 대 컷오프까지의 기록)이다.
   - [이론] $p(y|x)=\sum_I p(I|x)\,p(y|I,x)$에서 $I$는 resolver가 결정한다. $I$를 감독하면 "어떤 증거가 어떤 결론을 바꾸는가"라는 의존 구조를 답과 별도로 학습시킨다.
   - TCFT의 비평 학습과 같은 계열이지만, 비평 대상이 누출이 아니라 **영향 범위**다. 비평문은 GPT 교사가 아니라 해석기가 결정적으로 만든다.
5. **Impact 헤드**(구조 요소): 2층 MLP(hidden→256→2)다.
   - 응답 안 각 출력 키(`"R1": `, `"D1": `) 위치의 마지막 은닉 상태에서 [정정이 바꿈, 컷오프가 바꿈]을 BCE로 예측한다.
   - [이론] 값 토큰이 나오기 직전 표현에 "이 결론은 갱신의 영향을 받는가"를 선형으로 읽을 수 있게 강제한다.
   - Detecting Outdated Knowledge(NeurIPS 2026)는 노후 신호가 은닉 상태에 선형으로 있지만 정확도·불확실성 방향과 거의 수직이라고 보고했다. SIR은 이 축을 명시적으로 감독한다.

$$\mathcal L_{SIR}=\mathcal L_{NLL}+\lambda_{rev}\mathcal L_{rev}+\lambda_{pres}\mathcal L_{pres}+\lambda_{head}\mathcal L_{head}\quad(\lambda=1,\ \beta=0.1)$$

### 3.3 공정성
- **파라미터:** 모든 조건의 백본은 같은 LoRA(q,k,v,o,gate,up,down, α=2r)다.
  - SIR은 rank 16에 헤드를 더한다. Qwen3-8B 기준 43.65M + 1.05M이다.
  - 나머지 조건은 rank 17(46.38M)이다. 이 값은 `--match-rank`가 계산한다.
- **초기화:** 2단계 조건은 같은 seed의 1단계 CAD에서 시작하고, 그 1단계 모델이 frozen reference다.
  - 헤드가 있는 조건은 rank 16 CAD에서, 나머지는 rank 17 CAD에서 시작한다.
  - 두 CAD의 평가도 함께 보고한다.
- **같은 프롬프트:** 모든 조건이 같은 프롬프트를 받는다. 목표만 다르다.
- **같은 쌍과 같은 단계 수:** `MAX_PAIRS`, 1 epoch.
- **처리 토큰 수:** SIR은 음성 때문에 시퀀스를 더 처리하므로, 처리한 토큰 수를 함께 보고한다.

## 4. 비교 조건 (Qwen3-8B, 학습 seed 777, 주 비교는 seed 추가)

| 조건 | 1단계 | 2단계 | 가르는 것 |
|---|---|---|---|
| base | — | — | 같은 프롬프트의 원 모델 |
| sft0 (B0) | v2 원본 + family당 2×2 한 칸 | — | 쌍 데이터의 효과 |
| cad (B1) | 모든 case | — | 기준, reference |
| cad+ | B1 | NLL만 | 학습량 통제 |
| dpo | B1 | NLL + 세계별 DPO | 기존 선호 학습(SymMPO 쌍 손실) |
| twinpo / twinipo | B1 | NLL + TwinPO / TwinIPO | 결합 sigmoid(C²-DPO형), 결정적 선호 |
| grpo | B1 | 출력 정확도 보상, G=4 | RL 기준선 |
| **sir** | B1(r16) | NLL + revise + preserve + impact 텍스트 + 헤드 | **제안** |
| sir-head / -text / -pres / -rev | | 각 요소 제거 | ablation |

## 5. 가설과 기각 조건 [가설]

| | 가설 | 지표 | 기각 |
|---|---|---|---|
| H1 | SIR이 cad·dpo보다 선택적 수정을 잘한다 | 구조적 OOD의 TCC, preserve, revise | family bootstrap 차이 구간이 0을 포함하거나 음수 |
| H2 | preserve 항이 과잉 수정을 줄인다 | NSR, preserve, leaked (sir 대 sir-pres) | 차이 ≤ 0 |
| H3 | 영향 감독(텍스트·헤드)이 OOD를 돕는다 | OOD joint (sir 대 sir-text·sir-head) | 차이 ≤ 0이면 "영향 감독은 IID 형식 학습일 뿐"으로 보고 |
| H4 | TwinPO는 세계별 DPO보다 낫지 않다 | TCC, 상쇄 비율(u1+u2>0이면서 min<0) | TwinPO가 유의하게 높으면 36번 5.2의 예측이 틀린 것 |
| H5 | 학습 후 2×2 상호작용과 leaked가 줄어든다 | I, leaked (base 대 sir) | |
| H6 | IID를 해치지 않는다 | v2 test_iid joint | cad 대비 1점 넘게 하락 |

**seed 계획 (12/11 결정).**
- 전 조건을 학습 seed 777로 한 번 학습하고 greedy로 한 번 평가한다.
- 평가 seed는 늘리지 않는다. greedy(temperature 0)라 seed를 바꿔도 출력이 같다. 테스트 표본 변동은 family bootstrap이 구간으로 낸다.
- bootstrap은 학습 변동(LoRA 초기화, 데이터 순서)을 잡지 못한다. 그래서 주 비교(sir, dpo, 그리고 기준 cad)만 학습 seed 911을 추가하고, 여력이 있으면 세 번째 seed를 더한다. 추가 여부와 범위는 777 결과를 보고 정한다.
- ablation 4개와 GRPO는 단일 학습 seed로 두고, 논문에 그렇게 명시한다.
- 통계: 조건 간 비교는 family bootstrap과 Holm 보정을 쓴다. seed가 여럿인 주 비교는 seed별 결과를 함께 보고한다.

## 6. 실행 (A100 40GB 1장)

```sh
git fetch && git checkout feature/diagnose-and-train
sh scripts/setup_train_env.sh                                                 # 학습용: .venv-bench의 torch·transformers + peft·accelerate
STAGES="data diag factorial atoke" sh experiments/lm/run.sh                  # 진단, 추론만
STAGES="train eval report" sh experiments/lm/run.sh                         # 전 조건, 학습 seed 777
STAGES="train eval report" SEEDS=911 CONDS="sir dpo" SFT0=no sh experiments/lm/run.sh   # 주 비교 seed 추가 (777 결과 후)
```

| 단계 | 예상 시간 [가설] |
|---|---|
| diag (ExAnte 800, Belief-R 2×3,446, ALTER 3×2,000) | 1–2시간 |
| factorial (2×2 4,200 case + v2 2,100 case × direct·solve, 이어서 cot·solve_cot) | 4–6시간 |
| 1단계 CAD (4,800 case, 1 epoch) | 조건당 약 1–1.5시간 × 3 |
| reference (arm당 한 번) | 약 1시간 |
| 2단계 (쌍 1,600개) | 조건당 약 2시간 × 10 |
| 평가 (조건당 6,300 case) | 조건당 약 20분 |
| 합계 | seed 777 전 조건 약 1.5일, 주 비교 seed 하나 추가에 약 10시간 (CAD 2개, reference 2개, 2단계 2개, 평가 4개) |

- `CONDS` 순서대로 학습한다. 기본값은 주 비교(sir, dpo, cad+, twinpo), ablation, GRPO 순이다. 1단계 CAD는 `CONDS`가 시작점으로 쓰는 rank만 학습한다.
- 중간에 멈춰도 다시 실행하면 끝난 조건(`done` 파일)은 건너뛴다.

## 7. 위험
- **R1. 2×2의 컷오프 효과가 대부분 "날짜 미상 → insufficient"다.** 다양성이 낮다는 지적을 받을 수 있다. 대응: 늦게 공포된 버전이 가려지는 경우로 확장한다(후속).
- **R2. SIR의 이득이 음성 시퀀스 처리량에서 올 수 있다.** 대응: 처리 토큰 수를 보고한다. 필요하면 dpo에 무작위 음성을 같은 수만큼 준 대조군을 추가한다.
- **R3. 합성 데이터 과적합.** 대응: 구조적 OOD 5종을 필수로 보고한다. 공개 벤치마크(ExAnte, Belief-R, ALTER)는 학습 전후 비열화 확인에 쓴다.
- **R4. vLLM의 LoRA(rank 16/17) 로딩은 A100에서 처음 확인한다.** 학습 환경은 12/11부터 `.venv-bench`의 torch·transformers 5.19 위에 peft 0.22만 얹는다(`scripts/setup_train_env.sh`). CPU에서는 tiny Qwen3로 12개 조건의 학습과 재개를 transformers 4.56.2/peft 0.17.1과 5.19/0.22 양쪽에서 검증했다(`tests/test_lm.py`).

## 8. 결과: 학습 seed 777 (2026-12-13) [측정]

전 조건을 학습 seed 777 한 번으로 돌린 결과다(`experiments/lm/results-Qwen3-8B.md`, 서버). seed가 하나라서 조건 간 작은 차이(2점 안팎)는 판단하지 않는다.

### 8.1 주요 수치

| 조건 | f IID joint | f OOD joint | TCC | NSR↓ | preserve | leaked↓ | I (f IID) |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 0.5 | 0.3 | 1.0 | 29.3 | 20.8 | 24.9 | +0.7 |
| cad r17 | 39.8 | 26.7 | 22.3 | 38.1 | 67.8 | 42.5 | +23.3 |
| cad r16 (SIR 시작점) | 38.8 | 26.2 | 20.4 | 38.4 | 67.5 | 41.3 | +25.0 |
| **cad+** (2단계 NLL만) | **44.6** | **31.7** | **24.1** | **33.2** | **69.5** | **32.9** | +27.0 |
| dpo | 39.6 | 27.9 | 20.5 | 43.7 | 65.5 | 50.2 | +26.3 |
| twinpo | 39.8 | 28.0 | 21.3 | 42.3 | 67.0 | 45.9 | +23.0 |
| twinipo | 38.7 | 27.3 | 21.9 | 42.1 | 66.1 | 48.2 | +27.3 |
| grpo | 38.7 | 25.9 | 22.2 | 37.6 | 66.9 | 39.8 | +26.7 |
| **sir** | 32.2 | 20.4 | 16.4 | 45.1 | 61.6 | 46.7 | +11.7 |
| sir − impact 텍스트 | 42.4 | 27.4 | 20.3 | 44.0 | 66.9 | 46.5 | +21.0 |
| sir − 헤드 | 36.0 | 25.0 | 19.5 | 42.0 | 63.8 | 40.0 | +14.0 |
| sir − preserve | 31.2 | 21.3 | 16.8 | 40.6 | 60.6 | 30.9 | +6.0 |
| sir − revise | 33.5 | 22.0 | 17.7 | 37.0 | 63.1 | 34.0 | +8.7 |

- 학습 자체는 크게 듣는다: f OOD 0.3 → 31.7(cad+). 다만 IID 44.6에서 OOD 31.7로 13점 떨어진다.
- 가장 좋은 조건은 2단계에 NLL만 더 준 cad+다. 선호·대조 목적(dpo, twinpo, twinipo)과 GRPO는 모두 cad+보다 낮다.
- SIR은 자기 시작점(cad r16)보다도 낮다: f IID −6.6, f OOD −5.8, TCC −4.0, NSR +6.7, leaked +5.4.

### 8.2 가설 판정 (seed 777)

| | 판정 | 근거 |
|---|---|---|
| H1 SIR > cad·dpo | **기각** | sir이 cad, cad+, dpo 모두보다 낮다 |
| H2 preserve가 과잉 수정을 줄인다 | **기각, 반대 방향** | preserve를 빼면 NSR 45.1→40.6, leaked 46.7→30.9 |
| H3 영향 감독이 OOD를 돕는다 | **기각** | impact 텍스트를 빼면 f OOD +7.0, 헤드를 빼면 +4.6 |
| H4 TwinPO ≤ 세계별 DPO | 성립하나 의미 작음 | twinpo ≈ dpo, 둘 다 cad+보다 낮다. 상쇄 비율 twinpo 15%, dpo 11% |
| H5 학습 후 I·leaked 감소 | **기각** | base는 바닥이라 비교 불가. 학습 모델의 I는 +23~27, leaked는 33~50 |
| H6 IID 유지 | **기각(경계)** | sir v2 IID 50.8, cad r16 52.3 (−1.5) |

### 8.3 학습 로그에서 본 기제 (W&B, 마지막 50 step 평균)

- 정답만 목표로 하는 조건끼리 비교하면, 대조 항을 더하면 gold NLL이 올라간다: cad+ 0.025, twinipo 0.031, twinpo 0.044, dpo 0.054, sir − impact 텍스트 0.073.
  - dpo는 첫 20 step 평균부터 0.073으로, 같은 시작점의 cad+(0.025)보다 3배 높다.
  - sir − impact 텍스트는 학습하는 동안 0.062에서 0.073으로 오른다.
- 거의 같은 chosen·rejected 쌍에서 DPO류가 chosen 확률을 낮추는 현상(likelihood displacement)과 같은 모양이다. 우리 음성은 몇 개 출력만 다른 최소 편집이다.
- 단, 조건 간 정확도 순서가 NLL 순서와 일치하지는 않는다. 그래서 이것은 후보 설명이고 확인된 원인은 아니다.
- 헤드 BCE는 impact 텍스트가 있으면 0.005까지 떨어지고, 없으면 0.17에 머문다. 헤드가 이미 써 놓은 영향 집합을 읽기만 했다는 뜻이다.

### 8.4 진단 쪽 추가 관찰

- **2×2 base:** 모든 칸의 오류가 97~100%라 I는 정보가 없다(예상대로). 오라클 읽기(solve)는 direct보다 revise를 낮추고(31.6→22.6) preserve를 높이며(15.1→20.1) leaked를 낮춘다(23.5→16.2). 구조를 주면 더 맞히는 것이 아니라 덜 바꾸는 쪽으로 이동한다.
- **AToKe 쌍:** 전체 문맥을 보는 방법(full, rag, mem_bitemporal)은 과거·갱신 값을 거의 혼동하지 않는다(recency 0.4%, staleness 0.2%). 오류는 대부분 보류(13~16%)다. 혼동은 설계상 최신값만 남기는 mem_latest(recency_only 30.5%)에서만 나온다.
- **ALTER GOD가 깊이와 무관하게 평평한 이유:** 모든 GOD 문항에 질의 쌍을 직접 다루는 부분 단서가 있다(예: "meet (m or M)"). 그래서 후보가 둘로 좁혀지고 방향만 고르면 된다. explicit 40%는 답 추출 실패보다 방향 선택 실패일 가능성이 크다.

### 8.5 seed 911과 2×2 칸별 오류 (2026-12-13) [측정]

**seed 911 (주 비교만).** 두 seed에서 같은 방향이다.

| 조건 | f IID (777 / 911) | f OOD (777 / 911) | NSR (777 / 911) | leaked (777 / 911) |
|---|---|---|---|---|
| cad r16 | 38.8 / 42.6 | 26.2 / 29.1 | 38.4 / 39.5 | 41.3 / 50.8 |
| cad r17 | 39.8 / 41.7 | 26.7 / 28.0 | 38.1 / 39.7 | 42.5 / 48.6 |
| dpo | 39.6 / 41.4 | 27.9 / 28.4 | 43.7 / 44.5 | 50.2 / 53.4 |
| sir | 32.2 / 34.8 | 20.4 / 21.4 | 45.1 / 42.2 | 46.7 / 39.9 |

- SIR은 두 seed 모두 자기 시작점보다 낮다(f IID −6.6 / −7.8, f OOD −5.8 / −7.7).
- dpo는 정확도에서 cad와 같고(차이 2점 이내), NSR은 두 seed 모두 5점 안팎 높다.
- cad의 seed 간 차이는 f IID 2–4점이다. cad+ s911은 아직 없다.

**칸별 오류 (f-test, 300 family, 괄호는 I의 95% 구간).**

| 조건 | E00 | E01 | E10 | E11 | I | E11 (정정이 K 이전) | E11 (정정이 K 이후) |
|---|---:|---:|---:|---:|---:|---:|---:|
| cad+ s777 | 61.3 | 64.0 | 33.3 | 63.0 | +27.0 [18.3, 35.7] | 66.7 | 59.3 |
| cad r17 s777 | 62.7 | 67.0 | 41.7 | 69.3 | +23.3 [14.7, 32.7] | 65.3 | 73.3 |
| cad r17 s911 | 58.7 | 65.7 | 40.3 | 68.7 | +21.3 [13.0, 29.0] | 61.3 | 76.0 |
| dpo s777 | 64.3 | 66.3 | 41.3 | 69.7 | +26.3 [18.0, 34.7] | 60.7 | 78.7 |
| dpo s911 | 60.3 | 63.3 | 43.7 | 67.0 | +20.3 [11.3, 29.0] | 54.0 | 80.0 |
| sir s777 | 59.3 | 65.3 | 64.3 | 82.0 | +11.7 [2.7, 21.3] | 76.7 | 87.3 |
| sir s911 | 55.7 | 60.3 | 62.3 | 82.3 | +15.3 [7.0, 24.3] | 73.3 | 91.3 |
| sir − impact 텍스트 | 57.7 | 66.7 | 38.0 | 68.0 | +21.0 [12.7, 29.4] | 58.7 | 77.3 |

- **정정만 있을 때는 거의 비용이 없다.** E01 − E00은 +2~7점이다.
- **컷오프만 있을 때는 오히려 쉽다.** E10이 E00보다 20점 이상 낮다. 컷오프가 가린 사건의 날짜가 미상이 되어, 영향받는 출력이 대부분 insufficient로 단순해지기 때문이다(7절 R1). 논문에서는 이 점을 먼저 밝혀야 한다.
- **컷오프 아래의 정정이 크게 틀린다.** E11 − E10이 +27~30점이다.
  - 정정이 K 이후에 기록된 family에서는 C11과 C10의 정답이 같다. 차이는 질의가 보면 안 되는 정정 하나뿐이다. 그런데도 E11이 59–80%로 E10(33–44%)보다 훨씬 높다. 사건에는 컷오프를 지키면서, 정정 기록에는 컷오프를 적용하지 못하는 실패다(이중 시간 누출).
  - cad+는 이 누출이 가장 작고(59.3), dpo는 가장 크다(78.7 / 80.0).
- **SIR의 낮은 I는 개선이 아니다.** E10이 62–64%로 나빠져서(cad r16은 39–41%) I가 줄었을 뿐이다. impact 텍스트를 빼면 E10이 38.0으로 돌아온다. impact 텍스트가 컷오프 칸을 망가뜨렸다.
- **정확한 누출 효과:** E10을 정정 시점별로 나누어 E11 − E10을 같은 정답 위에서 재도록 분석을 고쳤다(`leak_effect`, `apply_cost`, `revise_cost`, f00fd88). GPU 없이 캐시로 다시 채점한다: `python -m sook.lm.evaluate --rescore EVAL/*`.

### 8.6 누출 효과와 cad+ seed 911 (2026-12-13, 재채점) [측정]

정정이 컷오프 이후에 기록된 family에서는 C10과 C11의 정답이 같다. 둘의 오류 차이(`leak_effect`)는 질의가 보면 안 되는 정정 하나 때문에 생긴 오류다. `apply_cost`는 정정이 컷오프 이전에 기록된 family의 같은 차이, `revise_cost`는 컷오프 없이 정정이 붙었을 때의 차이(E01 − E00)다(f-test, 각 절반 150 family).

| 조건 | E10 (이후) | E11 (이후) | **leak effect** [95%] | apply cost | revise cost |
|---|---:|---:|---:|---:|---:|
| base | 100.0 | 100.0 | 0.0 [0.0, 0.0] | −0.7 | −1.0 |
| sft0 | 75.3 | 77.3 | +2.0 [−3.3, 7.3] | +10.7 | +7.3 |
| cad r17 s777 / s911 | 40.7 / 38.7 | 73.3 / 76.0 | +32.7 / +37.3 | +22.7 / +19.3 | +4.3 / +7.0 |
| cad+ s777 / s911 | 30.7 / – | 59.3 / – | +28.7 [20.7, 37.3] / +38.0 | +30.7 / – | +2.7 / – |
| dpo s777 / s911 | 38.7 / 41.3 | 78.7 / 80.0 | +40.0 / +38.7 | +16.7 / +8.0 | +2.0 / +3.0 |
| grpo s777 | 44.0 | 73.3 | +29.3 | +27.3 | +1.7 |
| twinpo / twinipo s777 | 41.3 / 41.3 | 76.0 / 81.3 | +34.7 / +40.0 | +15.3 / +20.7 | +2.0 / +3.0 |
| sir s777 / s911 | 58.7 / 60.7 | 87.3 / 91.3 | +28.7 / +30.7 | +6.7 / +9.3 | +6.0 / +4.7 |

(cad+ s911은 report 표의 값만 있다: f IID 44.4, f OOD 30.6, NSR 37.8, leak effect +38.0.)

- **학습한 모든 조건(15개 run)에서 누출 효과가 +25~41점이고, 95% 구간 하한이 모두 18 이상이다.** 정정이 컷오프 없이 붙으면 오류가 +2~11점만 늘어난다. 정정 자체가 어려운 것이 아니라, 정정 기록에 컷오프를 적용하지 못하는 것이 실패다.
- base는 모든 칸이 바닥이라 0이다. sft0(family당 한 칸만 학습)는 누출 효과가 없지만(+2.0) 전체 오류가 75% 이상이다.
- **기존 목적함수 중 이 실패를 줄이는 것은 없다.** seed 간 차이가 최대 9점(cad+ 28.7 → 38.0)이라, 조건 간 차이(29–41)는 대부분 seed 잡음 안에 있다. dpo는 apply cost가 낮고(정정을 더 잘 적용) 누출은 높아, 정정을 가리지 않고 적용하는 쪽으로 움직인다.
- **cad+는 두 seed 모두 최고 기준이다.** f IID 44.6 / 44.4, f OOD 31.7 / 30.6으로 cad r17보다 3–5점 높다.
- **CFR(38번)에 주는 기준:** 누출 효과를 줄였다고 주장하려면 seed 잡음(약 9점)보다 큰 감소가 필요하다. 그래서 cfr과 cad+는 두 seed로 비교한다.
