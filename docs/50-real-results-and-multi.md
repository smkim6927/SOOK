# 50. 실데이터 첫 학습 결과와 다음 단계: 질문 여러 개 (2026-12-17)

## 1. 결과 (Qwen3-8B, seed 777, v2 여섯 종류 혼합 학습 4,800건)

joint / 누출 효과(E_C11 − E_C10, after family). rk는 학습에 없는 종류다.

| 시험 | base | cad+ (SFT 쌍) | view-cut-bal (우리) |
|---|---|---|---|
| rc cited | 66.6 / −27.7 | 99.9 / 1.1 | 99.8 / 0.7 |
| rj joint | 72.5 / 44.4 | 99.6 / 1.0 | 97.8 / **11.7** |
| rf facts | 65.6 / 67.2 | 93.7 / 41.9 | 92.1 / **48.1** |
| rt tenure | 93.2 / 6.7 | 99.0 / 6.1 | 98.4 / 4.3 |
| rk koleg (미학습) | 84.0 / 43.2 | 96.3 / 27.1 | 96.8 / 23.9 |

학습 전 모델의 프롬프트 방법(recall, cutoff-meta, s2a, audit, 범위 지정)은 어느 종류에서도 누출을 없애지 못했다. audit와 범위 지정은 누출을 낮추는 대신 다른 칸을 무너뜨린다(rj audit joint 46.2, rf 범위 지정 48.1).

## 2. 판정 (49번 §7의 기준 적용)

- **cited, joint, tenure는 쉽다.** cad+가 joint 99% 이상이다. 기준(95%)을 넘었다.
- **우리 방법은 실데이터 어디에서도 SFT보다 낫지 않다.** joint(11.7 대 1.0)와 facts(48.1 대 41.9)에서는 더 나쁘다. tenure와 koleg의 차이(1.8, 3.2점)는 family 5–6개 차이라 seed 하나로는 의미가 없다.
- **남은 어려움은 두 곳이다.** facts(학습해도 누출 42–48%)와 처음 보는 형식(koleg, 24–27%).
- 학습 전 모델은 cited에서 "표기가 있으면 끝에서 둘째 기록" 지름길을 쓴다. 칸별 오류(C10 51–62%, C11 before 97%, C11 after 24%)가 그 지름길의 예측(67%, 100%, 23%)과 맞는다. base의 누출 효과가 음수인 이유다.

## 3. 왜 우리 방법이 이기지 못하는가 (가설, §6의 진단으로 확인)

- 지금까지 만든 실데이터 일곱 종류는 모두 "어느 기록이 적용되는가" 하나만 묻는다. 그러면 무엇을 빼야 하는지 정하는 일과 답하는 일이 같은 일이다. 범위 단계를 따로 두어도 덜어 낼 계산이 없다.
- 오히려 범위 단계의 출력이 더 어렵다. 답은 조문마다 id 하나지만, 범위 목록은 빼야 할 id를 전부 맞혀야 한다. joint에서 우리 방법의 오류는 범위 단계에서 나왔을 가능성이 크다(범위가 맞으면 남는 문제는 C10이고, C10 오류는 0.0%다).
- 합성 SOOK-JTD에서 차이가 컸던 것(0.7 대 28.7)은 그 과제가 기록을 뺀 뒤에도 여러 결론을 다시 계산해야 하기 때문이라고 본다.

## 4. 조문 4–5개 단계는 만들지 않는다

49번 §7에서 정한 다음 단계였지만 접는다.
- cad+가 조문 2–3개에서 99.6%다. 조문마다 독립이라 개수를 늘려도 SFT가 풀 것이다.
- 조문 4개 이상이 연결되는 판결은 12,203건 중 899건이고, 시험 분할에는 수십 건만 남을 것으로 추정된다.
- §3이 맞다면 문제는 출력 수가 아니라 "답이 선택 하나로 끝난다"는 점이다.

## 5. multi: 한 파일에 질문 네 개 (ms, mt)

같은 실제 기록에 질문을 네 개 붙인다. 기록, 질의 시점, 기준일은 statute(46번)와 tenure(49번)의 것을 그대로 쓴다.

| | 질문 | 늦은 기록이 들어오면 |
|---|---|---|
| A now | 질의 시점에 적용되는 기록 | 바뀜 |
| B then | 그보다 앞선 시점에 적용되던 기록 | **그대로** |
| C count | 질의 시점까지 시행(시작)된 기록 수 | 바뀜 |
| D prev | A 바로 앞에 적용되던 기록 (없으면 none) | 바뀜 |

- 한 답 안에서 세 결론은 고치고 하나는 지켜야 한다. 문제 정의(선택적 수정)와 같은 모양이고, revise / preserve 지표가 실데이터에서 처음으로 의미를 갖는다.
- 범위를 정하고 기록을 지운 뒤에도 세고 순서를 따지는 계산이 남는다. §3의 가설이 맞다면 차이가 나야 하는 곳이다.
- 기록은 실제이고 질문 문형은 우리가 만든 틀이다(TimeQA, TempReason과 같은 방식). 논문에 그렇게 적는다.
- B의 시점은 고정 seed로 뽑고, 정답은 규칙으로 계산한다. 검증 오류 0건.

| 종류 | 재료 | train / dev / test (family) |
|---|---|---|
| ms multi_statute | statute v0의 기록 | 2,000 / 400 / 1,003 |
| mt multi_tenure | TimeQA 기록 | 2,000 / 400 / 671 |

- 배포 파일이 따로 없다. `realdata` 단계가 이미 풀어 둔 statute, tenure 파일에서 만든다(`scripts/build_real_multi.py`).
- 해시: multi_statute test `5c314f820bc3`, multi_tenure test `899a18692894`.

### statute v0의 문제 하나 (이번에 발견)
statute test 1,073 family 중 70개는 기록의 시행일 순서가 나열(공포) 순서와 다르다. v0의 정답은 나열 순서를 따르는데, 지시문은 "그 날짜에 시행 중인 가장 늦은 판본"이라고만 해서 둘이 갈린다. multi_statute에서는 이 70개를 뺐다. v0 statute 결과를 논문에 쓸 때는 이 70개를 뺀 수치를 함께 낸다(해야 할 일).

## 6. 실행 순서 (HPC)

```sh
cd ~/sumin_data/sook && git pull
PYTHONPATH=$PWD/src:$PWD ./.venv-lm/bin/python -m unittest tests.test_real_multi tests.test_real_lm
REAL_VARIANTS="v3" STAGES=realdata sh experiments/lm/run.sh     # 마지막 줄이 21601aec453d … lm-real-v3 이면 같은 데이터
```

**(1) 진단, GPU 불필요.** 끝난 v2 실행에서 범위 단계가 얼마나 맞았는지 본다.
```sh
python3 - <<'E'
import json, glob
for p in sorted(glob.glob("experiments/runs/lm-Qwen3-8B-real-v2/eval-real-v2/view-cut-bal-s777/*/metrics.json")):
    print(p.split("/")[-2], json.load(open(p)).get("scope"))
E
R=experiments/runs/lm-Qwen3-8B-real-v2/eval-real-v2
python3 scripts/real_breakdown.py $R/cad+-s777 $R/view-cut-bal-s777 --split rj-test
python3 scripts/real_breakdown.py $R/cad+-s777 $R/view-cut-bal-s777 --split rf-test
```

**(2) 질문 유형 전이, 평가만 (약 20분).** v2 학습 세트는 "multi를 뺀 v3"와 파일이 같다(train.jsonl 해시 `af8fee20a786`로 확인). 그래서 이미 학습한 v2 어댑터가 곧 "질문 하나짜리로만 학습한 모델"이다.
```sh
V3='REAL_TAG=v3 REAL_DATA=data/processed/lm-real-v3'
env $V3 REAL_SPLITS="ms-test mt-test" STAGES=realeval REAL_RUNS=base REAL_MODES="auto view" sh experiments/lm/run.sh
env $V3 REAL_SPLITS="ms-test mt-test" TRAIN_DATA=real-v2 STAGES=realeval \
    REAL_RUNS="cad+-s777 view-cut-bal-s777" sh experiments/lm/run.sh
```

**(3) multi까지 학습 (약 3시간).**
```sh
env $V3 REAL_SPLITS="ms-test mt-test rj-test rf-test rk-test" TRAIN_DATA=real-v3 STAGES="train realeval" SEEDS=777 \
    CONDS="cad+ view-cut-bal" SFT0=no REAL_RUNS="cad+-s777 view-cut-bal-s777" sh experiments/lm/run.sh
```

**결과**
```sh
for s in ms-test mt-test; do echo "== $s"; python3 scripts/factorial_cells.py experiments/runs/lm-Qwen3-8B/eval-real-v3/* \
    experiments/runs/lm-Qwen3-8B-real-v2/eval-real-v3/* experiments/runs/lm-Qwen3-8B-real-v3/eval-real-v3/* --split $s; done
python3 scripts/real_breakdown.py experiments/runs/lm-Qwen3-8B-real-v2/eval-real-v3/* --split mt-test
```
`factorial_cells.py`는 폴더 이름만 찍는다. 같은 이름(cad+-s777)이 두 번 나오면 앞이 v2 학습(전이), 뒤가 v3 학습이다.

## 7. 판정 기준 (결과를 보기 전에 정함)

- (2)에서 우리 방법의 누출 효과와 joint가 cad+보다 나으면(paired bootstrap 구간 밖), 실데이터에서 처음 나온 근거다. seed 911, 123과 Llama로 넓힌다.
- (2)와 (3) 모두에서 차이가 없거나 우리가 나쁘면, 범위 지정 후 답하기는 실데이터에서 이점을 보이지 못한 것이다. 그때는 주장을 바꾼다. 후보는 둘이다.
  - 논문을 "언제 범위를 따로 정하는 것이 도움이 되는가"로 좁힌다(합성에서는 되고 실제 선택 과제에서는 안 된다는 결과 포함).
  - 방법을 바꾼다. 예: 범위 목록을 두 단계 파이프라인이 아니라 SFT의 보조 학습 신호로만 쓴다.
- (3)에서 cad+가 ms·mt joint 95% 이상이면 multi도 학습하면 쉬운 과제다. 그 경우 남는 축은 전이(처음 보는 형식·질문)뿐이다.

## 8. 변형 이름 규칙

`--variant <기본>[-no-<종류>]…[-f<N>]`. 기본은 v0–v3 또는 종류 코드. `-no-`는 그 종류를 학습에서만 빼고 시험 세트는 남긴다. `-f<N>`은 종류당 학습 family 수.
예: `v3-no-rj`, `v3-no-rt-no-mt`(영어 전체 제외), `v3-f50`.

## 9. 방법을 바꿀 경우의 후보 (12/17 저녁, 미결정. multi 결과를 보고 정한다)

지금 방법의 약점 두 가지는 multi 결과와 무관하게 보인다.
- 범위 단계가 뺄 기록의 id를 전부 나열해야 한다. 하나라도 틀리면 답이 강제로 틀린다(joint 11.7 대 1.0의 유력한 원인. §6 (1)로 확인).
- 기록의 날짜와 기준일이 명시된 과제에서는 프로그램이 날짜 비교로 걸러낼 수 있다. "날짜 필터와 무엇이 다른가"에 답이 없다.

| 후보 | 내용 | 고치는 것 | 못 고치는 것 / 위험 |
|---|---|---|---|
| A. 목록 대신 규칙 | 모델은 출력마다 기준(날짜, 어느 날짜에 적용하는지, 포함 여부)만 쓰고, 프로그램이 기록 날짜와 비교해 뺄 기록을 정한다. 답 단계는 그대로 | 나열 오류. 형식이 달라도 규칙은 같아 전이에 유리할 수 있다. 모델의 일이 "제약 읽기"로 좁혀진다 | facts는 날짜를 추론해야 해서 그대로 어렵다. 기준일이 날짜로 적힌 과제에서는 사실상 날짜 필터다. 주장은 자연어 제약(cited, joint, facts), 전이, multi에 둔다 |
| B. 한 번 생성 | 범위를 답 앞에 쓰게 하되 기록은 지우지 않는다(범위는 보조 감독) | 범위 오류가 답을 강제로 틀리게 하지 않는다. 호출 1회 | 범위와 답의 관계가 보장되지 않는다. 합성 ablate의 view-list 결과로 먼저 판단한다 |

분기
- multi에서 우리 방법이 SFT보다 나으면: 두 단계 구조를 유지하고 A로 joint의 손해를 없앤다.
- 차이가 없으면: 두 단계 구조를 주 방법에서 내리고 B를 검토한다.

데이터셋 추가 원칙: 같은 종류(선택 과제)는 늘리지 않는다. 더한다면 SFT가 실패하는 축에만 더한다.
1. 제약 표현 단계: 같은 기록에서 기준을 날짜가 아니라 다른 기록을 가리켜 말한다("v3가 공포되기 전", "before F2 started"). 새 원자료가 필요 없고, 프로그램만으로는 걸러낼 수 없다.
2. 전이용 평가 전용 세트 1개(TempReason 등). koleg처럼 학습에 넣지 않는다.
3. 기준일 문장 바꿔 쓰기 3종(47번 계획).

논문의 틀: 손실 함수를 바꾼 방법(DPO, TwinPO, SIR, CFR, RLCR, GRPO, TCFT식, TEMPO식)은 우리 실험에서 모두 SFT를 넘지 못했다. 큰 효과는 절차를 바꿨을 때만 나왔다(합성 누출 0.7 대 28.7). 그래서 기여는 새 손실이 아니라 "쓸 수 있는 근거를 먼저 정하고 프로그램이 강제한 뒤 추론하는 절차"와 그 절차를 가르치는 학습으로 잡는다. 모델 내부의 추론을 주장하지 않는다. 비교 대상: 추론을 켠 모델, 범위를 적기만 하고 지우지 않는 변형(view-list).

statute v0 확인(12/17): 시행일 순서가 나열 순서와 다른 family는 train 0, dev 5, test 109개(모두 지방자치법)이고, 그중 정답이 실제로 어긋나는 것이 test 70개다. 학습 데이터는 영향이 없다. `scripts/real_breakdown.py --split rs-test`가 "effective order = listed order" 행으로 나눠 보여 준다.

### 후보 C: 시간 조건부 임베딩으로 범위 정하기 (12/17 제안, 미결정)

범위 단계를 생성 LM 대신 임베딩 모델이 맡는다. 기록마다 "이 질의가 써도 되는가"를 점수로 낸다.
- C1 (bi-encoder): 질의+제약과 기록을 따로 임베딩하고 내적이 문턱을 넘으면 허용.
- C2 (조건부 인코더): 기록과 제약을 함께 넣어 허용 확률을 낸다. z = f(x, t_q)에 해당.
- 학습 신호는 빌더가 가진 `late_records`다. 같은 파일의 늦은 기록이 hard negative가 된다(글은 거의 같고 날짜만 다르다).
- 답 단계와 기록 삭제는 그대로다.

가설과 기각 조건
| | 가설 | 기각 |
|---|---|---|
| H-E1 | 미세조정한 임베딩에서 허용과 비허용이 문턱 하나로 갈린다. 학습에 없던 법령과 연도에서도 | 범위 정확도가 LM 목록보다 낮거나, 학습 밖 연도에서 무너진다 |
| H-E2 | 기록이 50–200개로 늘어도 정확도가 유지된다(LM 목록은 떨어진다) | 긴 파일에서 LM 목록과 차이가 없다 |
| H-E3 | 학습하지 않은 임베딩은 판본을 가르지 못한다(의미 유사도는 날짜를 보지 않는다) | AUROC가 0.7을 넘는다 |

한계
- 날짜와 기준일이 명시된 과제에서는 프로그램 날짜 필터가 상한이다. 임베딩의 이점은 기록이 많거나 날짜가 구조화되지 않은 경우에만 있다. 지금 파일은 기록이 15개 이하라, H-E2를 보려면 긴 파일 조건을 새로 만들어야 한다.
- facts처럼 날짜를 추론해야 하는 제약은 풀지 못한다.
- 새 아이디어가 아니다. MRAG(질문을 내용과 시간 제약으로 나누고 기호 점수로 시간 적합성을 잰다. 후보 A와도 가깝다), TempRetriever, TMRL이 있다. 이들은 "그 시기에 관한 문서 찾기"이고 우리는 "기록 시점이 기준일 뒤인 근거 빼기"라는 차이만 주장한다.

위치: 범위 단계 비교표의 한 행(LM 목록 / LM 규칙(A) / 임베딩(C) / 프로그램 상한). 주 방법 후보는 아니다.
게이트 E0: rt·rs·rc에서 (학습 전 임베딩, 미세조정 bi-encoder, LM 목록, 프로그램)의 범위 정확도 비교 + 긴 파일 조건. 저장소에 임베딩 로더(`src/sook/ctd/encoder.py`)가 이미 있다.
