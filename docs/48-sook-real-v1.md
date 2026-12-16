# 48. SOOK-Real v1: 법원의 판본 표기로 만든 실데이터 (2026-12-17)

결정(12/17): 본문 근거는 실데이터와 공개 데이터셋으로 옮긴다. 합성 SOOK-JTD는 부록의 통제 실험으로만 남긴다.
v0(46번)의 statute·appeal은 실데이터로 학습하면 평범한 SFT도 97–100%라서 방법 차이를 보일 수 없었다. v1은 더 어려운 실데이터 과제 두 개를 더한다.

## 1. 재료

한국 법원은 폐지·개정된 조문을 판본까지 적어 인용한다.

> 구 지방세법(2010. 1. 1. 법률 제9924호로 개정되기 전의 것) 제276조

- 이 표기는 법원이 직접 쓴 기준일 문장이다. "제9924호 개정 뒤의 판본은 이 인용에 없다"는 뜻이고, 법원은 그 개정을 알면서도 이전 판본을 적용했다.
- 공포번호와 공포일로 법령 개정 이력(legalize-kr)에서 그 개정을 찾으면, 정답 판본은 법원의 말에서 바로 나온다. 모델이 판정하는 것은 없다.
- 판결문 125,461건(precedent-kr) 중 "전의 것" 문구가 있는 것은 23,871건이고, 인용 형식에 맞는 것은 61,009개다(법령 이름 1,860종).
- 1단계(`scripts/build_sook_case.py --chunk 6`)가 인용이 많은 91개 법령의 이력과 연결해 후보 21,267개(판결 12,203건)를 만든다. 연결이 안 되는 인용은 사유별로 세고 버린다(공포번호 없음 831, 공포일 불일치 360 등).
- 법령 이력은 GitHub의 legalize-kr에서 받았다. 기존 30개에 61개 법령을 더했다(형법, 민법, 상표법, 특허법, 건축법, 근로기준법, 공정거래법 등).

## 2. 과제 두 개 (같은 family, 같은 정답)

family 하나는 판결 하나 × 인용된 조문 하나다. 기록은 그 조문의 판본들이다(글이 달라진 판본만, 선고일까지 시행된 것만). 정답 판본 앞의 판본 최대 3개, 정답 판본, 그리고 그 뒤 판본 전부를 보여 준다. 각 기록은 조문 300자를 보이되, 직전 판본과 달라진 자리를 보인다(신구조문대비표와 같은 방식).

| | cited (`rc`) | facts (`rf`) |
|---|---|---|
| 묻는 것 | 법원의 인용이 가리키는 판본 | 이 사건에 적용되는 판본 |
| 제약(C1x) | 법원의 인용 문구 원문 | 판결문의 주문과 이유 첫 1,500자 (판본 표기는 모두 지움) |
| 제약 없음(C0x) | 조문 이름만 → 기록상 최신 판본 | 사건 내용 없음 → 기록상 최신 판본 |
| 정답의 근거 | 인용 문구의 뜻 그대로 (규칙으로 100% 재현) | 법원이 적용한 판본 (사실관계와 어긋날 수 있음) |
| 성격 | 깨끗함 | 어렵고 잡음 있음 |

2×2는 v0와 같다.
- **after family**: 정답 판본 뒤의 판본들을 넣었다 뺀다. 법원이 알았지만 쓰지 않은 판본이다. C11이 누출 칸이다.
- **before family**: 정답 판본 자체를 넣었다 뺀다. 제약이 이 기록을 막지 않으므로 반영해야 한다.

cited 예시 (C11, after):
```
조문: 지방자치법 제130조
기록:
v4: 공포 1960-11-01, 시행 1960-11-01: …
v5: 공포 1988-04-06, 시행 1988-05-01: …
판결: 대법원 1991-11-26 선고
인용: 구 지방자치법(1988.4.6. 법률 제4004호로 개정되기 전의 것) 제130조
이 인용이 가리키는 판본은?
```
정답 v4, 누출 답 v5.

## 3. 크기와 분할

분할은 법령 단위다. SOOK-KR의 20개 법령은 기존 분할을 지키고, 나머지는 법령 이름의 해시로 정했다(test 20%, dev 10%; 결과를 보고 고르지 않았다). 한 판결이 두 분할의 법령을 인용하면 뒤쪽 분할에만 둔다.

| 과제 | train | dev | test | test 법령 |
|---|---|---|---|---|
| cited | 2,000 (적격 13,673) | 400 | 1,500 (적격 1,693) | 16개 |
| facts | 2,000 (적격 5,434) | 199 | 766 | 16개 |

- test 법령은 학습에 없는 16개다: 상표법, 형법, 사립학교법, 정보통신망법, 민법, 하도급법, 부정경쟁방지법, 수산업법, 지방자치법, 농지법, 파견법, 택지개발촉진법, 국가공무원법, 출입국관리법 등. train은 세법 비중이 크다.
- cited test: after 816 / before 684. after 중 막힌 판본이 2개 이상인 것 190, 인용된 개정이 기록에 없는 것(날짜 비교만으로 풀어야 함) 54.
- facts test의 날짜 단계: all 379 / earliest 139 / some 248 (§5).
- family당 사례 4개. 배포 파일은 `data/release/SOOK-Real-v1.zip` (9.7MB).

## 4. 검증

- 전체 검증 오류 0건(`build_real_cited.py --validate`), 재빌드 시 sha256 동일, 단위 테스트 9개 통과.
- cited는 "표기가 있으면 그 개정 공포일 전에 공포된 마지막 기록, 없으면 마지막 기록"이라는 규칙이 모든 정답을 재현한다.
- 뺀 후보(21,267개 중): 선고일 없음 1,521, 보여 줄 판본에 삭제 조문 포함 1,390, 시행일 순서 불명 1,298, 판본 하나뿐 309, 기타 362.

지름길 규칙의 정답률 (cited test):

| 규칙 | C00 | C01 | C10 | C11 after | C11 before |
|---|---|---|---|---|---|
| 마지막 기록 | 100 | 100 | 100 | 0 | 100 |
| 제약이 있으면 끝에서 둘째 | 100 | 100 | 33 | 77 | 0 |
| 첫 기록 | 33 | 0 | 33 | 50 | 0 |

한 칸을 맞히는 지름길은 다른 칸에서 틀린다. family 네 칸을 함께 본 joint로 보고한다.

## 5. facts의 한계 (논문에 그대로 적는다)

- 정답은 "법원이 인용한 판본"이지 "사실관계로 결정되는 판본"이 아니다. SOOK-Case 수작업 검토(43번)에서 둘의 일치율은 엄격 87%, 양립 98%였다. 정답률 100%는 상한이 아니다.
- 발췌에 정답 판본의 시행 기간 안에 드는 날짜가 하나도 없으면 뺐다(6,080건). 남은 family는 날짜 단계로 나눈다.
  - **all**: 발췌의 모든 날짜가 그 기간 안. 어느 날짜를 잡아도 맞는다.
  - **earliest**: 가장 이른 날짜가 기간 안. 뒤의 날짜(처분일, 소 제기일)는 밖.
  - **some**: 기간 안 날짜가 있지만 가장 이른 날짜는 아니다. 어느 날짜가 결정적인지 판단해야 한다.
- 날짜 규칙의 정답률(test): "가장 이른 날짜에 시행 중인 판본" C10 78, C11 after 78, C11 before 61. "가장 늦은 날짜" C11 after 67. 단순 규칙으로 60–80%이고 그 위가 실제 과제다.
- 발췌에서 "구 ○○법", "개정 전", "이하 같다)" 같은 단서는 지우거나, 남으면 그 family를 뺐다(3,767건).

## 6. 코드

- `scripts/build_real_cited.py`: 빌드와 검증. `tests/test_real_cited.py`.
- `src/sook/lm/real.py`: 종류 `rc`, `rf` 추가. 지시문, 다시 쓰기, scope 정답. v0의 지시문과 해시는 그대로다(lm-real `7fc9693af1c7`, lm-mix `26689efce95b`).
- `python -m sook.lm.real --variant v1`: 네 종류를 같은 비율로 섞은 학습 폴더 `lm-real-v1` (종류당 300 family, 4,800건). `--variant rc`, `--variant rf`는 한 종류만.
- 평가 결과에 하위 집합이 붙는다: `late_2plus`, `amendment_not_shown`, `tier_all`, `tier_earliest`, `tier_some`. `scripts/real_breakdown.py`가 조건별 표를 낸다.

## 7. 실행 (HPC, 돌고 있는 작업이 없을 때)

```sh
cd ~/sumin_data/sook && git pull
PYTHONPATH=$PWD/src:$PWD ./.venv-lm/bin/python -m unittest tests.test_real_cited tests.test_real_lm
REAL_VARIANTS="v1 rc rf" STAGES=realdata sh experiments/lm/run.sh
V1='REAL_TAG=v1 REAL_DATA=data/processed/lm-real-v1'
# (1) 학습 전 모델과 프롬프트 방법: 얼마나 어려운가
env $V1 REAL_SPLITS="rc-test rf-test" STAGES=realeval REAL_RUNS=base \
    REAL_MODES="auto recall cutoff-meta s2a audit view" sh experiments/lm/run.sh
# (2) v0로 학습한 기존 어댑터가 v1로 옮겨 가는가
env $V1 REAL_SPLITS="rc-test rf-test" TRAIN_DATA=real STAGES=realeval \
    REAL_RUNS="cad+-s777 view-cut-bal-s777" sh experiments/lm/run.sh
# (3) v1로 학습: SFT 대 우리 방법
env $V1 REAL_SPLITS="rc-test rf-test" TRAIN_DATA=real-v1 STAGES="train realeval" SEEDS=777 \
    CONDS="cad+ view-cut-bal" SFT0=no REAL_RUNS="cad+-s777 view-cut-bal-s777" sh experiments/lm/run.sh
# 결과
for d in lm-Qwen3-8B lm-Qwen3-8B-real lm-Qwen3-8B-real-v1; do for s in rc-test rf-test; do
  echo "== $d $s"; python3 scripts/factorial_cells.py experiments/runs/$d/eval-real-v1/* --split $s; done; done
python3 scripts/real_breakdown.py experiments/runs/lm-Qwen3-8B-real-v1/eval-real-v1/* --split rf-test
```
해시 확인: `data/processed/real/cited/manifest.json`의 test.jsonl `9bfa78013e23…`, facts test.jsonl `f6480d00818e…`.

## 8. 판정 기준 (결과를 보기 전에 정함)

- (3)에서 cad+가 cited·facts 모두 joint 95% 이상이면 v1도 쉽다. 그 경우 §9의 joint 단계를 만든다.
- cad+와 우리 방법의 차이는 누출 효과(E11 − E10)와 joint로 보고, seed 3개와 paired bootstrap 구간 없이는 우위를 쓰지 않는다.
- facts에서 우리 방법이 SFT보다 나쁘면 그대로 보고한다. 범위 단계가 날짜가 드러나지 않는 제약에서 실패한다는 결과도 RQ2의 답이다.

## 9. 다음 단계 후보

1. **joint (여러 조문)**: 한 판결이 조문 2–4개를 서로 다른 개정으로 인용한다. 한 파일에서 일부 인용은 표기가 있고 일부는 없게 하면, 같은 입력에서 어떤 결론은 고치고 어떤 결론은 지켜야 한다. 문제 정의(선택적 수정)에 가장 가깝고 난이도가 출력 수에 따라 오른다. `real.py`의 단일 출력 가정을 풀어야 한다.
2. **공개 데이터셋 변환** (아래 표). TimeQA와 KoLEG는 기록과 날짜가 이미 주석되어 있어 2×2로 옮길 수 있다.
3. 기존 기준선 전부(DPO, GRPO, TCFT식, TEMPO식)를 실데이터로 다시 학습해 표 2를 채운다. `tcft`와 `grpo-tempo`는 실데이터 경로가 구현되어 있으나 GPU에서 돌려 본 적이 없다.

## 10. 받아 둔 공개 데이터셋 점검 (파일로 확인한 것만)

| 데이터셋 | 출처 | 분할 | 내용 | 우리 과제로 |
|---|---|---|---|---|
| TimeQA | NeurIPS 2021 D&B, BSD-3 | train 3,561 / dev 750 / test 750 (주석된 항목) | 위키피디아 인물·기관의 시간별 사실(시작–끝, 답) | 사실 2개 이상인 항목 3,252 / 707 / 682. 기록 + 기준일 형식으로 변환 가능. 영어, 비법률 |
| KoLEG | Findings of EMNLP 2025, 라이선스 파일 없음 | train / test, 순차 개정 4단계 | 한국 법령 조·항·호의 개정 전후와 시행기간 | 판본 2개 이상 356단위(58개 법령). 평가용으로 변환 가능. 재배포는 변환 스크립트로만 |
| overruled | JURIX 2025, CC BY-NC-SA | 평가 236건 | 미국 대법원 판례 변경 관계 | 긴 문맥 평가 전용. 2×2로 옮기려면 기록 단위 정의가 필요 |
| LegalReasoningBench | NeurIPS 2026 | 평가 | 유럽인권재판소 제11조 사건의 요건별 결론 | 시간 제약이 없음. 쓰지 않음 |
| LexTemporis | 프리프린트 | 평가 | 기준일별 실행 가능한 법 규칙 합성 | 과제가 다름. Related Work 인용 |
| TempReason | ACL 2023 | 있음(HF) | 시간 추론 QA | 저장소에 데이터 없음. huggingface.co가 이 작업공간에서 막혀 있음 |

작업공간의 셸은 GitHub과 패키지 저장소만 닿는다. huggingface.co와 law.go.kr은 막혀 있다(네트워크 설정에서 허용해야 함). 이번 확장은 GitHub의 legalize-kr로 했다.
