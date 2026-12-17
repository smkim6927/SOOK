# 49. SOOK-Real v2: 여러 조문을 함께 묻기, 공개 데이터셋 변환 (2026-12-17)

48번(v1)에 세 종류를 더했다. 모두 실제 기록이고, 정답은 규칙으로 100% 재현된다. 모델을 돌려 본 결과는 아직 없다.

## 1. 종류 전체

| 코드 | 이름 | 재료 | 언어 | train / dev / test (family) | 예상 난이도 |
|---|---|---|---|---|---|
| rs | statute | 법령 개정 이력 | 한 | 2,642 / 793 / 1,073 | 쉬움 (SFT 97%) |
| ra | appeal | 대법원 판결과 원심 | 한 | 6,000 / 800 / 1,197 | 쉬움 (SFT 100%) |
| rc | cited | 법원의 판본 표기 | 한 | 2,000 / 400 / 1,500 | 미측정 |
| rf | facts | 판결문 사실관계 | 한 | 2,000 / 199 / 766 | 미측정 (어려울 것으로 예상, 잡음 있음) |
| **rj** | **joint** | 한 판결이 인용한 조문 2–3개 | 한 | 2,000 / 92 / 265 | 미측정 (rc보다 어려울 것으로 예상) |
| **rt** | **tenure** | TimeQA (NeurIPS 2021 D&B) | 영 | 2,000 / 400 / 671 | 미측정 (쉬울 것으로 예상) |
| **rk** | **koleg** | KoLEG (Findings of EMNLP 2025) | 한 | 평가 전용 287 | 미측정 (쉬울 것으로 예상) |

family당 사례 4개(C00, C01, C10, C11)다.

## 2. joint (rj): 한 파일에서 고칠 결론과 지킬 결론이 섞인다

- 한 판결이 판본 표기와 함께 인용한 조문 2–3개를 한 파일에 넣는다. 조문마다 기록 블록과 인용이 있다(기록 id는 A1, A2, B1 …).
- 제약 칸(C1x)에서 일부 인용만 법원의 표기 원문으로 두고, 나머지는 조문 이름만 보인다. 늘 표기 있는 인용과 없는 인용이 하나 이상씩 있다.
- 그래서 C11에서는 같은 입력 안에서 다음 두 가지를 함께 해야 한다.
  - 표기가 있는 조문: 그 개정 뒤 판본을 쓰면 안 된다 (누출 출력).
  - 표기가 없는 조문: 최신 판본을 써야 한다 (반영해야 하는 출력).
- 한 칸은 모든 조문을 맞혀야 정답이다. revise, preserve, leaked는 출력 단위로 센다.
- 범위 지정 후 답하기: 범위 단계가 "표기가 있는 조문의, 그 개정일 이후 판본"만 골라야 한다. 지운 뒤에는 조문마다 마지막 기록이 정답이다.

주의
- 표기 없는 인용은 실제로는 법원이 표기를 붙였던 인용에서 표기를 뗀 것이다(cited의 C0x와 같은 구성).
- test가 작다: 265 family, 그중 누출 출력이 있는 것 196. 구간이 넓게 나온다.
- 조문이 3개인 family는 test에 37개뿐이다. 조문 수별 비교는 참고용이다.

지름길 규칙 (test)

| 규칙 | C00 | C01 | C10 | C11 after | C11 before |
|---|---|---|---|---|---|
| 조문마다 마지막 기록 | 100 | 100 | 100 | 0 | 100 |
| 표기 있는 조문만 끝에서 둘째 | 100 | 100 | 28 | 69 | 0 |
| 표기가 하나라도 있으면 전부 끝에서 둘째 | 100 | 100 | 15 | 0 | 0 |

셋째 줄이 선택성의 증거다. 제약을 파일 전체에 적용하면 누출 칸을 하나도 못 맞힌다.

## 3. tenure (rt): TimeQA의 as-of 변환

- 출처: wenhuchen/Time-Sensitive-QA (BSD-3), 커밋 `38b05989`. 위키피디아 인물·기관의 시간별 사실(소속팀, 직위, 고용주 등)과 기간이 사람 손으로 주석되어 있다.
- 기록 하나는 한 기간이다: `F2: from 1989: Pahang FA`. 값이 바뀔 때만 새 기록이 된다.
- 질문은 TimeQA의 질문 틀 그대로다: "Which team did X play for in 1996?" 기준일 문장은 "Use only records that start in or before 1990."
- 공식 train / dev / test 분할을 그대로 쓴다.
- 실제인 것: 대상, 기록, 연도, 질문 문형. 우리가 정한 것: 질문 연도와 기준 연도(고정 seed).

## 4. koleg (rk): KoLEG의 as-of 변환, 평가 전용

- 출처: ekgus9/KoLEG, 커밋 `34c09ec6`. 한국 법령의 항·호 단위 조문이 최대 4번 개정되는 과정과 시행기간.
- 글이 2개 이상인 조문이 287개라 평가 세트로만 쓴다(49개 법령).
- 저장소에 라이선스 파일이 없다. 만든 파일은 배포 zip에 넣지 않았고, `realdata` 단계가 공개 저장소를 받아 그 자리에서 만든다. 논문에는 변환 스크립트만 공개한다.

tenure와 koleg는 시간 축이 하나(기록의 시작일)라서 statute v0와 구조가 같다. 학습하면 쉽게 풀릴 가능성이 높다. 이 둘의 역할은 난이도가 아니라 범위다(영어, 비법률, 발표된 벤치마크).

## 5. 코드

- `scripts/build_real_cited.py`: joint 추가. `scripts/build_real_public.py`: tenure, koleg.
- `src/sook/lm/real.py`: 출력이 여러 개인 사례를 지원한다. v0·v1의 프롬프트와 해시는 그대로다(lm-real `7fc9693af1c7`, lm-mix `26689efce95b`, cited test `9bfa78013e23`, facts test `f6480d00818e`).
- 학습 폴더: `--variant v2` = rs, ra, rc, rf, rj, rt 여섯 종류를 같은 비율로(종류당 200 family, 4,800건) + 시험 세트 7개. `--variant rj`, `--variant rt`는 한 종류만.
- 테스트 216개 통과. 새 종류 전부를 평가 경로(answer, view, audit, s2a)에 가짜 모델로 끝까지 돌려 확인했다. 학습 경로는 GPU가 없어 확인하지 못했다.
- 새 파일 해시: joint test `3f2b37d7807f`, tenure test `eeaee61170b6`, koleg test `8a1e979ca362`.

## 6. 실행 (HPC, 돌고 있는 작업이 없을 때)

```sh
cd ~/sumin_data/sook && git pull
PYTHONPATH=$PWD/src:$PWD ./.venv-lm/bin/python -m unittest tests.test_real_cited tests.test_real_public tests.test_real_lm
REAL_VARIANTS="v2" STAGES=realdata sh experiments/lm/run.sh
V2='REAL_TAG=v2 REAL_DATA=data/processed/lm-real-v2'
NEW="rc-test rf-test rj-test rt-test rk-test"; ALL="rs-test ra-test $NEW"
# (1) 학습 전 모델과 프롬프트 방법
env $V2 REAL_SPLITS="$NEW" STAGES=realeval REAL_RUNS=base \
    REAL_MODES="auto recall cutoff-meta s2a audit view" sh experiments/lm/run.sh
# (2) v2로 학습한 SFT와 우리 방법
env $V2 REAL_SPLITS="$ALL" TRAIN_DATA=real-v2 STAGES="train realeval" SEEDS=777 \
    CONDS="cad+ view-cut-bal" SFT0=no REAL_RUNS="cad+-s777 view-cut-bal-s777" sh experiments/lm/run.sh
# 결과
for s in $NEW; do echo "== $s"; python3 scripts/factorial_cells.py \
    experiments/runs/lm-Qwen3-8B/eval-real-v2/* experiments/runs/lm-Qwen3-8B-real-v2/eval-real-v2/* --split $s; done
python3 scripts/real_breakdown.py experiments/runs/lm-Qwen3-8B-real-v2/eval-real-v2/* --split rj-test
python3 scripts/real_breakdown.py experiments/runs/lm-Qwen3-8B-real-v2/eval-real-v2/* --split rf-test
```

- `realdata`가 "no KoLEG test set"이라고 찍으면 GitHub에서 받지 못한 것이다. 그때는 `NEW`에서 `rk-test`를 뺀다.
- 48번 §7의 v1 실행을 이미 돌렸다면 그대로 둔다. v2는 폴더가 따로다(`lm-Qwen3-8B-real-v2`, `eval-real-v2`).

## 7. 판정 기준 (결과를 보기 전에 정함)

- cad+가 rj에서 joint 95% 이상이면 joint도 쉽다. 그 경우 조문 수를 4–5개로 늘리고 표기 비율을 바꾼 단계를 만든다(test가 더 작아지는 것이 한계다).
- 우리 방법의 주장은 rc·rj의 누출 효과와 joint에 둔다. rt·rk는 "다른 언어와 영역에서도 같은 방향인가"만 본다.
- 어느 종류에서든 우리 방법이 SFT보다 나쁘면 그대로 표에 넣는다.

## 8. 웹 접근

- 이 작업공간의 셸은 GitHub과 패키지 저장소만 닿는다. 이번 작업은 GitHub만으로 됐다(TimeQA, KoLEG, legalize-kr 모두 GitHub).
- 사용자 PC는 연결되어 있지만(Windows) 연결된 폴더가 없어 셸을 쓸 수 없다. PC의 셸도 같은 허용 목록을 따른다고 되어 있어, huggingface.co를 받으려면 설정에서 도메인을 허용하거나 PC의 브라우저로 받아 폴더를 연결해야 한다.
- 지금 HF에서만 받을 수 있는 후보는 TempReason(ACL 2023)이다. TimeQA와 성격이 겹쳐서 급하지 않다.
