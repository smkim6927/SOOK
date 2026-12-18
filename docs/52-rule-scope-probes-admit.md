# 52. 구현: 규칙 범위(A), 프로브, 임베딩 범위 모듈(C)과 실행 순서 (2026-12-17)

50번 §9의 가설(H1–H6, G, R1–R4)을 돌릴 수 있게 코드를 만들었다. 12/17 사용자 결정: 순서는 추천대로, 범위는 전부.
이 문서는 만든 것, 이 작업공간에서 확인한 것, HPC 실행 순서, 확인하지 못한 것을 적는다. 가설과 기각 조건은 50번 §9가 기준이다.

## 1. 만든 것

| 항목 | 가설 | 코드 | 이 작업공간에서 확인한 것 |
|---|---|---|---|
| A. 규칙 범위 | A, R3 | `real.scope_rule / read_rule / rule_late`, 평가 모드 `view-rule`, 학습 조건 `view-rule` | 규칙에서 프로그램이 만든 목록이 정답 목록과 같다: 실데이터 114,376건 전부. 스크립트 모델 끝단 실행. 학습 행 테스트(CPU) |
| 날짜 역할 `rr` | H3 | `scripts/build_real_probes.py` (role) | 검증 오류 0. 쌍둥이 family 시험 394쌍 |
| 경계 넘기 | R2 | 같은 스크립트 (stay, cross) | 검증 오류 0. 종류마다 400 family |
| 날짜 이동 | R1 (H4 대체) | 같은 스크립트 (shiftin, shiftout) | 검증 오류 0. 종류마다 400 family |
| 긴 파일 `rl` | H6 | 같은 스크립트 (long) | 검증 오류 0. 조문 4 / 10 / 20개 |
| 임베딩 범위 모듈 | H1, H2, H5, G | `src/sook/lm/admit.py`, 평가 모드 `view-file` | 작은 문자 모델로 네 손실 학습·복원·목록 전달 테스트. 실제 HF 인코더(e5-small)로 CPU에서 세 손실 4 step씩, cross·bce는 600건 × 2 epoch 학습과 복원 |
| 연대별 분해 | H4 첫 단계 | `scripts/real_breakdown.py` | 조건 행 추가 |
| 결과표 | 전부 | `scripts/probe_report.py`, `python -m sook.lm.admit report` | 스크립트 모델 출력으로 확인 |
| 실행 단계 | | `experiments/lm/run.sh`의 `probes`, `admit`; `realeval`에 `view-rule`, `view-file` | 문법 검사만 |

기존 데이터는 바뀌지 않았다. 다시 만들어 확인한 해시: lm-real `7fc9693af1c7`, lm-mix `26689efce95b`, lm-real-v3 `21601aec453d`.

## 2. A: 범위를 목록이 아니라 규칙으로

범위 단계에서 모델은 뺄 기록의 id를 나열하지 않고 제약이 정하는 한계만 쓴다. 프로그램이 기록의 날짜와 비교해 뺄 기록을 정한다. 기록 삭제와 답 단계는 그대로다.

```
{"until": "2013-10-26", "by": "promulgated", "through": true}      한계 없음: {"until": null}
joint: {"A": {"until": "1990-01-13", "by": "promulgated", "through": false}, "B": {"until": null}}
```
- `until`: 한계 날짜. `by`: 그 날짜와 비교할 기록의 날짜(공포 `promulgated`, 시행 `effective`, 선고 `pronounced`, 시작 `start`). `through`: 한계 날짜 당일의 기록을 쓸 수 있는가.
- cited와 joint는 법원 인용 문구에서 날짜를 읽어야 하고("개정되기 전의 것"이므로 `through`는 false), role은 제약 문장에서 `by`를 골라야 한다. 나머지 종류는 제약 문장의 날짜를 옮겨 적는 일이다. 날짜가 적힌 과제에서 A는 사실상 날짜 필터라는 50번의 한계는 그대로다.
- facts는 한계가 적힌 날짜가 아니라서 규칙이 없다. facts만 기존 목록 방식을 쓴다.
- 한계는 기록과 무관하다. 같은 family의 C10과 C11은 범위 정답이 같다. 목록 방식에서 생기던 나열 오류가 구조적으로 없다.
- 학습 조건 `view-rule`은 `view-cut-bal`과 쌍, 순서, 범위 행 수가 같고 범위 프롬프트와 정답만 다르다.
- 범위 통계에 `rule_exact`(한계 자체가 맞은 비율)를 추가했다. 기존 `exact / precision / recall`은 규칙에서 만든 목록으로 계산한다.

## 3. 프로브: 실제 기록 위의 섭동 (평가 전용, `data/processed/lm-real-probes`)

모든 정답은 명시된 규칙으로 다시 계산했다. 검증은 다른 경로로 한 번 더 한다(늦은 기록을 지우고 제약을 없앤 파일에 규칙을 적용해도 같은 답인가).

| 프로브 | 바꾸는 것 | 기대 | split | family |
|---|---|---|---|---|
| stay | 기준일을 어떤 기록 날짜도 넘지 않게 옮김 | 모든 칸의 정답과 범위가 그대로 | `rs- rt- ms- mt-stay` | 각 400 |
| cross | 기준일을 토글 기록의 날짜 너머로 옮김 | after ↔ before가 뒤바뀜 | `…-cross` | 각 400 |
| shiftin | 파일의 모든 날짜를 같은 햇수만큼 옮김(학습 범위 안) | 정답 그대로 | `…-shiftin` | 각 400 |
| shiftout | 같은 이동, 학습 파일의 어느 해보다 뒤로 | 정답 그대로 | `…-shiftout` | 각 400 |
| role | 공포일 ≤ X < 시행일인 X에서 제약만 "공포된" ↔ "시행된" | 쌍둥이의 답이 갈림 | `rr-test` | 788 (394쌍) |
| long | 같은 법의 다른 조문 3 / 9 / 19개를 한 파일에. 기준일은 모든 기록에 적용 | 답은 그대로, 범위 목록이 길어짐 | `rl-test` | 959 |

- role과 long은 train / dev도 있다(role 1,000쌍, long 2,000 family). 학습에 넣으려면 변형 이름에 `-with-rr`, `-with-rl`을 붙인다.
- 빠진 family의 사유는 `data/processed/real/probes-manifest.json`의 `dropped`에 있다. 큰 것: 공포일과 시행일이 같은 판본(role), 기록 순서와 시행 순서가 다른 조문(지방자치법, 50번 §5), 연 단위 기준일에 옮길 자리가 없는 경우(tenure stay 163).
- 날짜 이동은 기록 머리의 날짜만 바꾼다. 조문 본문 안에 인용된 날짜는 그대로다. 실제 기록의 날짜를 고친 것이므로 논문에서는 섭동 시험으로 적는다.
- long은 기록 글을 60자로 자르고 다른 조문은 최근 판본 3개만 보여 준다. 조문 20개 파일은 기록이 중앙값 52개(최대 65개), 글자 수 최대 6,816자다. 프롬프트가 `max_model_len` 8192를 넘으면 `Generator`가 가운데를 잘라 기록이 빠진다. HPC에서 잘린 수를 확인하고, 있으면 `REAL_MAXLEN=16384`로 다시 돌린다.
- 해시: `probes-manifest.json` `b9cca701b629`, `lm-real-probes/manifest.json` `099b61e5e67b`. HPC의 `probes` 단계가 같은 값을 찍어야 한다.

## 4. 임베딩 범위 모듈 (`sook.lm.admit`)

파일의 질문·제약과 기록을 인코더로 점수화하고, 문턱 아래 기록을 뺄 기록으로 본다. 목록은 `--mode view-file`로 답 단계에 넘긴다.

| | 내용 |
|---|---|
| `bi` (C1) | 질의와 기록을 따로 인코딩, 코사인. 로짓 = scale × 코사인 + offset (시작값은 데이터의 중앙값으로 맞춤) |
| `cross` (C2) | 질의와 기록을 함께 인코딩, 선형 머리 |
| `bce` | 기록마다 허용 / 제외 라벨 |
| `trpo` | TPOUR식 감독: 적용되는 기록 하나 대 같은 파일의 나머지. λ·InfoNCE + (1−λ)·선호(고정된 초기 점수 대비). λ 기본 0.925 |
| `bce+pref` | bce + (허용, 제외) 쌍의 선호 항 |
| `bce+cons` | bce + 기준일을 기록 날짜를 넘지 않게 옮겨도 점수가 같아야 한다는 항 |
| `frozen` | 학습 없이 코사인만 (E1) |

- 지표: AUROC(허용 대 제외), 파일 안 AUROC, 경계 쌍(가장 오래된 허용 기록 > 한계 직후의 제외 기록), top-1, 한계까지의 거리별 평균 점수, dev 문턱에서의 집합 일치·정밀도·재현율. "아무것도 빼지 않을 때의 집합 일치"를 옆에 적는다(제외 기록이 없는 사례가 많아 기준선이 높다).
- `trpo`는 TPOUR의 재현이 아니다. momentum 인코더와 negative queue 대신 고정된 초기 인코더와 같은 파일의 기록을 쓴다. 논문에는 "TPOUR-style"로 적는다.
- 인코더별 pooling과 접두어는 모델 카드 방식으로 자동 설정한다(e5, Qwen3-Embedding, bge-m3).
- 학습 한 step에는 파일당 기록을 최대 8개만 넣는다(`--max-records`. 제외 기록과 적용 기록은 항상 포함). 큰 인코더(Qwen3-Embedding-0.6B)를 학습할 때는 `ADMIT_ARGS="--batch 8"`부터 시작한다. 평가는 모든 기록을 쓴다.

### 예비 결과 (이 작업공간, CPU, 학습 없음, split당 200건. 논문 수치 아님)

| 인코더 | split | AUROC | 파일 안 AUROC | 경계 쌍 | top-1 |
|---|---|---:|---:|---:|---:|
| multilingual-e5-small | rs-test | 27.2 | 18.5 | 17.3 | 61.5 |
| | rc-test | 43.4 | 26.0 | 14.8 | 46.0 |
| | rt-test | 40.6 | 36.3 | 39.6 | 52.5 |
| | rk-test | 41.6 | 27.9 | 26.9 | 72.0 |
| mcontriever | rs-test | 30.6 | 30.0 | 28.9 | 62.0 |
| | rc-test | 37.4 | 31.5 | 24.1 | 45.5 |
| | rt-test | 47.0 | 50.2 | 45.8 | 55.0 |
| | rk-test | 50.3 | 38.1 | 36.5 | 63.5 |

- H1의 기각 조건(AUROC > 0.7 또는 경계 쌍 ≥ 70%)에 걸리지 않는다. 두 인코더 모두 AUROC가 0.5 이하이고 경계 쌍은 15–46%다: 제외돼야 할 기록이 허용 기록보다 점수가 높거나 구별이 없다.
- e5-small의 거리별 평균 점수는 거의 평평하다(rs: 한계 20년 전 0.851, 한계 직전 0.884, 한계 뒤 0.852–0.884). "가까울수록 높다"는 모양이라기보다 날짜에 거의 반응하지 않고, 늦은 판본 쪽이 조금 높다.
- 작은 인코더 둘과 표본 200건이다(경계 쌍은 split당 48–54개). 판정은 HPC의 인코더 4종, 전체 split으로 한다.

학습이 되는지 보는 작은 확인(e5-small, cross, bce, 학습 600건 × 2 epoch, CPU): rs-test의 파일 안 AUROC 84.2, 경계 쌍 100(학습 전 18.5, 17.3), rt-test 97.3, 100. 그런데 집합 일치는 "아무것도 빼지 않을 때"와 같다(rs 74.0, rt 76.0, 재현율 0): 파일 안의 순서는 맞히지만 파일을 가로지르는 문턱 하나는 아직 없다.
- **주의: 학습한 점수기는 파일 안 AUROC와 경계 쌍으로 판정하면 안 된다.** 제외 기록은 언제나 가장 최근 기록이라, 기준일을 읽지 않고 "오래된 기록일수록 높게"만 배워도 두 지표가 100이 된다. 학습한 점수기는 집합 일치와 `rs-cross`(같은 파일에서 기준일만 넘긴 것)로 판정한다. 두 지표는 학습 전 인코더(H1)에만 쓴다.

## 5. 실행 순서 (HPC, multi 큐가 끝난 뒤)

12/18: 아래 (1)–(5)는 `experiments/lm/queue-1218.sh`의 단계 1–6으로 묶었다(단계 3 = real-v3 seed 911·4041 추가, 단계 t = 표). v3 평가는 처음 평가한 split(ms mt rj rf rk)은 `eval-real-v3`, 나머지(rs ra rc rt)는 `eval-real-v3-rest`에 따로 쓴다: run.sh는 `summary.json`이 있는 폴더를 건너뛰므로 같은 폴더에 split을 더할 수 없다.

```sh
cd ~/sumin_data/sook && git pull
PYTHONPATH=$PWD/src:$PWD ./.venv-lm/bin/python -m unittest tests.test_real_lm tests.test_real_probes tests.test_admit
STAGES=probes sh experiments/lm/run.sh     # 마지막 두 줄: b9cca701b629 … probes-manifest.json / 099b61e5e67b … lm-real-probes/manifest.json
```

**(1) 끝난 어댑터로 프로브 평가 (학습 없음. R1, R2, H3, H6의 첫 판정).** v3 어댑터가 없으면 `TRAIN_DATA=real-v2`.
```sh
P='REAL_TAG=probes REAL_DATA=data/processed/lm-real-probes'
MOVED=$(for k in rs rt ms mt; do for p in stay cross shiftin shiftout; do printf '%s-%s ' $k $p; done; done)
env $P REAL_SPLITS="$MOVED rr-test rl-test" TRAIN_DATA=real-v3 STAGES=realeval \
    REAL_RUNS="cad+-s777 view-cut-bal-s777" sh experiments/lm/run.sh
env $P REAL_SPLITS="rr-test rl-test rs-stay rs-cross" STAGES=realeval REAL_RUNS=base \
    REAL_MODES="auto view view-rule" sh experiments/lm/run.sh
python3 scripts/probe_report.py experiments/runs/lm-Qwen3-8B-real-v3/eval-real-probes/* experiments/runs/lm-Qwen3-8B/eval-real-probes/*
python3 scripts/real_breakdown.py experiments/runs/lm-Qwen3-8B-real-v3/eval-real-v3/* --split rs-test   # 연대별 행
```

**(2) A 학습과 평가.**
```sh
V3='REAL_TAG=v3 REAL_DATA=data/processed/lm-real-v3'
env $V3 REAL_SPLITS="rs-test ra-test rc-test rf-test rj-test rt-test rk-test ms-test mt-test" TRAIN_DATA=real-v3 \
    STAGES="train realeval" SEEDS=777 CONDS="view-rule" SFT0=no REAL_RUNS="view-rule-s777" sh experiments/lm/run.sh
env $P REAL_SPLITS="$MOVED rr-test rl-test" TRAIN_DATA=real-v3 STAGES=realeval REAL_RUNS="view-rule-s777" sh experiments/lm/run.sh
```

**(3) 임베딩: 학습 없는 E1, 그다음 E2·E5.**
```sh
S="rs-test ra-test rc-test rf-test rj-test rt-test rk-test ms-test mt-test rr-test rl-test rs-stay rs-cross rs-shiftout"
for enc in facebook/mcontriever intfloat/multilingual-e5-base BAAI/bge-m3 Qwen/Qwen3-Embedding-0.6B; do
    ADMIT_ENCODER=$enc ADMIT_RUNS=frozen ADMIT_SPLITS="$S" STAGES=admit sh experiments/lm/run.sh
done
ADMIT_ENCODER=intfloat/multilingual-e5-base ADMIT_SPLITS="$S" SEEDS=777 STAGES=admit \
    ADMIT_RUNS="bi:bce cross:bce bi:trpo cross:bce+pref cross:bce+cons" sh experiments/lm/run.sh
ADMIT_ENCODER=intfloat/multilingual-e5-base ADMIT_SPLITS="$S" SEEDS=777 STAGES=admit \
    ADMIT_RUNS="bi:trpo" ADMIT_ARGS="--lam 0.5" ADMIT_TAG=lam05 sh experiments/lm/run.sh
cat experiments/runs/admit/report.md
```

**(4) G: 점수기의 목록으로 답하기.** 답은 `view-cut-bal` 어댑터가 한다.
```sh
env $V3 REAL_SPLITS="rj-test rk-test rc-test ms-test mt-test" TRAIN_DATA=real-v3 STAGES=realeval REAL_RUNS="view-cut-bal-s777" \
    REAL_MODES=view-file REAL_SCOPE=experiments/runs/admit/multilingual-e5-base-cross-bce-s777/eval sh experiments/lm/run.sh
```

**(5) R3 학습 곡선.** 종류당 family 50 / 200 / 800 / 전체, 세 조건.
```sh
REAL_VARIANTS="v3-f50 v3-f200 v3-f800" STAGES=realdata sh experiments/lm/run.sh
for n in f50 f200 f800; do
    env REAL_TAG=v3 REAL_DATA=data/processed/lm-real-v3 REAL_SPLITS="rs-test rc-test rj-test rt-test rk-test ms-test mt-test" \
        TRAIN_DATA=real-v3-$n STAGES="train realeval" SEEDS=777 CONDS="cad+ view-cut-bal view-rule" SFT0=no \
        REAL_RUNS="cad+-s777 view-cut-bal-s777 view-rule-s777" sh experiments/lm/run.sh
    env $P REAL_SPLITS="rr-test rs-shiftout rt-shiftout" TRAIN_DATA=real-v3-$n STAGES=realeval \
        REAL_RUNS="cad+-s777 view-cut-bal-s777 view-rule-s777" sh experiments/lm/run.sh
done
```

**(6) role을 학습에 넣는 경우(H3에서 처음 보는 날짜 역할이 어려울 때만).** `REAL_VARIANTS="v3-with-rr"` 뒤 `TRAIN_DATA=real-v3-with-rr`.

## 6. 어느 표로 판정하는가

| 가설 | 보는 곳 | 기각 조건 (50번 §9) |
|---|---|---|
| H1 | (3)의 frozen 행: AUROC, 경계 쌍 | AUROC > 0.7 또는 경계 쌍 ≥ 70% |
| H2 | (3)의 `bi-trpo` 대 `bi-bce`, `cross-bce`: top-1, 집합 일치(옆의 "아무것도 빼지 않을 때"와 함께), `rs-cross`. (4)의 ms·mt 질문별 정답 | 집합 일치 차이 < 3점 |
| H3 | (1)의 `rr-test`: 쌍둥이 정답률, 누출 효과(시행 쌍), 반영 비용(공포 쌍) | 지금 방법이 쌍둥이 정답률 90% 이상이면 어려운 축이 아니다 |
| H5 | (3)의 `cross-bce` 대 `+pref`, `+cons` (seed 3개로 넓힌 뒤) | +2점 이상이고 구간이 안 겹치면 그 항을 채택 |
| H6 | (1)의 `rl-test`를 조문 수별로(`groups`의 `long_4 / 10 / 20`), (3)의 `rl-test` 집합 일치 | 긴 파일에서 LM 목록과 차이 없음 |
| G | (4) 대 `view-cut-bal`의 rj·rk (누출 11.7, 23.9) | 낫지 않으면 E1 그림만 남긴다 |
| R1 | (1)의 shiftin, shiftout 대 원래 test | shiftout에서 joint 3점 넘게 하락 |
| R2 | (1)의 stay, cross | 둘 중 하나의 joint가 90% 미만 |
| R3 | (5) | 모든 크기에서 구간이 겹침 |
| R4 | 50번 §6 (2) | 50번 §7 |

## 7. 확인하지 못한 것과 주의

- **GPU 경로는 돌리지 않았다.** `view-rule` 학습, 임베딩 학습의 autocast와 LoRA(`--lora`, peft) 경로. 학습 행의 내용과 CPU의 작은 학습만 확인했다.
- **bi 점수기의 로짓 보정**(scale 20, offset은 중앙값)과 머리 학습률 1e-3은 내가 정한 시작값이다. 학습이 안 되면 먼저 볼 곳이다.
- **TPOUR 공개 체크포인트**가 있는지 확인하지 못했다. 표의 "TPOUR-style"은 우리 구현이다.
- **tenure 인물 겹침.** 시험 670명 중 20명이 학습에도 나온다. 19명은 다른 관계(예: 직위 대 정당)이고 1명은 같은 관계다. `real_breakdown.py`의 "subject also in training" 행으로 나눠 볼 수 있다.
- **전체 테스트**는 torch를 깔자 전에 건너뛰던 테스트 8개가 `rank_bm25`, `pyarrow`, `ijson`이 없어 오류를 낸다. 이번 변경 전 코드에서도 같다. 나머지는 통과한다.
- 합성 SOOK-JTD 사례에는 규칙 범위를 만들지 않았다. 합성 사례는 `view-rule`에서도 목록을 쓴다.
- H4의 "기준일 연도로 학습을 나누는 실험"은 만들지 않았다. R1의 shiftout이 같은 질문을 지방자치법 문제 없이 묻는다.
