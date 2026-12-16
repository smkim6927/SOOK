# 47. 경쟁 방법과 평가 구성 계획 (2026-12-16)

§4의 1–3번은 구현했다 (§6). 4–5번은 남아 있다.

## 1. TEMPO가 비교한 방식 (참고 틀)

TEMPO (Zhang and Stadie, NeurIPS 2026, arXiv 2605.18843) 표 2의 구성이다.

| 축 | TEMPO | 우리가 맞출 것 |
|---|---|---|
| 방법 | Temporal Hint, RAG, TimeSPEC, TEMPO | §2의 4개 군 |
| 과제 | 주식 순위, 연봉, 판결 예측 (3개) | SOOK-JTD, SOOK-Real 2개, 공개 3개 |
| 모델 | Qwen3-30B-A3B, Qwen3.5-35B-A3B | Qwen3-8B, Llama-3.1-8B |
| 대조군 | Control: 모델 컷오프 뒤 사례 (누출 불가능한 바닥) | C10 칸, 그리고 모델 컷오프 뒤 판결 |
| 지표 | OLR, Perf, Cov | 누출 효과, C11 정답률, joint, 보존 비용 |
| 부가 | 추론 비용 표, 보상 설계 변천, 모드 전환 추이 | 비용 표, 학습 추이, 조건별 분해 |

TEMPO에 없는 것: 과제 보상만 쓴 GRPO, SFT 기준선. 우리는 둘 다 있다.

## 2. 경쟁 방법 (주 결과 표의 행)

| 군 | 행 | 출처 | 상태 | 우리 설정으로 옮기는 법 |
|---|---|---|---|---|
| 프롬프트 | Temporal Hint | TEMPO 기준선 | 있음 (base + 기준일 문장) | 그대로 |
| 프롬프트 | Prompted cutoff | Gao et al., EMNLP 2025 | **추가** `cutoff-meta` | "기준일 뒤 정보는 모른다고 가정" 메타 프롬프트 |
| 프롬프트 | Recall | Asai et al., EMNLP 2026 | 있음 `recall` | 그대로 |
| 디코딩 | FinCAD식 대조 디코딩 | Li et al., EMNLP 2026 | **추가** `ctxdec` | 늦은 기록을 넣은 입력과 뺀 입력의 logit 차로 보정. 뺀 입력을 만들 정보가 필요해 강한 가정임을 밝힌다 |
| 다시 쓰기 | System 2 Attention | Weston and Sukhbaatar, 2023 | **추가** `s2a` | 모델이 사례를 자유롭게 다시 쓰고 답한다 (우리는 id만 내고 프로그램이 다시 쓴다) |
| 사후 감사 | TimeSPEC식 | Zhang and Stadie, Findings of EMNLP 2026 | **추가** `audit` | 답과 근거 id 생성 → 같은 모델이 기준일 뒤 근거 판정 → 걸리면 다시 생성 (호출 3회) |
| 학습 | SFT 쌍 증강 | Kaushik et al., ICLR 2020 | 있음 `cad`, `cad+`, `cad++` | 그대로 |
| 학습 | DPO | Rafailov et al., NeurIPS 2023 | 있음 `dpo` | 그대로 |
| 학습 | GRPO (정답 보상) | Shao et al., 2024 | 있음 `grpo` | 그대로 |
| 학습 | RLCR | Damani et al., ICLR 2026 | 있음 `rlcr-only` | 그대로 |
| 학습 | TCFT식 | Ding et al., NeurIPS 2026 | 있음 `tcft`, `tcft-mix` | 그대로 |
| 학습 | TEMPO식 | Zhang and Stadie, NeurIPS 2026 | **추가** `grpo-tempo` | 누출이 있으면 exp(−0.5·n), 없으면 정답 보상. 누출 판정은 resolver로 한다 (LLM 판정기 없음, 그들에게 유리한 조건) |
| 우리 | scope-then-answer | — | 있음 `view-cut-bal` | — |
| 상한 | oracle scope | — | 있음 `view-oracle` | — |

인용만 하고 비교하지 않는 것
- DatedGPT, ChronoBERT류: 처음부터 다시 사전학습한다. 8B LoRA 예산과 비교할 수 없다.
- Merchant and Levy (2025): 잊을 정보와 남길 정보로 각각 미세조정한 소형 모델 한 쌍이 필요하다.

정직하게 적을 점
- 위 방법들은 대부분 가중치 누출(모델이 외운 미래)을 겨냥한다. 우리는 입력 안 늦은 기록의 누출이다. 그래서 모든 이식에 "-style"을 붙이고 차이를 표 아래에 적는다.
- 우리가 이긴다는 보장은 없다. 특히 `audit`와 `s2a`는 우리 설정에서도 누출을 0 가까이 낮출 수 있다. 그 경우 주장은 "더 낮은 누출"이 아니라 비용(추가 호출 1회 대 2–3회)과 보존(C01 비용, 다시 쓰기 오류율)으로 옮긴다.
- 결과가 나오기 전에는 우수하다고 쓰지 않는다.

## 3. 평가 구성 (표와 그림)

### 표 2 (주 결과): 방법 × 데이터 × 모델
- 열: SOOK-JTD f-test (IID, OOD), SOOK-Real statute test, SOOK-Real appeal test.
- 지표: 누출 효과(E11 − E10), C11 정답률, joint, 수정 비용(E01 − E00).
- 모델 2개, 학습 방법은 seed 3개 평균과 paired bootstrap 구간.

### 표 3 (공개 벤치마크): 학습이 다른 능력을 해치지 않는가
- ExAnte (leak, after-correct), Belief-R (update, maintain), ALTER (GOD, CSD).
- 행: base, cad+, dpo, tcft-mix, grpo-tempo, view-cut-bal.

### 표 4 (학습 데이터): 합성만 / 실데이터만 / 둘 다
- 학습 조건 3개 × 시험 4개 (JTD, statute, appeal, 그리고 statute로 학습해 appeal로 시험하는 전이).

### 조건별 분해 (그림 또는 부록 표)
| 조건 | 묻는 것 | 필요한 작업 |
|---|---|---|
| 기준일과 늦은 기록의 거리 (일) | 가까울수록 누출이 느는가 | 메타데이터로 구간 나누기 (새 실행 없음) |
| 기록 수, 늦은 기록 수 | 길어지면 범위 지정이 무너지는가 | 구간 나누기 |
| 기준일 문장 바꿔 쓰기 3종 | 문구에 과적합했는가 | 시험 세트 변형 생성 |
| `<개정 …>` 표시 제거 | 날짜 단서에 기대는가 | statute 변형 생성 |
| 대조군: 늦은 기록 없음 (C10) | 누출이 없을 때의 바닥 | 이미 있음 |
| 대조군: 모델 컷오프 뒤 판결 | 외운 지식 없이도 같은가 | appeal test를 선고 연도로 나누기 (Llama 컷오프 2023-12) |
| 추론 비용 | 호출 수, 생성 토큰 | 평가 로그에서 집계 |
| 학습 추이 | 범위 정확도와 누출이 함께 움직이는가 | 체크포인트 3개 평가 |

## 4. 구현 순서 (확인 뒤)

1. SOOK-Real → LM 학습 형식, 조건 `real`, `synth`, `real+synth` (HPC 학습의 선행 조건)
2. 평가 모드 `cutoff-meta`, `s2a`, `audit` (추론만, 두 서버 모두)
3. 학습 조건 `grpo-tempo`
4. `ctxdec` (로컬 모델 전용, logit 접근 필요)
5. 시험 세트 변형 (문장 바꿔 쓰기, 표시 제거)과 `paper_tables.py`

일정: 1–3은 12/18까지 코드, 12/19–24 실행, 12/27 표·그림 동결.

## 5. 결정 (12/16)

- `ctxdec`: 부록.
- MHEB: 본문에서 제외하고 인용만 한다. 시간이 남으면 부록.
- API 모델: 표 2와 따로, 표 1(왜 학습이 필요한가)에 둔다. 우선 `openai/gpt-oss-120b`, `anthropic/claude-sonnet-5`.

본문 표
| 표 | 질문 | 행 | 열 |
|---|---|---|---|
| 1 | 큰 모델과 프롬프트로 풀리는가 | API 모델 2개 + 학습 전 8B 2개 × (기본, recall, cutoff-meta, s2a, audit, view) | JTD f-test, statute, appeal |
| 2 | 어떤 학습이 돕는가 | SFT, DPO, GRPO, RLCR, TCFT식, TEMPO식, 우리, oracle | JTD IID·OOD, statute, appeal × 모델 2개 |
| 3 | 다른 능력을 해치지 않는가 | base, cad+, dpo, tcft-mix, grpo-tempo, 우리 | ExAnte, Belief-R, ALTER |
| 4 | 실데이터로도 성립하는가 | 합성 / 실데이터 / 둘 다 | JTD, statute, appeal |

## 6. 구현 (12/16)

### 6.1 SOOK-Real 학습 형식 (`src/sook/lm/real.py`)
- 실제 사례를 JTD와 같은 답 형식으로 옮긴다: `{"versions": {"A": "v1"}, "decisions": {}}` (appeal은 `stands` / `set_aside`). 학습 목적 함수, 채점, 2×2 요약을 그대로 쓴다.
- `python -m sook.lm.real`이 두 폴더를 만든다. 학습 예제 수는 합성 학습 세트(4,800)와 같다.
  - `data/processed/lm-real`: 실데이터만 (statute 600 family + appeal 600 family).
  - `data/processed/lm-mix`: 합성 family 절반 + 실데이터 절반.
  - 두 폴더 모두 시험 세트 `rs-test` (4,292), `ra-test` (4,788)를 갖는다.
- 해시(기계 간 비교용): lm-real `7fc9693af1c7`, lm-mix `26689efce95b`.
- scope-then-answer: 늦은 기록을 뺀 글을 빌드 스크립트와 같은 방식으로 다시 만든다. 43,648건 전부에서 다시 만든 글이 원문과 같다.
- 주의: appeal 원자료의 `late_records`는 기준일이 없는 C01에도 R2를 적는다. scope 정답은 기준일이 있을 때만 날짜로 계산한다.
- 실데이터나 혼합 데이터에는 v2 세계가 400개보다 적다. `view-cut-bal`의 scope 전용 행은 다른 기준일 세계로 400개까지 채운다. 합성 데이터에서는 동작이 바뀌지 않는다.

### 6.2 평가 모드 (`src/sook/lm/evaluate.py`)
| 모드 | 호출 수 | 내용 |
|---|---|---|
| `cutoff-meta` | 1 | "기준일 뒤 일은 일어나지 않았다고 가정"하는 문단을 붙인다 |
| `s2a` | 2 | 모델이 사례를 자유롭게 다시 쓰고 답한다. `late_kept`, `lost`로 다시 쓰기 오류를 센다 |
| `audit` | 1–3 | 답과 근거 id → 근거 중 기준일 뒤 기록 판정 → 걸리면 다시 생성. `calls_per_case`를 남긴다 |

### 6.3 `grpo-tempo` (`src/sook/lm/train.py`)
- TEMPO 식 2–4의 모드 관문을 따른다: 한 묶음(group)에서 표본 하나라도 누출하면 모든 표본의 보상이 exp(−0.5·누출 출력 수)이고, 아니면 `grpo`의 정답 보상이다.
- 원 논문과 다른 점: 누출은 resolver로 정확히 센다(LLM 판정기 없음). 묶음 크기 4, LoRA rank 17, step 100은 우리 `grpo`와 같다(원 논문 12, 32, 약 70–210). coverage 등 품질 관문은 없다. 표에는 "TEMPO-style"로 적는다.

### 6.4 실행

SOOK-Real 파일은 저장소의 `data/release/SOOK-Real-v0.zip`에 있고, `realdata` 단계가 알아서 푼다.

HPC (돌고 있는 작업이 없을 때)
```sh
cd ~/sumin_data/sook && git pull
PYTHONPATH=$PWD/src:$PWD ./.venv-lm/bin/python -m unittest tests.test_real_lm tests.test_view
STAGES=realdata sh experiments/lm/run.sh          # 해시 두 줄이 6.1과 같은지 확인
# 표 2: TEMPO식 (grpo-s777이 이미 있으면 건너뛴다)
STAGES="train eval" SEEDS=777 CONDS="grpo grpo-tempo" SFT0=no sh experiments/lm/run.sh
# 표 2 실데이터 열: 합성으로 학습한 기존 어댑터
STAGES=realeval REAL_RUNS="base cad+-s777 dpo-s777 grpo-tempo-s777 tcft-mix-s777 view-cut-bal-s777" sh experiments/lm/run.sh
# 표 4: 실데이터만, 둘 다
TRAIN_DATA=real STAGES="train eval realeval" SEEDS=777 CONDS="cad+ view-cut-bal" SFT0=no \
    REAL_RUNS="cad+-s777 view-cut-bal-s777" sh experiments/lm/run.sh
TRAIN_DATA=mix STAGES="train eval realeval" SEEDS=777 CONDS="cad+ view-cut-bal" SFT0=no \
    REAL_RUNS="cad+-s777 view-cut-bal-s777" sh experiments/lm/run.sh
# 표 1의 8B 행: 학습 전 모델의 프롬프트 방법
STAGES=realeval REAL_RUNS=base REAL_MODES="recall cutoff-meta s2a audit view" sh experiments/lm/run.sh
python3 scripts/factorial_cells.py experiments/runs/lm-Qwen3-8B/eval-real/* --split rs-test
python3 scripts/factorial_cells.py experiments/runs/lm-Qwen3-8B/eval-real/* --split ra-test
```

연구실 서버 (표 1; 키는 셸에서만 export)
```sh
cd /home/infonet/sumin/sook && git pull
export PY_EVAL=$(command -v python3)
STAGES="data realdata" sh experiments/lm/run.sh
M="openai/gpt-oss-120b anthropic/claude-sonnet-5"
# 합성 시험 세트
API_MODELS="$M" API_MAIN=no API_MODES="answer recall cutoff-meta s2a audit view" API_MODE_SPLITS="f-test" \
    STAGES=api sh experiments/lm/run.sh
# 실데이터 시험 세트 (split당 300 family = 1,200건)
API_MODELS="$M" API_MAIN=no API_TAG=real API_DATA=data/processed/lm-real API_MODE_SPLITS="rs-test ra-test" \
    API_LIMIT=300 API_MODES="answer recall cutoff-meta s2a audit view" STAGES=api sh experiments/lm/run.sh
```
- 먼저 `python scripts/api_cost.py --model <id>`로 값을 확인한다. `s2a`는 사례 전체를 다시 쓰게 해서 출력 토큰이 가장 많다.
- 모델 ID가 OpenRouter에 그대로 있는지는 확인하지 못했다. 없으면 첫 요청에서 오류가 난다.

### 6.5 확인하지 못한 것
- 이 작업공간에는 GPU가 없어 학습 경로(`grpo-tempo`의 보상 관문, 실데이터로 하는 `view-cut-bal`·`tcft`)는 단위 테스트와 import만 통과했다. HPC 첫 실행에서 몇 step 로그를 본다.
- `tcft`의 실데이터용 비평 프롬프트는 구현했지만 테스트가 없다.
- 실데이터 프롬프트(영문 지시문 + 한국어 사례)는 모델에 돌려 본 적이 없다.

## 7. 첫 결과와 수정 (12/16 저녁, Qwen s777)

### 7.1 합성 f-test (표 2의 첫 숫자)
| 방법 | joint | 누출 효과 |
|---|---|---|
| cad+ | 44.6 | 28.7 |
| cad++ (같은 계산량) | 46.8 | 32.0 |
| tcft-mix | 41.2 | 28.7 |
| grpo | 38.7 | 29.3 |
| grpo-tempo | 36.0 | 25.3 |
| view-cut-bal | 47.3 | 0.7 |

계산량 대조군(cad++)은 joint가 우리와 같지만 누출은 그대로다. TCFT식과 TEMPO식은 누출을 줄이지 못했다. seed 하나다.

### 7.2 실데이터 첫 평가는 쓸 수 없다 (합성으로 학습한 어댑터, 실데이터 시험)
출력 분포를 보니 원인이 세 가지였다.
1. **scope 지시문의 예시 버그 (수정함).** 지시문이 두 종류 모두에 `{"late": ["v2"]}`를 예로 보였다. appeal C11 1,197건 중 1,196건에서 모델이 없는 id `v2`를 그대로 냈고, 그래서 R2가 지워지지 않았다. 예시를 종류별 id로 바꾸고 "적용되는 판본을 적지 말 것"을 명시했다.
2. **scope 단계가 statute에서 답을 적는다.** 늦은 기록이 없는 C10에서 빈 목록을 낸 것은 4건뿐이고, 대부분 정답 판본(`["v1"]` 등)을 늦은 기록으로 냈다. 그 판본이 지워져 답이 틀린다. 합성 id로만 학습한 scope의 전이 실패다. 지시문 수정과 실데이터 학습(표 4) 뒤에 다시 본다.
3. **appeal에서 학습 전 모델은 R2가 보이면 무조건 `set_aside`라 답한다.** 기각 사건 C01 560건 중 532건이 틀렸다. 그래서 전체 split의 E_C11(99.2%)에는 누출이 아닌 오독이 섞여 있다. appeal은 `--group reversed`로만 보고한다 (`scripts/factorial_cells.py --split ra-test --group reversed`).

아직 모르는 것: statute에서 기준일 문장만 붙여도(C10) 학습 전 모델의 오류가 16%에서 36%로 뛴다. 공포일과 시행일을 혼동하는지 확인이 필요하다.
