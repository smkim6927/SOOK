# 40. 실험 계획: 주 실험, 방법 개선 트랙, ablation (2026-12-14)

> 39번(투고 전 점검)의 필수 수정을 12/14 사용자 결정에 맞춰 실험 계획으로 옮겼다. 마감은 ARR 2027-01-04 AoE, 그림·표 동결은 12/27이다.
> GPU 시간은 37·38번의 실측 단계 시간(2단계 조건 약 1–1.5시간, 평가 약 20–40분)으로 추정했다.

## 0. 결정 (12/14)

| 항목 | 결정 |
|---|---|
| 논문 형태 | **방법 논문.** 분석 논문은 내지 않는다(특별 테마가 맞지 않음). CFR 결과와 상관없이 더 적절한 방법을 제시한다(3절) |
| 학습하지 않은 모델 | OpenRouter API 모델을 같은 프롬프트로 평가한다(1.1절) |
| 두 번째 학습 모델 | Llama-3.1-8B-Instruct (1.2절) |
| guided 방식(용어집·예시, 추출 → 실행기) | 부록 또는 Discussion에만 넣는다. 본문 비교군이 아니다 |
| ablation | 주 실험과 따로 계획한다(4절) |

## 1. 주 실험

### 1.1 학습하지 않은 모델 (API, OpenRouter)
- **목적:** 누출 효과가 우리 데이터로 학습한 모델에만 있는 현상인지 확인한다(39번 P1). 비교 표의 "학습 없음" 행이기도 하다.
- **평가 범위:** Qwen3-8B 조건들과 같은 12개 lm split, 같은 프롬프트, greedy(temperature 0). f-test의 2×2 분해(누출 효과 등)가 함께 나온다. 외부 진단은 ExAnte, Belief-R direct, ALTER 3조건이다.
- **모델 후보 (계열 기준, 정확한 id는 `scripts/api_cost.py --find`로 확인):**

  | 역할 | 후보 | 이유 |
  |---|---|---|
  | 최상위 closed 1개 | OpenAI 또는 Anthropic 최신 범용 모델 | 상한 |
  | 대형 open 1개 | DeepSeek 또는 Qwen3 대형 MoE | open 모델 상한 |
  | 같은 계열 대형 | Llama-3.1-70B-Instruct (또는 405B) | 1.2절 Llama-8B와 규모만 다름 |
  | 같은 계열 대형 | Qwen3-32B 또는 Qwen3-235B | Qwen3-8B와 규모만 다름 |
  | (참고) 추론 모드 1개 | 위 중 하나의 reasoning-on | 추론 예산 효과. 부록 |

- **설정:** 기본은 reasoning을 끈다(`API_EXTRA='{"reasoning": {"enabled": false}}'`). 우리 모델의 non-thinking 설정과 맞추기 위해서다.
- **비용:** 12 split은 입력 약 7.2M, 출력 약 0.8–1M 토큰이다. 모델 가격에 따라 수 달러에서 수십 달러가 든다. 실행 전에 `python scripts/api_cost.py --model <id> ...`로 확인한다.
- **판정 기준:** 학습하지 않은 모델 중 f-test 정확도가 바닥(E00 < 90%)을 벗어나는 모델에서 누출 효과의 95% 구간이 0을 넘으면, "학습이 만든 현상"이라는 반론이 해소된다. 넘지 않으면 주장을 "미세조정한 모델"로 좁힌다.

### 1.2 학습 모델 2종

| 모델 | 조건 | seed |
|---|---|---|
| Qwen3-8B | base, cad, cad+, dpo, 최종 방법 (+ 기존 SIR, twinpo 등은 표 하단) | cad+·최종 방법 3 seed(777, 911, 3번째), 나머지 2 |
| Llama-3.1-8B-Instruct | base 진단, cad, cad+, dpo, 최종 방법 | cad+·최종 방법 2 seed, 나머지 1 |

- **Llama 준비 상태(코드 점검 12/14):**
  - LoRA 대상 모듈 이름이 같다. rank 맞춤(`--match-rank`)은 config에서 계산한다(Llama 8B는 rank당 2,621,440).
  - pad 토큰이 없으면 eos(<|eot_id|>)로 둔다. 채팅 템플릿의 `enable_thinking` 인자는 Llama 템플릿이 무시한다. 코드 수정은 필요 없다.
  - 서버에 Hugging Face 접근 승인과 토큰이 있어야 한다(gated 모델).
  - Llama 3.1 채팅 템플릿은 system 머리말에 "Cutting Knowledge Date: December 2023, Today Date: 26 Jul 2024"를 넣는다. 날짜를 다루는 과제라 영향이 있을 수 있다. 모든 Llama 조건에 똑같이 들어가므로 조건 간 비교에는 영향이 없다. 논문에 적는다.
  - 실행: `MODEL=meta-llama/Llama-3.1-8B-Instruct STAGES="diag factorial train eval report" CONDS="cad+ dpo <최종>" SFT0=no SEEDS="777 911" sh experiments/lm/run.sh`

### 1.3 최종 평가의 공정성
- **새 f-test:** 생성기 seed만 바꾼 새 f-test(와 OOD)를 만들고, 최종 조건들을 이 split에서 **한 번만** 평가한다. SIR 결과를 보고 CFR을 설계했으므로 기존 f-test는 개발용으로 돌린다.
- **τ와 하이퍼파라미터:** dev에서만 고른다.
- **계산량 대조군 (39번 P4):**
  - cad++: cad+에 학습 토큰을 CFR과 같게 준다.
  - 같은 생성 예산의 다수결: cad+ 초안 여러 개로 다수결한다.
  - 수리 전 초안 정확도: 최종 방법의 초안만으로 낸 정확도를 함께 보고한다.
- **외부 진단:** 학습한 모델(cad+, dpo, 최종 방법)로 ExAnte, Belief-R, ALTER를 돌린다(39번 P7).

## 2. 비교군
- **본문:**
  - 학습 없음: base, API 모델
  - SFT 계열: cad, cad+, cad++
  - 선호 학습: dpo
  - TCFT식 비평 SFT: 1 seed
  - RL: grpo
  - 최종 방법
- **부록:** SIR과 ablation, twinpo/twinipo, guided 방식(용어집·예시, 추출 → 실행기)
- guided를 부록으로 내리는 이유: 지시를 매번 주는 설정은 실제 사용에서 현실적이지 않다(사용자 판단). 단, 상한 참고치로는 의미가 있다.

## 3. 방법 개선 트랙: 결과와 상관없이 더 적절한 방법

CFR seed 777 결과(12/14 오전 예정)가 나오면 아래 진단 값으로 원인을 가르고, 해당하는 개선을 하나만 고른다. 개선안은 모두 지금 구조(초안 + 확신도 + 수리 + RLCR) 안에서 바뀌는 것이다.

| 진단 (38번 3.1의 r, b, s와 표시 재현율) | 뜻 | 개선 (CFR v2) |
|---|---|---|
| 누출된 출력에 재검토 표시가 붙지 않음 (누출 출력의 표시 재현율이 낮음) | 확신도가 누출을 알아보지 못한다 | **누출 실패를 실패 라이브러리에 명시적으로 넣는다:** 컷오프 이후 정정을 적용한 답(`evaluation.factorial.leaked_outputs`)을 별도 출처로 두고, 그 출력을 비표시 손상(확신 오류)으로 더 자주 만든다. RLCR에서는 누출 출력의 Brier에 가중치를 준다 |
| 표시는 붙지만 고치지 못함 (r ≤ p) | 수리 단계가 정정의 기록 시점을 판정하지 못한다 | **수리 입력에 판정 단서를 준다:** 재검토 대상마다 어떤 기록(사건·정정)에 의존하는지 출력 이름만 표시한다. 정답 값은 주지 않는다 |
| 표시와 수리는 되지만 초안이 나빠짐 | 2단계 학습이 초안 정확도를 깎는다 | 초안 NLL 가중치를 높이거나, 수리 예시 비율을 낮춘다 |
| RLCR 뒤 정확도 하락 | RL이 정답보다 확신도에 맞춘다 | **전체 rollout 보상 (38번 2.5 확장안):** 정확도는 수리 후 답으로, Brier는 초안 확신도로 잰다 |
| 전부 cad+와 같음 | 수리·확신도가 정보를 더하지 못한다 | 위 첫 줄(누출 명시 손상)과 전체 rollout 보상을 함께 쓴다 |

- **12/14 결정: scope-then-answer (44번).** 재채점 결과, 누출된 초안 출력은 거의 표시되지 않았다(2–7%, 전체 표시 20–27%). 확신도도 맞은 출력과 같았다(0.80 대 0.82). 전부 수리하게 해도 7.8%만 고쳐졌다. 즉 표 첫째·둘째 줄이 함께 해당한다. 그래서 확신도에 기대지 않고, 두 번째 답이 다른 입력(그 시점에 알려진 사례)을 보게 하는 안을 고른다. 학습 전에 기존 cad+로 상한(view-oracle)을 먼저 잰다(H14).
- 개선안은 dev와 기존 f-test에서만 고른다. 새 f-test에는 최종 하나만 돌린다.
- 일정 여유는 개선 1회(12/15–12/18)다.

## 4. Ablation 계획 (주 실험과 별도)

우선순위: **A** 본문 필수, **B** 본문 또는 부록, **C** 여유 있을 때. 모두 Qwen3-8B, cad r17에서 시작한다.

### 4.1 방법 구성 요소 (최종 방법 기준)

| # | ablation | 가르는 것 | 가설 | seed | 우선 | GPU (추정) |
|---|---|---|---|---|---|---|
| A1 | − RLCR (지도 확신도만, cfr-sup) | RLCR의 기여 | H13 | 2 | A | 진행 중(777) + 1.5h |
| A2 | − 수리 (확신도만 + RLCR, rlcr-only) | 수리의 기여 | — | 2 | A | 진행 중 + 2h |
| A3 | − 확신도 (전체 수리, repair) | 선택적 수리의 기여 | H9 | 2 | A | 진행 중 + 1.5h |
| A4 | − 확신 오류 벌점 (γ=0, cfr-nopen) | 벌점 | H10 | 2 | A | 진행 중 + 1.5h |
| A5 | − 자기 초안 (지름길·상대 세계·마스크만, cfr-noown) | 실제 실패 분포 | H11 | 2 | A | 진행 중 + 1.5h |
| B1 | 손상 출처를 하나씩만 (지름길만 / 상대 세계만 / 마스크만) | 어떤 실패가 힌트로 쓰이나 | — | 1 | B | 4.5h |
| B2 | 비표시 손상 비율 ρ = 0 / 0.2 / 0.4 | 확신 오류 흉내의 효과 | H10 | 1 | B | 3h |
| B3 | τ = 0.3 / 0.5 / 0.7 / 0.9 | 표시 기준 | H9 | 평가만 | B | 0.5h |
| B4 | RLCR step 50 / 100 / 200 | RL 예산 | H13 | 1 | C | 3h |
| B5 | 2단계 학습량 (쌍 800 / 1600 / 3200) | 데이터 규모 | — | 1 | C | 4h |

- 12/13 리뷰를 반영해, seed 911부터 2단계 CFR 조건은 같은 난수 흐름을 쓴다(짝지은 ablation). seed 777 결과는 짝지어지지 않았음을 표에 적는다.

### 4.2 계산량 대조 (1.3절과 같음)

| # | 대조군 | 우선 | GPU (추정) |
|---|---|---|---|
| C1 | cad++ (학습 토큰을 최종 방법과 같게) | A | 2×1.5h |
| C2 | cad+ 다수결 (생성 예산을 최종 방법과 같게) | A | 1h |
| C3 | 최종 방법의 수리 전 초안 | A | 0 (이미 기록) |

### 4.3 학습 없는 진단 ablation (누출의 원인)

| # | ablation | 가르는 것 | 대상 | 우선 |
|---|---|---|---|---|
| D1 | 정정 기록일의 위치·표기 바꾸기 (문장 앞/뒤, 날짜 형식) | 누출이 표면 형식 때문인가 | cad+, API 모델 1개 | A |
| D2 | 컷오프 문구 바꾸기 ("as of" ↔ "recorded by") | 질의 표현의 영향 | cad+ | B |
| D3 | 정정과 사건의 기록 순서 바꾸기 | 순서 단서 | cad+ | C |

D1–D3은 프롬프트만 바꾸는 평가라 GPU가 적게 든다(각 30–60분). 생성기에 표기 선택 옵션을 추가해야 한다(구현 0.5일).

### 4.4 부록용
- guided 방식(용어집·예시, 추출 → 실행기)의 상한 참고치
- SIR과 그 ablation(37번 8절), twinpo/twinipo

## 5. 일정 (12/14–1/4)

두 곳에서 병렬로 돌린다(7절). HPC는 학습과 로컬 추론, 연구실 서버는 API 평가만 맡는다.

| 날짜 | HPC (GPU: 학습·로컬 추론) | 연구실 서버 (OpenRouter API) | 집필 |
|---|---|---|---|
| 12/14 | CFR seed 777 마무리 → 재채점, goldnll | clone, `data` 단계와 해시 대조, 모델 선정·가격 확인, 5 family 시험 실행 | CFR 판정, 3절 개선안 선택 |
| 12/15–16 | CFR v2 구현·dev 확인, Llama 진단(base) | 1.1 본 실행(모델 4개, 12 split + 외부 진단) | 서론·문제 정의 |
| 12/16–18 | 새 f-test 생성, 최종 방법·cad+ seed 911 | 새 f-test를 같은 코드로 만들어 해시 대조 → API 모델로 평가 | 진단 절 |
| 12/18–20 | Llama cad·cad+·최종 방법 | D1 생성기 옵션이 준비되면 API 모델 1개로 D1 | 방법 절 |
| 12/20–22 | 세 번째 seed, C1·C2, 외부 진단(P7), TCFT | (부록) reasoning-on 1개 | 실험 절 |
| 12/22–26 | B1·B2, D1·D2(cad+), 남은 것 | 남은 API 재시도 | 분석 절 |
| 12/26 | API 집계 파일을 HPC로 옮겨 `report` | 집계 파일 넘김 | |
| 12/27 | 그림·표 동결 | | |
| 12/28–1/4 | — | | 집필 완성, Limitations, 체크리스트, 부록 |

## 6. 실행 메모
- **API 키:** 서버 셸에서만 `export OPENROUTER_API_KEY=...`로 넣는다. 파일·채팅·저장소에 쓰지 않는다. 사용량과 비용은 평가 결과의 `summary.json`(`api_usage`)에 남는다.
- **API 실행:** 연구실 서버에서만 한다(7.2절).
- **가격 확인:** `python scripts/api_cost.py --find <문자열>` → `python scripts/api_cost.py --model <id> ...`
- **HPC의 `git pull`은 현재 CFR 작업이 끝난 뒤에 한다.** 실행 중인 `run.sh`가 바뀌면 sh가 스크립트를 잘못 읽을 수 있다.

## 7. 실행 환경 분리: HPC와 연구실 서버 (12/14)

HPC에서는 OpenRouter에 접속할 수 없다. 그래서 GPU가 필요한 일은 모두 HPC에서, API 호출은 모두 연구실 서버에서 한다. 두 곳은 같은 커밋의 코드로 같은 데이터를 만들고, 연구실 서버는 집계 파일만 HPC로 넘긴다.

### 7.1 역할

| | HPC | 연구실 서버 |
|---|---|---|
| 하는 일 | 학습 전부(CFR, Llama, seed, ablation A·B·C), 학습 모델과 base 모델 평가(vLLM), 외부 진단(base·학습 모델), goldnll, D1–D3(cad+), 최종 `report` | API 모델의 12 split 평가와 외부 진단, 새 f-test의 API 평가, D1(API 모델 1개), API 결과 재채점 |
| run.sh 단계 | `data diag factorial atoke train eval goldnll report` | `data api` |
| Python | `.venv-bench`(vLLM), `.venv-lm`(학습) | Python 3.11 이상이면 된다. 패키지가 없어도 된다(표준 라이브러리만 씀). `tqdm`은 진행 막대용으로 선택 |
| GPU | 필요 | 필요 없음 |
| 네트워크 | Hugging Face(모델 내려받기), W&B | OpenRouter, GitHub(공개 데이터 내려받기) |
| 비밀값 | `HF_TOKEN`(Llama gated), W&B 키 | `OPENROUTER_API_KEY`(셸에서만 export) |

- 12/14 확인: 패키지를 하나도 깔지 않은 Python 3.13 venv에서 `data` 단계와 `api` 단계 전체(12 split, ExAnte, Belief-R, ALTER 3조건, 약 16.5k 요청)가 로컬 가짜 서버를 상대로 끝까지 돈다(2분 37초). 이때 `WANDB_MODE=disabled`가 필요하다. run.sh가 `WANDB_PROJECT`를 기본으로 켜서, wandb가 없으면 외부 진단이 멈춘다.
- HPC가 Hugging Face에 직접 닿지 않으면, Llama 가중치를 연구실 서버에서 내려받아 HPC로 옮기고 `HF_HUB_OFFLINE=1`로 돌린다.

### 7.2 연구실 서버 절차

```sh
git clone -b feature/diagnose-and-train https://github.com/smkim6927/SOOK.git sook && cd sook
python3 --version                          # 3.11 이상
export PY_EVAL=$(command -v python3) WANDB_MODE=disabled
STAGES=data sh experiments/lm/run.sh       # 약 2분. 마지막 세 줄의 해시를 HPC와 대조
export OPENROUTER_API_KEY=...              # 셸에서만
$PY_EVAL scripts/api_cost.py --find llama-3.1-70b
# 시험 실행(모델마다 5 family): 출력 형식과 reasoning 끄기가 먹는지 본다
PYTHONPATH=src:. $PY_EVAL -m sook.lm.evaluate --backend openrouter --model <id> \
    --api-extra '{"reasoning": {"enabled": false}}' --limit 5 --output experiments/runs/api-pilot/<name>
# 본 실행: tmux 안에서. 256 요청마다 저장하므로 끊겨도 다시 실행하면 이어서 한다
API_MODELS="<id> <id> <id> <id>" API_EXTRA='{"reasoning": {"enabled": false}}' STAGES=api sh experiments/lm/run.sh
```

- 해시 기준값(커밋 1494646, 생성기 코드는 c656187과 같음): `jtd-v2 2d156430e6c4`, `jtd-factorial 9943f3fdfec9`, `lm 6ee00b5e5a4d`. HPC의 `data/processed/*/manifest.json`과 다르면 API 결과를 학습 모델과 한 표에 넣지 않는다.
- 연구실 서버는 지금 바로 최신 커밋을 받아도 된다. HPC의 CFR 작업과 무관하다. 평가 프롬프트를 만드는 코드도 c656187 이후 바뀌지 않았다.

### 7.3 결과 넘기기 (연구실 서버 → HPC)

- **넘기는 것:** `report`가 읽는 집계 파일만 넘긴다. `api-lm/*/summary.json`, `api-diag/*/config.json`, `api-diag/*/*/*/metrics.json`이고, 모델당 약 20개 파일, 200KB 정도다.
- **남기는 것:** 모델 응답(`replies.jsonl`, `predictions.jsonl`)은 연구실 서버에 둔다. 채점 기준이 바뀌면 거기서 `--rescore`로 다시 채점하고 집계 파일만 다시 넘긴다.
- **명령:** HPC에서 연구실 서버로 ssh가 되면 HPC에서 당겨 온다. 안 되면 노트북을 거쳐 같은 명령을 두 번 쓴다.

```sh
rsync -a --prune-empty-dirs --include='*/' --include='summary.json' --include='config.json' \
    --include='metrics.json' --exclude='*' lab:sook/experiments/runs/api-lm lab:sook/experiments/runs/api-diag \
    experiments/runs/
STAGES=report sh experiments/lm/run.sh     # HPC: 학습 모델 표 + API 표 + 진단
```

- 이 파일들은 `experiments/runs/`(git 제외 경로)에 들어간다. 실행 중인 run.sh에는 영향이 없다.
- 연구실 서버에서 결과만 먼저 보려면 `PYTHONPATH=src:. $PY_EVAL -m sook.lm.evaluate --report experiments/runs/api-lm/*`를 쓴다. 연구실 서버에서 `report` 단계는 돌리지 않는다. `results-<model>.md` 이름이 HPC와 겹친다.

### 7.4 두 곳을 맞추는 규칙
1. **같은 데이터:** 두 곳 모두 `data` 단계의 해시 세 줄이 같아야 한다. 새 f-test, D1 변형처럼 데이터가 늘 때마다 다시 대조한다.
2. **같은 프롬프트:** API 평가는 HPC 평가와 같은 `sook.lm.evaluate`를 쓴다. 다른 점은 백엔드뿐이다. 프롬프트 코드를 바꾸는 커밋이 생기면 두 곳의 평가를 모두 다시 돌린다.
3. **커밋 기록:** 각 결과의 커밋을 실험 일지에 적는다. HPC는 CFR이 끝날 때까지 c656187이고, 연구실 서버는 최신이다.
4. **API 실패:**
   - 재시도 뒤에도 실패한 요청이 있으면 실행이 멈춘다. 같은 명령을 다시 돌리면 저장된 응답은 건너뛰고 이어서 한다(최대 255개만 다시 요청).
   - 인증·잔액·모델 id 오류(401, 402, 403, 404)는 재시도 없이 바로 멈춘다.
   - `unparsed`는 모델이 답 형식을 어긴 비율이다. API 오류가 아니고 오답으로 센다. 시험 실행에서 높으면 그 모델의 reasoning 설정과 출력 길이를 먼저 본다.

## 8. 12/16 재편: scope-then-answer 채택 이후 (자세한 명령은 44번 4.6·4.7)

원칙: GPU 학습을 먼저 한다. 이미 발표된 방법(RLCR, TCFT, Asai식 프롬프트)과 공개 진단(ExAnte, Belief-R, ALTER)을 같은 표에 놓을 수 있게 한다.

| 곳 | 순서 | 실험 | 논문 위치 |
|---|---|---|---|
| HPC | H1 | cad++ 3 seed (계산량 대조군) | 본문 표 |
| HPC | H2 | TCFT식 비평 학습 tcft, tcft-mix (44번 3.8) | 본문 표 |
| HPC | H3 | Llama cad++, tcft-mix | 본문 표 (두 번째 모델) |
| HPC | H4 | 학습 모델 ablation: answer, recall, view-list, view-list-oracle, view-oracle | 본문 ablation |
| HPC | H5 | 학습 모델의 외부 진단 (39번 P7) | 본문 또는 부록 |
| HPC | H6 | 새 f-test 최종 평가 (방법 고정 뒤 한 번) | 본문 주 표 |
| HPC | 여유 | pass@k(누출 칸에서 k번 샘플), 범위→다시 쓰기→답 rollout에 GRPO, Llama 세 번째 seed | 부록 |
| 연구실 | L1 | 학습 안 한 API 모델 12 split + 외부 진단 | 본문: 누출의 일반성 |
| 연구실 | L2 | 프롬프트 비교 5종 (API 모델 2개) | 본문 ablation |
| 연구실 | L3 | reasoning 켬 대 끔 | 부록 |
| 연구실 | L4 | SOOK-Case v2 재추출 140행 | 부록 파일럿 |
| 연구실 | L5 | 새 f-test를 API 모델로 (HPC와 해시 대조 뒤) | 본문 주 표 |

- 이미 있는 발표 방법 대응 행: RLCR(rlcr-only, cfr), RLVR(grpo), DPO(dpo). 이번에 더하는 것은 TCFT식과 Asai식(recall)이다.
- 4장의 ablation 표(A1–B5)는 CFR 기준이라 부록으로 내린다. 본문 ablation은 44번 3.7의 mode 비교와 view-cut 대 view-cut-bal, 컷오프 줄 유무다.
