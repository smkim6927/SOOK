# 53. 12/18 결정, 새 도구, 동결(12/27)까지의 계획

## 1. 12/18 결정
- **논문의 중심:** 한 파일에 답이 여럿이고 그 답들이 기록을 공유하는 과제(ms, rj)와 프로브. multi_statute에서 처음으로 SFT를 이겼다(누출 효과 cad+ 28.8 → 우리 8.3, seed 1개, 50번 문서). 질문이 하나인 과제에서는 범위를 정하는 일과 답하는 일이 같아져 SFT가 따라잡으므로 보조로 둔다.
- **사용자 결정:**
  - family 단위 신뢰구간, Llama 단계, 표 생성 스크립트를 시작한다.
  - 확산 LM은 JustGRPO(Ni et al., ICML 2026) 실험 하나만 추가한다. 본문 표현은 기본으로 하지 않고 결과를 보고 정한다. 문서 51의 나머지(D0–D2, Dream, DiffusionGemma, Mercury)는 이번 제출에서 하지 않는다.
  - seed는 777, 911, 4041.

## 2. 만든 것
| 항목 | 파일 | 확인 |
|---|---|---|
| family 단위 짝지은 신뢰구간 | `scripts/paired_bootstrap.py` | 점추정이 metrics.json과 같음, 누출 차이 검출 (테스트) |
| 논문 표 | `scripts/paper_tables.py` (prompt, main, probes, scope, curve, dllm; markdown과 LaTeX, `--ci`). 값은 predictions에서 다시 채점 | 스크립트 실행 폴더로 표·구간·▲▼ 표시, 프롬프트 표의 family 제한 (테스트) |
| 큐 단계 | `experiments/lm/queue-1218.sh` 7 (Llama), 8·9 (JustGRPO), 10 (경쟁 방법), T (논문 표). 3은 seed 하나가 실패해도 다음 seed로, 5에 oracle 목록 추가 | DRY 실행으로 명령 확인 |
| JustGRPO | `src/sook/lm/dllm.py` (학습 행, 보상, 생성), `scripts/justgrpo_sook.py` (단일 GPU 루프), `sook.lm.evaluate --backend llada` | 작은 CPU 모델로 루프·LoRA 저장·시범·생성 (테스트) |
| 참고문헌 | `docs/sook.bib`에 `ni2026flexibility`, `nie2025llada` | |

전체 테스트: 279개 중 기존 오류 8개(`rank_bm25`, `pyarrow`, `ijson` 없음) 외 통과 (감사 반영 후, 커밋 31165ef).

### 신뢰구간의 정의
- 한 방법의 값은 seed 평균이다. 한 번의 추출은 시험 split의 family를 복원 추출하고, seed도 복원 추출하며(54번 4), 두 방법을 같은 family 위에서 계산한다. 그래서 A − B의 구간은 두 방법 모두에게 어려운 family와 seed 사이의 차이를 함께 반영한다. seed 3개의 복원 추출은 거친 근사다.
- p값은 부트스트랩 표준오차에서 정규 근사로 구한다. 표 하나의 모든 검정(지표 × 시험 split × 방법)에 Holm 보정을 하고, 보정 뒤 0.05 미만이면 SFT(cad+)보다 좋으면 ▲, 나쁘면 ▼로 표시한다. 누출·적용 비용은 낮을수록 좋다.
- seed가 3개보다 적게 끝난 칸에는 `(s=2)`처럼 seed 수를 붙인다.
- 예: `python3 scripts/paired_bootstrap.py --split ms-test --a <runs>/view-cut-bal-s{777,911,4041} --b <runs>/cad+-s{777,911,4041}`

## 3. 실행 순서와 일정 (GPU 시간은 추정)

| 날짜 | HPC (A100 40GB) | 연구실 서버 (API) | 이 작업공간 |
|---|---|---|---|
| 12/18 저녁 | `1 2 t` (진행 중, 약 3.5시간) | API 시범 → 본 실행 | 신뢰구간·표·JustGRPO 코드 (끝) |
| 12/18 밤 – 12/20 | `3` seed (약 8시간) → `10` 경쟁 방법 (약 10시간) → `7` Llama (약 4시간) → `t` → `4` 임베딩 (약 3시간) → `5` (약 1시간) → `6` 학습 곡선 (약 6시간) → `8` JustGRPO 시범 (약 3시간) → `T` | 역할 프로브(rr-test) API 평가 | `t` 판정, 본문 초안 |
| 12/20 – 12/21 | 시범을 본 뒤 `9` JustGRPO (두 조건, 약 10–20시간) → `T` | | 표 확정 준비 |
| 12/22 – 12/26 | 빈칸 재실행 | | 본문, 그림, 부록 |
| 12/27 | 표·그림 동결 | | |

명령 (HPC, `1 2 t`가 끝난 뒤에만 pull):
```sh
cd ~/sumin_data/sook && git pull --ff-only
for s in 3 10 7 t 4 5 6 8 T; do sh experiments/lm/queue-1218.sh $s; done 2>&1 | tee -a experiments/runs/queue-1218.log
cat experiments/runs/dllm-LLaDA-8B-Instruct/pilot-*/pilot.json     # 9로 가기 전에 확인
sh experiments/lm/queue-1218.sh 9 T 2>&1 | tee -a experiments/runs/queue-1218.log
```
- 단계마다 따로 실행하므로 한 단계가 실패해도 다음 단계는 돈다. 실패한 조건은 `step N: … stopped`로 출력된다.
- 큐 스크립트가 돌아가는 동안에는 pull하지 않는다(실행 중인 셸 스크립트가 바뀐다).

## 4. 판정 기준 (결과를 보기 전에 정함)
| 시점 | 볼 것 | 판정 |
|---|---|---|
| `1 2 t` 뒤 | ms의 leaked, all 4, 적용 비용: 규칙 범위(view-rule) 대 목록 범위(view-cut-bal) | 규칙의 leaked가 더 낮고 all 4가 1점 넘게 떨어지지 않고 적용 비용이 2점 넘게 늘지 않으면 주 방법을 규칙으로. 아니면 목록을 주 방법, 규칙을 ablation으로 |
| 〃 | 프로브 R1, R2, H3, H6 | 50번 §9의 기각 조건 |
| `3` 뒤 | ms leaked의 짝지은 차이(우리 − cad+), seed 3개, family·seed 재추출 | Holm 보정 뒤 ▲이면 주 주장으로 쓴다. 아니면 "줄이는 경향"으로 낮춘다. 같은 표에서 적용 비용이 ▼이면 과잉 억제로 함께 보고한다 |
| `10` 뒤 | 경쟁 방법의 ms·rj leaked와 all 4 | 어느 방법이든 우리와 구간이 겹치면 그대로 보고한다. rj에는 누출 효과(C11 − C10)를 쓰지 않는다 (54번 2) |
| `8` 뒤 | `pilot.json`의 `estimate_hours`(조건당)와 `peak_gib` | 두 조건 합 20시간 이하, 최대 메모리 38GiB 미만이면 `9`. 넘으면 `DLLM_STEPS`를 줄인다 |
| `9` 뒤 | LLaDA: JustGRPO 바로 답 대 범위→답, rt·mt의 all 4와 leaked | 본문 기본 제외. 범위→답이 누출을 줄이면 부록 한 단락을 검토한다 |

## 5. JustGRPO 실험 설계
**가져온 것 (공개 코드, MIT, 커밋 `1a2fddb`):** 왼쪽에서 오른쪽 순서의 표본 추출, 그룹 이점, 토큰별 clip 손실(`grpo.py`), LLaDA 샘플러(`utils/generate.py`), LoRA 설정(r 128, α 64, 학습률 5e-5, KL 없음).

**우리가 붙인 것:**
- 데이터: 영어 tenure 두 종류(rt, mt)의 학습 family 1,000개씩(`python -m sook.lm.dllm build`). 한국어 과제는 프롬프트가 길어 위치별 순전파 비용이 커지고, LLaDA의 한국어 능력이 확인되지 않아 뺐다.
- 조건 두 개, 같은 프롬프트 예산(60 step × 4 프롬프트 × 8 생성):
  - `ans`: 사례와 답 지시문. 보상 = 2 × (맞은 출력 비율) − 1, 파싱 실패는 −1.
  - `view`: 컷오프가 있는 사례는 범위 프롬프트(규칙, 맞으면 +1, 틀리면 −1)와 늦은 기록을 뺀 사례의 답 프롬프트. 컷오프가 없는 사례는 답 프롬프트. 추론은 `view-rule`.
- 손실 위치: 각 생성의 첫 끝 토큰까지만 합한다(`--loss-positions until-end`). JustGRPO는 gen_length 전체를 합한다. 토큰당 가중치는 같다. 원래 방식은 `all`.
- 규모: 생성 8개(논문 16), 프롬프트 4개/step(64), 60 step(LoRA 200), gen_length 64(256). A100 한 장의 예산에 맞춘 값이다.
- 평가: 학습 전 LLaDA(답, 목록 범위, 규칙 범위, oracle 범위)와 두 학습 조건. rt-test·mt-test에서 split당 150 family, 블록 32, 한 step에 토큰 하나, greedy.

**쓰는 방식:** 본문 기본 제외. 결과를 본 뒤 정한다. 쓴다면 "JustGRPO 방식(우리 구현, 단일 GPU 축소 설정)"으로 표기한다.

## 6. 확인하지 못한 것
- LLaDA 경로 전체(원격 코드와 transformers 4.51.3, `.venv-dllm`이 HPC conda의 torch 2.3을 쓰는 구성, 메모리, 생성 속도). 8단계의 시범이 첫 확인이다.
- 실데이터에서 경쟁 방법의 GPU 경로: grpo-tempo와 tcft-mix의 실데이터 학습은 처음 돈다.
- Llama의 view-rule 학습.
- API 추론 모델의 출력 길이 512 안에서 답이 잘리는지(연구실 서버 시범).
- 기존 base 결과는 v2 폴더(`lm-Qwen3-8B/eval-real-v2`)의 것을 쓴다. 같은 시험 파일이라고 보지만 해시로 확인하지 않았다.

## 7. 평가 감사(54번) 반영 (12/18, 커밋 31165ef)
모두 기존 predictions에서 다시 채점한다. 다시 학습하거나 생성할 것은 없다.

| 감사 항목 | 반영 |
|---|---|
| 1 주 누출 지표 | `leaked`(누출 가능한 출력 중 늦은 기록의 값을 낸 비율)를 주 지표로. 누출 효과(C11 − C10)는 보조 |
| 2 rj의 누출 효과 | C10과 C11의 정답이 같은 after family에서만 계산(`same_gold`). rj는 그런 family가 없어 "-" |
| 3 주 정확도 | `all 4`(네 칸 모두 맞은 family 비율). joint(네 칸 평균)는 보조 |
| 4 seed 분산 | 부트스트랩이 family와 seed를 함께 재추출. seed별 값도 출력 |
| 5 ms의 법령 편중 | `real.groups`에 `law_<법령>` 그룹, `paired_bootstrap.py --by-law`로 법령별 표. 본문은 "법령 4개"로 쓰고 일반화는 rc·rf(16개 법령)로 뒷받침 |
| 6 † 방향·다중 비교 | 표마다 Holm 보정, ▲(좋음)/▼(나쁨) |
| 7 seed 수 | seed가 3개 미만인 칸에 `(s=n)` |
| 8 과잉 억제 | 모든 주 표에 적용 비용(apply) 열 |
| 9 잘린 생성 | `summary.json`에 `truncated` 기록 |
| 10 역할 쌍 채점 | 필드 단위 비교(정답 필드만, 여분 키 무시): `paper_tables.twins`, `probe_report.twins` |
| 11 잘린 JSON | 닫히지 않은 객체는 파싱 실패로 (`jtd_llm.last_json`) |
| 12 프롬프트 표의 family | 8B 행을 API 실행이 채점한 family로 제한 |

빠른 표(`t`)의 `factorial_cells.py`와 `probe_report.py`도 실 데이터 split이면 predictions에서 all 4, leaked, 새 누출 효과를 다시 계산한다.

## 8. `1 2 t` 판정 (12/19, seed 777, 새 지표로 재채점)
**주 방법은 규칙 범위(view-rule)로 정한다.** §4 기준을 충족했다. ms에서 목록 범위(view-cut-bal)와 비교하면 다음과 같다.
- leaked 0.0 대 11.1 (차이 −11.1 [−14.1, −8.4])
- all 4 89.3 대 83.3 (+6.1 [4.2, 8.0])
- 적용 비용 +0.0 대 +0.6 (차이 −0.6 [−2.3, 1.2])

SFT(cad+)와 비교하면 all 4는 +13.1 [10.9, 15.5], leaked는 −29.2다. seed 911·4041이 끝나면 다시 판정한다.

읽을 때 주의할 점:
- **규칙 방법의 leaked 0은 구조에서 나온다.** 모델이 기준일을 말하면 프로그램이 늦은 기록을 지운다. 그래서 학습한 것은 규칙을 말하는 단계(날짜가 있는 과제에서 범위 정확도 99–100%)와 걸러진 기록 위의 답이다. 본문에서 "생성 중 억제를 학습했다"고 쓰지 않는다. 기여를 나누려면 기본 모델 + 규칙 프롬프트, 기본 모델 + oracle 범위(프로그램만) 행이 필요하다. 주 표에 행을 추가했고, 평가는 아직 하지 않았다.
- **ms의 이득은 법령 2개에서 나온다.** 지방자치법(+16.4)과 지방계약법(+10.2)이다. 보조금법(41)과 행정기본법(9)은 천장에 닿았거나 표본이 작다.
- **rf(사실)에서는 이득이 없다.** facts는 `real.BY`에 없어 규칙 방법도 목록 범위를 쓴다. 기준일이 날짜로 주어지지 않는 경우라서 RQ2의 경계 사례로 쓴다.
- **역할 프로브는 쌍 54.6%, 시행일 기준 leaked 44.7%다.** 학습 데이터의 법령 계열 정답 규칙은 모두 `"by": "promulgated"`이다(`real.scope_rule`의 기본값). 그래서 시행일을 말하는 기준일에서 모델이 공포일을 고르는 것으로 보인다. 학습하지 않은 비교 날짜 종류로는 일반화하지 못한다는 한계로 보고한다.
- **긴 파일 프로브는 채점 오류였다(확인, 고침).** 세 실행 모두 3,836개 출력 전부를 물은 기사의 표지(`[B]` → 키 `B`)로 답했다. 그런데 정답 키는 `A`라서 물은 기사가 [A]일 때만 맞게 채점됐다. 키와 상관없이 정답 값을 낸 비율은 cad+ 3,250, 목록 3,261, 규칙 3,640이다. 고침: `real.field`로 긴 파일 과제의 출력 키를 물은 기사의 표지로 바꿨다. 프롬프트는 그대로라 기존 predictions를 다시 채점하면 되고, 다시 생성할 것은 없다. lm-real-probes에서 바뀌는 것은 `rl-test.jsonl`(`591c3977bf8d`), `pairs-rl-test.jsonl`(`088d8e0f691c`), `manifest.json`(`099b61e5e67b` → `c891e8db2c12`)뿐이다. 본문이나 부록에서는 "답 예시의 키가 기사 표지와 겹쳐, 물은 기사의 표지로 준 답을 채점했다"고 밝힌다.
- 규칙 방법은 C01(제약 없이 새 기록을 반영)에서 오류가 1–2점 높다(ms E_C01 7.1 대 5.9, p 0.027).
