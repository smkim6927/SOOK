# 공개 벤치마크 QA 실험

**목적.** 합성 TimelineGen 결과는 통제 점검일 뿐이다. 생성기가 정답과 문장을 함께 만들기 때문이다. 방법의 효과는 공개 벤치마크 결과로 판단한다. 이 실험은 같은 LLM으로 여섯 가지 방법을 돌려, 기억을 어떻게 저장하느냐가 결과를 바꾸는지 공개 데이터에서 잰다.

## 데이터 (고정 revision, `configs/sources.lock.json`)

| 데이터 | 사례(군집 단위) | 문맥 항목 | 질문 | 우리 주장과의 관계 | 기본 표본 |
|---|---|---|---|---|---|
| MemConflict | persona | 날짜 붙은 대화 세션(persona당 약 53개, 약 25만 토큰) | 그 세션까지만 보이는 질문. 유형은 dynamic(상태 변화) / static(나중의 거짓 정보) / conditional(조건부 값) | 갱신, 권위, 조건. 질문마다 볼 수 있는 범위가 정해진 as-known 구조 | 30 persona × 유형 층화 15문항 |
| LongMemEval-S | 질문 1개의 haystack | 날짜 붙은 세션 약 50개 | knowledge-update, temporal-reasoning, multi-session, single-session-*, abstention | 갱신, 시간 추론 | 유형 층화 120문항 |
| MemoryAgentBench Conflict Resolution | 문맥 1개 | 번호 붙은 사실(번호가 클수록 최신) | sh / mh 100문항씩 | 최신 우선 해소 | 6k·32k 문맥 4개(400문항) |
| MINTEval | 사례 | 시각 또는 순서가 있는 사건 | simple, counting, history(n번 전 값), ordering, multi-hop | 과거 값 회상(E2 성격) | 60 사례 × 층화 10문항, 항목 4,000자 제한 |
| AToKe (재구성) | 편집 체인 | 기간이 적힌 진술(옛 값 → 새 값) | 새 기간 / 옛 기간 값 | 여러 번 갱신된 뒤의 과거 기간 질문 | SE+ME 300 체인 |

- **AToKe 재구성.** AToKe는 원래 지식 편집 벤치마크이다. 여기서는 편집 체인을 문맥 진술로 바꿔 넣는다. 그래서 가중치 편집이 아니라 "기간이 적힌 갱신을 읽고 과거를 회상하는가"를 잰다. 다중 편집 체인에서는 행 단위 별칭이 체인 전체 이름을 섞고 있어서 쓰지 않는다.
- **제외한 것.** TimeConflict는 구조화 필드 연결 점검이라 여기서 뺐다(`scripts/evaluate_external.sh`).
- **라이선스.** 일부 데이터는 비상업·평가 전용이다. 학습에는 쓰지 않는다. 예측 파일에는 원문 질문과 정답이 들어 있으므로 공개 저장소에 올리지 않는다.

## 방법 (모두 같은 LLM, 같은 답변 지시문)

| 방법 | LLM이 받는 기억 |
|---|---|
| `full` | 보이는 문맥 중 최신 항목부터 28k 토큰까지 |
| `rag` | 보이는 문맥을 약 400토큰 조각으로 나눈 뒤 BM25 상위 조각을 6k 토큰까지 |
| `rag_dense` | 같은 조각을 BGE-M3 dense 임베딩(코사인) 상위부터 6k 토큰까지. 기억 없이 검색만 하는 일반적인 RAG 기준선 |
| `mem_latest` | 추출한 사실 중 (주체, 속성)마다 최신 하나. 파괴적 갱신(Mem0식) |
| `mem_append` | 추출한 사실 전부. 날짜나 대체 표시는 없음 |
| `mem_bitemporal` (우리) | 추출한 사실 전부 + 도착일, 세계에서 성립하는 기간, 조건, "어느 사실이 대체했는가" |

- 기억 3종은 같은 추출 결과를 쓰고 저장 방식만 다르다. 각 문맥 항목을 도착일과 함께 한 번 읽어 JSON 사실 목록을 만든다.
  - `mem_latest`와 `mem_bitemporal`을 비교하면 대체된 사실을 보존하는 효과를 본다.
  - `mem_append`와 `mem_bitemporal`을 비교하면 시간 필드의 효과를 본다.
- `rag`와 `rag_dense`는 조각, 예산, 나열 순서가 같고 점수만 다르다. dense 점수는 `retrieve` 단계에서 미리 계산한다. 임베딩 모델과 답변 모델이 GPU를 함께 쓰지 않게 하려는 것이다. 결과는 `<run>/<dataset>/dense_retrieval.json`에 남는다. BGE-M3는 2,048토큰을 넘는 조각의 뒷부분을 자른다. 줄바꿈 없는 긴 항목만 해당한다.
- 사실이 12k 토큰을 넘으면, (주체, 속성) 묶음 단위로 BM25 관련도 순으로 고른다. 그래서 한 사실의 이력은 함께 남는다.

## 채점과 통계

- **채점 (2026-12-08 개정, scorer `qa-v3`).** `score`는 예측 폴더를 고치지 않는다. 결과는 별도 폴더 `<run>-scored/`에 쓴다(`scores.jsonl`, `metrics.json`, `scorer_config.json`). `scorer_config.json`에는 scorer 버전, 저장소 commit, 원본 파일 hash가 남는다.
  - **주 지표 `answer`:** 데이터셋별 규칙(`evaluation/overnight/scoring.py`)으로 정한다. 규칙은 다음을 다룬다.
    - 답변 거부(refusal) 처리
    - LongMemEval abstention 문항
    - AToKe 별칭 완전 일치
    - MemConflict 지정 값과 yes/no
    - MINTEval 정수
    - 완전 일치
  - 규칙으로 정할 수 없는 답은 고정 revision의 BEM 답 동치 분류기(BERT, LLM 아님)로 판정한다. `--equivalence none`이면 판정하지 않고 남겨 두고, 판정 비율을 coverage로 보고한다.
  - **abstention:** 정답이 있는 문항의 거부(false abstention)와, 답이 없는 문항의 올바른 거부를 따로 보고한다.
  - **AToKe:** historical, updated, paired(둘 다 정답) 정확도를 보고한다.
  - **보조 지표:** `match`(기준 답 토큰이 부정·"or" 없이 연속으로 포함), `exact`, `f1`. 예: "100"은 "10"과, "Not Paris"는 "Paris"와 일치로 치지 않는다.
  - **근거 정확도:** gold 근거 ID가 없어서 N/A로 둔다. 답 정확도를 복사하지 않는다.
- **통계.**
  - 정확도는 질문 단위 평균(micro)이고, 구간은 사례 bootstrap이다.
  - 방법 비교는 사례 단위 평균 차이(macro, sign-flip 검정)와 질문 단위 차이(micro)를 함께 보고한다.
  - 보고서의 모든 비교에는 Holm 보정을 함께 적용한다. H2는 mem_latest 대비 비열등성으로 판정한다(macro 하한 > −0.05).
  - 두 방법의 (사례, 문항) ID 집합과 기준 답 hash가 다르면 비교를 멈춘다.
- **이전 결과(12/7 Qwen3-8B, judge 기반)는 보존한다.** 그 judge는 정답이 있는 문항의 "You do not know"를 정답으로 처리한 경우가 많았다. 그래서 이 결과는 재채점 전에는 결론에 쓰지 않는다. 재채점 경로는 둘이다.
  - 결정론 부분: `bench_qa score --equivalence none`
  - 전체: `experiments/benchmarks/overnight.sh` (P0, BEM 포함)
- **다시 돌릴 때.** 예측은 문항 ID 집합과 `settings.json`(모델, 예산, 프롬프트 hash, 추출 방식, dense 임베더)이 모두 같을 때만 재사용한다. 설정 기록이 없는 예전 예측은 문항 ID가 같으면 재사용하고, 그 사실을 출력한다.
- **사실 추출은 인과적이다.** 추출 단위가 질문의 관측 경계를 넘지 않는다. 그래서 어떤 답도 그 질문이 볼 수 없는 항목과 함께 읽힌 사실을 쓰지 않는다. 이전 버전은 경계를 넘는 단위가 있을 수 있었다.
- **동일 예산.** 방법별 기본 예산이 다르다(전체 문맥 28k, RAG 6k, 기억 12k). `BUDGET=6000 sh experiments/benchmarks/run.sh`로 모든 방법을 같은 예산에서 따로 돌려 별도 폴더(`<model>-budget6000`)에 남긴다.
- **구간과 비교:** 사례(persona, haystack, 문맥, 체인) 단위로 본다.
  - 95% 구간은 사례를 다시 뽑는 bootstrap이다.
  - 방법 간 비교는 사례별 정확도 차이에 sign-flip 검정을 한다(`evaluation/compare.py`와 같은 형식).

## 미리 정한 가설 (결과를 보기 전에 기록, 2026-12-07)

| | 가설 | 볼 곳 | 기각 조건 |
|---|---|---|---|
| H1 | 과거를 묻는 질문에서 `mem_bitemporal` > `mem_latest` | AToKe historical, MINTEval history, MemConflict dynamic("어떻게 바뀌었나"), LongMemEval temporal-reasoning | 사례 단위 차이 ≤ 0 이거나 p ≥ 0.05 |
| H2 | 현재 상태를 묻는 질문에서 `mem_bitemporal` ≈ `mem_latest` | AToKe updated, MemoryAgentBench CR, LongMemEval knowledge-update | `mem_bitemporal`이 5%p 넘게 낮음 |
| H3 | 시간 필드가 도움이 된다: `mem_bitemporal` > `mem_append` | 시간 추론, history, AToKe historical | 차이 ≤ 0 |
| H4 | 문맥이 창보다 긴 데이터(MemConflict, LongMemEval)에서 기억 방법 > `full` | 두 데이터 전체 | `full`이 같거나 높음 |
| H5 | static 충돌은 저장 방식만으로는 풀리지 않는다(권위 필드가 필요). 기억 3종 사이 차이가 작다 | MemConflict static | `mem_bitemporal`이 static에서 크게 앞섬(H5 기각이 곧 좋은 소식) |

## 실행 (A100 40GB 환경)

```sh
sh experiments/benchmarks/setup_env.sh                 # .venv-bench: 정식 CPython 3.11 + 드라이버에 맞는 CUDA의 vLLM
SERVE=1 PYTHON=.venv-bench/bin/python sh experiments/benchmarks/check_env.sh
.venv-bench/bin/wandb login                            # 처음 한 번. 키는 ~/.netrc에 저장된다
tmux new -s bench                                      # 이미 있으면 tmux attach -t bench
sh experiments/benchmarks/run.sh 2>&1 | tee experiments/benchmarks/run-Qwen3-8B.log
# Ctrl+b 후 d: 실행은 둔 채 빠져나오기. 다시 보기: tmux attach -t bench
MODEL=Qwen/Qwen3-1.7B sh experiments/benchmarks/run.sh  # 작은 모델 비교
# 빨리 점검: EXTRA="--max-cases 3 --per-case 5" DATASETS="memconflict atoke"
```

**진행 표시.**
- 각 단계 앞에 `== [3/13] 15:20, 42 min so far: memconflict: answers`처럼 단계 번호, 시각, 경과 시간이 찍힌다.
- 단계 안에서는 tqdm 막대가 그 단계의 남은 시간을 보여 준다. 막대는 dense 임베딩, 사실 추출(단위 수), 답변(질문 × 남은 방법), (선택한 경우) 보조 judge에 각각 하나씩이다.
- 전체 남은 시간은 계산하지 않는다. 단계마다 크기가 다르고, 뒤 데이터의 크기는 불러오기 전에는 모른다.

**W&B.** 프로젝트 `SOOK`, 그룹 `bench-<model>`에 다음이 기록된다.
- 데이터별 answer 실행: 단계별 소요 분, 방법별 match·평균 프롬프트 길이·잘린 프롬프트 수, GPU 사용량.
- score 실행: 데이터 × 방법별 match·exact·f1.
- `<model>/results` 실행: 결과표, 질문 유형별 표, `mem_bitemporal` 대 각 방법 비교표. 같은 id로 갱신된다.
- 질문, 정답, 예측 같은 벤치마크 원문은 올리지 않는다. 콘솔 캡처도 끈다(`WANDB_CONSOLE=off`).
- W&B 없이 돌리려면 `WANDB_MODE=disabled`를 준다. 로그인되어 있지 않으면 `run.sh`가 시작하자마자 멈추고 안내한다.

첫 시도(12/7)는 두 가지 이유로 실패했다.
- 이미지의 Python이 3.11.0rc1이라 torch.compile 가져오기에서 오류가 났다.
- `pip install vllm`이 CUDA 13용 torch(+cu130)를 받았는데, 드라이버 575(CUDA 12.9까지 지원)와 맞지 않았다.

`setup_env.sh`는 uv로 정식 Python을 받고, vLLM GitHub 릴리스의 CUDA 12 휠(+cu129, 없으면 +cu128)과 그에 맞는 torch를 설치한다. 12/7 환경에서는 vLLM 0.32.0이 설치되어 동작했다. `run.sh`는 GPU가 보이지 않으면 데이터별로 실패를 반복하지 않고 바로 멈춘다.

**단계:** 데이터 받기(체크섬 확인) → 데이터별 dense 검색 점수(`retrieve`) → 데이터별 답변(실패해도 다음 데이터로 진행) → 결정론적 채점(`score`) → (선택) 보조 judge → 요약. 이미 끝난 방법은 다시 계산하지 않는다. 그래서 새 방법을 추가한 뒤 `run.sh`를 다시 돌리면 새 방법만 계산한다.

**소요 시간(추정, 재지 않음):**
- vLLM: Qwen3-8B로 다섯 데이터에 몇 시간. 대부분은 MemConflict와 LongMemEval의 사실 추출(세션 수천 개)이다.
- HF 백엔드: `EXTRA`로 표본을 줄인다.

## 가져올 것

1. `experiments/benchmarks/results-<model>.md`: 집계와 사례 단위 비교만 들어 있다. 이 브랜치에 커밋한다.
2. `experiments/benchmarks/bench-<model>.tar.gz`: 문항별 예측, metrics, config이다. 원문이 들어 있으므로 커밋하지 말고 이 대화에 올린다.
3. 어떤 데이터가 실패했다면 `results-<model>.md` 끝에 원본 첫 행 구조가 붙는다. 그것으로 로더를 고친다.

## 알려진 한계

- **추출 지시문이 범용이다.** 데이터별로 조정하지 않았다. 추출 품질이 기억 3종 모두의 상한이다.
- **`full`의 잘림.** 창(28k 토큰)을 넘는 문맥은 앞부분이 잘린다. 이것이 긴 문맥 방법의 실제 조건이다.
- **문자열 채점의 한계.** 자유 서술 답은 맞아도 `exact`가 0일 수 있다. `match`는 기준 답이 짧을 때만 믿을 만하다. 그래서 자유 서술 데이터의 숫자는 방법 간 상대 비교로만 읽는다.
- **규칙 Resolver는 아직 붙이지 않았다.** `mem_bitemporal`은 시간 정보를 붙인 사실 목록을 LLM에 준다. 자유 질문을 (주체, 속성, 날짜) 질의로 바꿔 규칙으로 고르는 단계는 결과를 본 뒤 결정한다.

## Overnight diagnostics (2026-12-08)

From the repo root, run `sh experiments/benchmarks/overnight.sh` in the existing benchmark environment.
It reads `experiments/runs/bench/Qwen3-8B` and writes private incremental outputs and `report.md`
under `experiments/runs/overnight-20261208`. Alternatively set `ARCHIVE=/path/to/bench-Qwen3-8B.tar.gz`.
Set `COMPARISONS` to the W&B CSV to include its original Holm-adjusted p values. Use `ONLY=p0`
for CPU rescoring, `ONLY=p1` for GPU ablations, and `EXTRA_ARMS=1` for both metadata controls in a
fresh output directory. Resume with identical settings. Logs default to SOOK. `WANDB_MODE=offline`
spools aggregates locally when disconnected. The benchmark environment needs torch, transformers,
wandb, numpy and the data extras. The independent judge uses a pinned public BEM reproduction
([model and input format](https://huggingface.co/kortukov/answer-equivalence-bem/tree/b7216e6d26bbe6e7a8da2bec5b00043930ec55ae)).

- P0 rebuilds all sampled IDs from checksum-verified releases, checks questions and references,
  and writes new judgment journals alongside their manifests. Recast AToKe uses whole-entity alias
  exact match. MINTEval counts retain signs. MemConflict bare binary references get polarity scoring.
  For direct MemConflict static-value questions, an explicitly designated correct value takes
  precedence over the competing value in the reference. A unique stated birth date is compared
  deterministically when the response asserts a single date. Exact answers and explicit refusals are resolved first. Remaining free-text equivalence goes to
  BEM with the question, reference and response. The explicit abstention rate is an operational
  pattern-based rate. The abstention subset is identified by the LongMemEval source annotation.
  BEM confidence is recorded for audit. AToKe's historical and updated pair is matched by edit ID.
  Question accuracy uses case-clustered bootstrap. Paired differences average cases equally;
  zero case differences can be dropped for the exact two-sided sign-flip null distribution.
  All 25 corrected p values enter one Holm family. Four MemoryAgentBench cases yield coarse inference.
- P1 uses identical Qwen revision, seed 911, greedy generation, question instruction and metadata-free
  BM25 candidate ranking in each arm. The complete chat input fits 6,000 tokens. Pre/post-budget
  fact and source IDs, ranking scores, prompt hashes and extraction outputs are logged locally.
  Packing may select different facts when fields lengthen a record. The source arm appends the
  visible source chunk(s) for each fact. Dropped source IDs measure context loss. Gold evidence
  recall requires annotations. Arrival falls back to item order if an upstream timestamp is absent.
  Replacement links implement the existing next-different-value heuristic. The original cache can
  be reused only for exact reconstructed unit IDs behind the same visibility boundary and archived
  model/settings. In the exported tarball there is no cache, so extraction runs afresh.
- P2 needs reviewed links between question IDs and visible supporting turns, separate oracle field
  annotations and verified symbolic rule coverage. Session-level annotations are available in
  MemConflict. Reference answer strings are kept out of the oracle. P3 awaits validated TEMPO
  and SOOK-JTD converters, qrels, matched version pairs and interaction strata. The intended
  baselines are BM25, BGE-M3, Qwen3-Embedding-0.6B/4B and TEMPS where compatible.

For the P2 pilot, use the same conditional/dynamic question in all eligible arms. Compare
retrieved visible dialogue, annotated supporting turns, and annotated time/condition fields with
the same reader. Compare the last arm to a symbolic answer only when a verified rule covers the
question. Examine retrieval misses against supporting-turn IDs, field omissions against the
annotation, incorrect answers despite sufficient oracle input, and grader errors by blinded
adjudication. Permit multiple causes and an unresolved category. For P3 report Recall@k and MRR
on source/version IDs independently of joint accuracy (both answers on a matched version pair).
Report counts for each interaction order, dependency depth, event count and rule composition.
