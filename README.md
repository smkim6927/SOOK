# SOOK

SOOK는 같은 기억을 현재 질의에서는 억제하고 과거 질의에서는 다시 선택할 수 있는지 평가한다. 예를 들어 장소 변경 공지가 뒤늦게 정정되면, 같은 날짜의 인수 장소라도 **언제까지 알려진 정보를 쓰느냐**에 따라 답과 근거가 달라질 수 있다.

Python 3.11 이상에서 실행한다. 구조화 게이트와 외부 벤치마크는 CPU에서 실행하며, Qwen3-1.7B 실험은 CUDA 또는 CPU에서 실행할 수 있다. 기본 설치에는 터미널 진행률과 W&B 추적에 필요한 패키지가 포함된다.

## 이 환경에서 첫 실행

저장소 루트에서 다음 명령을 실행하면 합성 시간선을 생성하고, train split으로 작은 분류 게이트를 학습한 뒤 dev/test에서 7개 방법을 비교한다. API 키나 모델 다운로드는 필요하지 않다.

```sh
sh scripts/evaluate.sh
```

새로 준비하는 환경에서는 다음 순서로 데이터 6종과 참고 저장소 10개까지 재현할 수 있다.

```sh
git clone https://github.com/smkim6927/SOOK.git
cd SOOK
sh scripts/setup.sh
sh scripts/fetch_external.sh --with-references
.venv/bin/python scripts/prepare_data.py
sh scripts/evaluate.sh
sh scripts/evaluate_external.sh
.venv/bin/python -m unittest discover -s tests -v
```

외부 데이터 한 종류만 가져올 때는 `sh scripts/fetch_external.sh --datasets timeconflict`와 `.venv/bin/python scripts/prepare_data.py --datasets timeconflict`를 사용한다. 수집 스크립트는 파일 크기와 SHA-256을 재검사하고, 이미 검증한 파일을 재사용한다.

## W&B와 터미널에서 실험 확인

`sh scripts/setup.sh`로 설치하고, W&B에 기록할 환경에서 아래 명령을 실행한다. `WANDB_ENTITY`를 설정하면 해당 팀에 기록한다. 각 실행의 대시보드 URL은 터미널에 표시된다.

```sh
.venv/bin/wandb login
export WANDB_PROJECT=SOOK WANDB_MODE=online WANDB_RUN_GROUP=seed911
sh scripts/evaluate.sh
sh scripts/evaluate_external.sh
```

CPU 게이트는 epoch별 BCE와 학습률을 기록한다. 각 방법은 완료한 에피소드까지의 답·근거 정확도, 과거 회상, 억제 누출, 재활성화, switching 및 bitemporal pair 성공률을 기록한다. 대시보드에서 예를 들어 `sook_gate/answer_accuracy`와 `sook_gate/evidence_accuracy`를 비교할 수 있다. 비율마다 `_hits`와 `_n`이 있으며, 적용 사례가 없는 지표는 분모 0으로 확인한다. LongMemEval-S는 읽은 문항 수, 채점 문항 수, Recall-any/all@1/5/10을 기록한다.

`tqdm`은 학습 epoch·optimizer step, 평가한 방법×에피소드, BM25 원본 문항을 각각 센다. W&B는 CPU 평가의 첫 단위, 이후 10단위마다, 마지막 단위에 누적 점수를 기록한다. 1.7B 평가는 기본적으로 매 에피소드를 기록한다. `SOOK_LOG_EVERY=1`로 모든 평가에서 매번 기록할 수 있다. `WANDB_MODE=offline`은 실행 폴더 아래에 동기화 가능한 기록을 남긴다. `WANDB_MODE=disabled`는 로컬 평가 파일만 생성한다.

## Qwen3-1.7B paired SFT

TimelineGen을 먼저 생성한 뒤 같은 train/dev/test 분할을 사용한다. 아래 학습 명령은 원본 모델의 dev 점수, LoRA 학습 이력·어댑터, 학습 후 dev 점수를 순서대로 저장한다. 평가 명령은 저장한 어댑터를 읽는다. 같은 명령에서 `--adapter`를 생략하면 원본 모델을 평가한다. 각 실행에는 새 출력 경로를 지정한다.

```sh
.venv/bin/python -m pip install -e '.[sft,tracking]'
.venv/bin/python -m sook.paired_sft train --output experiments/runs/sft-911
.venv/bin/python -m sook.paired_sft evaluate --data data/processed/timelinegen/test.jsonl \
    --adapter experiments/runs/sft-911/adapter --output experiments/runs/sft-911-test
```

빠른 점검에는 학습 명령에 `--max-steps 2 --eval-families 1`을 추가한다. 선택된 family의 두 정정 조건을 함께 평가한다. 기본값은 각 train 에피소드의 모든 질의를 학습하며(보류·조건부 포함, 216 step), `--train-probes e2e4`는 E2·E4 두 쌍만 학습한다(72 step). 대시보드의 `train/loss`는 정답 선택지 한 토큰의 cross-entropy이고, 학습한 두 쌍은 `paired_sft/reactivation_accuracy`(E2, 현재 후 과거 재선택)와 `paired_sft/bitemporal_paired_accuracy`(E4)로 확인한다. 선택기는 질의마다 새 프롬프트로 답해 질의 사이 상태가 없으므로 `stateful_switching_accuracy`(E3)는 E2와 같은 값이다.

## 이야기 유형을 다양화한 TimelineGen

기본 TimelineGen은 모든 family가 같은 상대 날짜에 기록과 질의를 둔다. 아래 명령은 family마다 이야기 유형과 날짜 간격을 새로 뽑은 데이터를 만들고, train/dev/test에 없는 유형(`postpone`, `unlinked`)을 `heldout` split으로 따로 저장한 뒤 CPU 방법을 평가한다. 인자 없이 실행하면 Qwen3-1.7B 학습과 평가까지 이어서 실행한다.

```sh
sh experiments/stories/run.sh cpu
```

## 코드와 결과 위치

| 경로 | 내용 |
|---|---|
| `src/sook/` | 관측 가능한 기억 저장소, 검색 점수, CPU 게이트, 지도학습, CLI |
| `benchmarks/schema.py`, `benchmarks/timelinegen/` | 시간축 2개를 가진 레코드, 쌍을 이루는 시간선 생성, gold 검증, family 단위 분할 |
| `benchmarks/adapters/` | TimeConflict 구조화 평가와 나머지 데이터의 원본 질문·정답·문맥 위치 연결 |
| `baselines/`, `evaluation/` | Replay, Append-only, Hard Forgetting, Versioned RAG, Temporal Resolver 및 Oracle 비교, 질의별 예측과 지표 |
| `configs/sources.lock.json`, `external/repos/` | 외부 Git/Hugging Face revision과 파일 해시, 로컬 clone 위치 |
| `data/raw/`, `data/processed/` | 원본 데이터와 변환 결과. 각 데이터 폴더의 `inventory.json`에서 읽은 행·질문 수 확인 |
| `experiments/runs/starter/` | 학습한 `gate.json`, 평가별 `predictions.jsonl`과 `metrics.json` |
| `scripts/`, `tests/` | 재현 명령과 시간 누출·근거 오류·분할 회귀 검사 |

기본 설정은 seed 911, 30개 family이다. 각 family의 두 정정 조건을 같은 split에 둔다. 다른 설정은 `SEED=777 FAMILIES=50 RUN_DIR=experiments/runs/seed777 DATA_DIR=data/processed/seed777 sh scripts/evaluate.sh`로 실행한다.

- [데이터별 범위와 원본](data/README.md)
- [clone 목록과 각 저장소의 용도](external/README.md)
- [E1–E4 실험 정의와 모델 범위](docs/protocol.md)
- [초기 실행 결과](experiments/starter.md)
- [Qwen3-1.7B paired SFT 설정과 실행 상태](experiments/paired-sft.md)
- [점검 실행 기록: 재현, ablation, 템플릿 밖 평가](experiments/audit.md)
- [이야기 다양화와 보류·조건부 질의 학습](experiments/stories.md)
- [공지 문장으로 필드를 숨긴 평가 (TimelineGen-NL)](experiments/nl.md)
- [공개 벤치마크 QA 실험 (판정 근거)](experiments/benchmarks.md)
- [제안 방법의 한계와 발전 방향](docs/limitations.md)
- [다음 단계 계획](tasks/plan.md)
