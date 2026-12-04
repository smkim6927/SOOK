# SOOK

SOOK는 같은 기억을 현재 질의에서는 억제하고 과거 질의에서는 다시 선택할 수 있는지 평가한다. 예를 들어 장소 변경 공지가 뒤늦게 정정되면, 같은 날짜의 인수 장소라도 **언제까지 알려진 정보를 쓰느냐**에 따라 답과 근거가 달라질 수 있다.

초기 구현은 Python 3.11 이상에서 CPU로 실행할 수 있다. 기본 실험은 표준 라이브러리만 사용한다. 외부 데이터의 Parquet·JSON 읽기와 LongMemEval-S BM25 실행에 필요한 패키지는 별도 가상환경에 설치한다.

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
