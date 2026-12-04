# 데이터 준비

`scripts/fetch_external.py`는 고정된 revision에서 다음 15개 파일(625,262,188 bytes)을 받아 `data/raw/<name>/`에 저장한다. `scripts/prepare_data.py`는 원본을 읽어 평가 입력과 목록을 `data/processed/<name>/`에 만든다. 외부 6종은 모두 평가용이다. SOOK 게이트의 학습에는 TimelineGen train만 사용한다. 정확한 원본 경로와 체크섬은 [source lock](../configs/sources.lock.json)에 있다.

| 이름 | 이번에 받은 배포본 | 원본 단위 | 준비한 질문 수 | 실행 범위와 공식 출처 |
|---|---|---:|---:|---|
| `timeconflict` | Factual 1k, Fictional 1k JSONL | 각 1,000개 사례 | 각 1,974 | before/after 구조화 근거 선택. [PRISM Edit](https://github.com/CheerCHuang/PRISM-Edit) |
| `memconflict` | 최종 `Data/Step4_4.jsonl` | 30개 persona | 3,750 | 동적·정적·조건부 충돌 질문, 질문이 속한 세션까지의 문맥. [MemConflict](https://github.com/TaoZhen1110/MemConflict) |
| `minteval` | GitHub commits, dialogue, state tracking, wiki revisions Parquet 4개 | 595개 사례 | 15,631 | 질문 종류, 정답, 문맥 위치 인덱싱. [MINTEval](https://huggingface.co/datasets/dinobby/MINTEval) |
| `longmemeval` | `longmemeval_s_cleaned.json` | 500개 질의 | 500 | 전체 인덱싱, 사용자 발화에 근거가 있는 419문항 세션 검색. [LongMemEval-S](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) |
| `atoke` | EE, SE, ME JSON 3개 | 26,458개 사례 | 63,745 | 편집 단계별 시점이 명시된 질문·정답 인덱싱. [AToKe](https://github.com/Arvid-pku/ATOKE) |
| `memoryagentbench` | Accurate Retrieval, Conflict Resolution, Long Range Understanding, Test Time Learning Parquet 4개 | 146개 문맥 | 3,671 | 원본 문맥·질문·복수 허용 정답 인덱싱. Conflict Resolution은 8개 문맥, 800문항. [MemoryAgentBench](https://huggingface.co/datasets/ai-hyz/MemoryAgentBench) |

**질문 수를 읽는 법.** AToKe의 한 사례에는 여러 편집 단계와 과거·변경 후 질문이 들어갈 수 있다. 표는 이번 어댑터가 내보낸 질문을 센다. TimeConflict는 두 버전이 같은 사건과 날짜를 공유하므로 버전별로 집계한다.

**TimeConflict 경로와 시간 해석.** 원본 저장소의 최상위 `TimeConflict/`에는 전체 튜플과 문장 자료가 있고, `PRISM_Edit/data/`에는 실행용 1k 파일 두 개가 있다. 어댑터는 1k 파일에 있는 사실·정답과 원저자 질문의 첫 번째 표현을 보존한다. 각 시기에만 속하는 날짜를 구조화 질의로 전달한다. 이 날짜(`valid_at`)는 질문 문장 속 날짜가 아니라 어댑터가 각 구간에서 고른 기준일이다. `inventory.json`이 이 차이를 센다. Factual에서 "In [월] 연도,"로 시작하는 before 질문 951개(`before_names_a_date`) 중 471개(`before_anchor_outside_named_date`)는 `valid_at`이 문장이 말한 기간 밖에 있다. 60개(`before_gold_misses_named_date`)는 문장이 묻는 기간과 gold 구간이 아예 겹치지 않으며, 모두 수상처럼 날짜가 하루뿐인 사실이다. Fictional은 950·474·59개이다. 따라서 구조화 E1은 유효기간을 읽는 방법이면 구조상 모두 맞히는 연결 점검이고, 문장 속 날짜로 푸는 평가는 따로 해야 한다. 날짜 하나는 하루, 명시적 종료일은 그날까지 포함하는 것으로 처리한다. 각 버전에서 역전 구간 1개와 새 구간만의 날짜를 정할 수 없는 사례 12개를 제외했다. `{version}.excluded.jsonl`에 원본 case ID와 사유가 남는다. 발표 시각이 없는 이 자료에서는 두 기록을 같은 스냅샷으로 제공한다.

**원본 질문 읽기.** TimeConflict 외 5종에는 `questions.jsonl`을 생성한다. 각 줄의 `file`과 0부터 시작하는 `row`가 원본 위치이다. `key`는 원본 사례 안의 질문을 가리키고 `answer`는 평가 레이블이다. MemConflict의 `context_count`는 해당 질문에 공개할 수 있는 `Full_Session_Chain`의 앞부분 길이이다. 원본 프로필·정답 주석을 모델 입력에 섞지 않도록 데이터 처리를 구분했다.

**로컬 생성 데이터.** TimelineGen은 `data/processed/timelinegen/{train,dev,test}.jsonl`에 저장한다. 각 레코드의 유효기간, 관측 시각, 정정 대상과 출처를 보존한다. 같은 family의 정정 조건 두 가지는 한 split에 함께 들어간다. `experiments/stories/run.sh`는 이야기 유형과 날짜 간격을 family마다 바꾼 데이터를 `data/processed/timelinegen-stories/{train,dev,test,heldout}.jsonl`에 저장한다.
