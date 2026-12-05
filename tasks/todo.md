# 작업 목록 (계획: [plan.md](plan.md))

검증 명령(모든 작업 공통): `PYTHONPATH=src:. .venv/bin/python -m unittest discover -s tests` (torch 테스트는 sft extra가 있는 환경에서).

## Task 1: 결정 요소 라벨 — 완료 (`f69e1f5`)
## Task 2: TimelineGen-NL과 공지 판독 기준선 — 완료 (`4fefc70`)

## Task 3: family 단위 비교 도구
**설명:** 두 방법의 `predictions.jsonl`을 family 단위로 짝지어, 정확도 차이의 정확 sign-flip p값과 family cluster bootstrap 95% 구간, family별 표를 낸다. 결정 요소별 층화도 지원한다.
**완료 기준:**
- [ ] 같은 family 집합이 아니면 거부
- [ ] family 6개가 모두 같은 방향일 때 양측 p = 2/64 = 0.03125
- [ ] `--factor link`처럼 결정 요소 하나로 제한 가능
**검증:** 단위 테스트, 다양화 test에서 Resolver vs Versioned RAG 실행
**의존:** Task 1 · **파일:** `evaluation/compare.py`, `tests/test_temporal.py` · **규모:** S

## Task 4: Qwen 선택기의 공지 텍스트 입력 모드
**설명:** `-nl` 데이터에서는 선택지 표에 구조화 필드 대신 "게시일 + 공지 문장"만 넣는다. 학습 쌍·평가·어댑터 재로드가 같은 입력을 쓴다.
**완료 기준:**
- [ ] NL 에피소드의 프롬프트에 효력일·종료일·조건·정정 ID 열이 없다
- [ ] 작은 Qwen으로 NL train → unseen test 학습·평가가 끝까지 돈다
- [ ] 구조화 데이터의 프롬프트는 바뀌지 않는다(기존 테스트 통과)
**검증:** `tests/test_paired_sft.py` 확장, 작은 모델 실행
**의존:** Task 2 · **파일:** `src/sook/paired_sft.py`, `tests/test_paired_sft.py` · **규모:** S

## Task 5: 생성기 v2 — 결정 요소 할당량과 조합 분할
**설명:** postpone·unlinked를 train에도 넣고, 특정 조합만 heldout에 남긴다. 생성 시 결정 요소 분포를 inventory에 적고, `link` 질의가 기준 미만이면 경고한다. family 수를 train 60 / test 30 / heldout 20으로 늘린다.
**완료 기준:**
- [ ] v2 test에서 두 줄 지름길 ≤ 80%
- [ ] v2 test·heldout 각각 `link` 결정 질의 ≥ 100
- [ ] Resolver가 모든 분할에서 만점(gold 검증)
**검증:** 단위 테스트, 분포 출력
**의존:** Task 1 · **파일:** `benchmarks/timelinegen/stories.py`, `src/sook/pipeline.py`, `tests/test_temporal.py` · **규모:** M

## Task 6: 사용자 공지 브랜치 현상의 통합 (사용자 결정 후)
**설명:** 행사 날짜 연결, 서명본/초안 권위, 숫자 단어 상대일을 NL 문형·현상으로 옮기고, 같은 runner와 지표로 평가한다.
**완료 기준:**
- [ ] 왕복 파싱 테스트 유지
- [ ] 브랜치의 `literal_signed`/`composed_rule`에 해당하는 리더가 같은 경향을 재현
**의존:** Task 2, 사용자 결정 · **규모:** M

## Checkpoint A (12/8)
- [ ] 모든 테스트 통과 · [ ] 작은 Qwen NL 경로 동작 · [ ] v2 분포 기준 충족 · [ ] 사람 검토

## Task 7–12 (Phase 2–3)
[plan.md](plan.md)의 Phase 2–3 참고. 각 실행은 `experiments/nl/run.sh`에 명령으로 남기고, 결과는 `experiments/nl.md`에 결정 요소별·family별로 기록한다.
