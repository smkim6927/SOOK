# 작업 목록 (계획: [plan.md](plan.md))

> 2026-12-08: 현재 작업은 [plan.md](plan.md) 맨 위의 CTD 계획을 따른다. 아래는 이전 방향(필드를 숨긴 시간 기억)의 작업 기록이다.

검증 명령(모든 작업 공통): `PYTHONPATH=src:. .venv/bin/python -m unittest discover -s tests` (torch 테스트는 sft extra가 있는 환경에서).

## Task 1: 결정 요소 라벨 — 완료 (`f69e1f5`)
## Task 2: TimelineGen-NL과 공지 판독 기준선 — 완료 (`4fefc70`)

## Task 3: family 단위 비교 도구 — 완료 (`d14c4a0`, 묶음 단위는 Task 4b)
## Task 4: Qwen 선택기의 공지 텍스트 모드 — 완료 (`95bd844`, 규칙 명시는 Task 4b)

## Task 4b: 적대적 검토 반영 — 완료
**완료 기준:**
- [x] 템플릿을 모르는 일반 판독기 `nl_generic`가 규칙 기준선(일반·unseen 만점 재현)
- [x] discourse 공지에서 `nl_generic` < 완전 파서 (test 96/140, 링크 재현율 0)
- [x] 생성 시 모든 공지 재판독 검사, 윤일·비문·링크 매칭·필드 읽기 차단 수정
- [x] `evaluation/fields.py`, `evaluation/noise.py`, `compare.py --unit`, `over_suppression`, `abstain`
- [x] `baselines/llm_reader.py` (stub 테스트, HF 환경 실행은 Gate R1)
**검증:** 단위 테스트 33개, `sh experiments/nl/run.sh cpu`

## Task 5: 생성기 v2 — 결정 요소 할당량과 조합 분할 (Phase 2)
**설명:** postpone·unlinked를 train에도 넣고, 특정 조합만 heldout에 남긴다. 생성 시 결정 요소 분포를 inventory에 적고, `link` 질의가 기준 미만이면 경고한다. family 수를 train 60 / test 30 / heldout 20으로 늘린다. 할당량만으로는 link 결정 질의를 늘릴 수 없으므로(지금 test 6 family에 2개) 새 이야기 구조가 필요하다.
**완료 기준:**
- [ ] v2 test에서 두 줄 지름길 ≤ 80%
- [ ] v2 test·heldout 각각 `link` 결정 질의 ≥ 100
- [ ] Resolver가 모든 분할에서 만점(gold 검증)
**검증:** 단위 테스트, 분포 출력
**의존:** Task 1 · **파일:** `benchmarks/timelinegen/stories.py`, `src/sook/pipeline.py`, `tests/test_temporal.py` · **규모:** L

## Task 6: 사용자 공지 브랜치 현상의 통합 — 완료 (`8768aae`, `7777ed6`)
**설명:** 행사 날짜 연결, 서명본/초안 권위, 숫자 단어 상대일을 NL 문형·현상으로 옮기고, 같은 runner와 지표로 평가한다. 권위는 스키마·Resolver에 `status`가, 사건 기준일은 공지 간 판독(`compose`)이 필요하다. `paired_sft`의 `choose_batch`(그 브랜치)와 `text_only`(이 브랜치)는 `choose_batch([choice_prompt(records, query, self.text_only)])`로 합친다.
**완료 기준:**
- [ ] 왕복 파싱 테스트 유지
- [ ] 브랜치의 `literal_signed`/`composed_rule`에 해당하는 리더가 같은 경향을 재현
**의존:** Task 2, 사용자 결정 · **규모:** L

## Gate R1 (12/8)
- [ ] A100 환경 `sh experiments/nl/run.sh gpu` · [ ] 필드 정확도·E2/E4로 판정 ([plan.md](plan.md) 반증 기준) · [ ] 사람 검토

## Task 8, 9, 13, 14 (Phase 2) · Task 11 축소 (Phase 3)
[plan.md](plan.md) 참고. 각 실행은 `experiments/nl/run.sh`에 명령으로 남기고, 결과는 `experiments/nl.md`에 필드·결정 요소·family별로 기록한다. Task 7(날짜 프로브)은 30분짜리만, Task 10·12는 잘라냈다.
