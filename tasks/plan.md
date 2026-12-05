# 구현 계획: 필드를 숨긴 시간 기억 평가와 학습 판독기 (2026-12-05 → 2027-01-04)

근거: 문제 분석·문헌 조사 보고서 "SOOK 시간 기억 해결책 조사"(2026-12-05), [점검 기록](../experiments/audit.md), [다양화 실험](../experiments/stories.md).

## 개요

구조화 필드가 주어지면 Temporal Resolver가 정답의 정의이므로, 학습 방법이 이길 자리가 없다. 학습 모델이 맡을 일을 "필드를 보고 고르기"에서 "글에서 효력일·종료일·조건·정정 대상을 읽기"로 옮긴다. Resolver는 기호 부품으로 남긴다. 평가는 질의마다 어떤 규칙 요소가 정답을 정하는지(`factor:*`)로 나누고, family 단위로 검정한다.

## 이미 된 것 (브랜치 `nl-notices`)

- `f69e1f5` 결정 요소 라벨: `valid_time`(유효기간 + 최근 기록으로 충분), `link`, `condition`, `effective_date`, `combined`. 다양화 train 420질의 중 `link`는 3개뿐이다.
- `4fefc70` TimelineGen-NL: 기록을 공지 문장으로 쓰고 필드를 숨긴다. `seen`/`unseen` 문형은 서로 겹치지 않는다. test 140질의에서 학습 문형 규칙 리더는 seen 140, unseen 57을 맞힌다.

## 설계 결정

- **gold는 생성기에서 정하고, 텍스트는 필드를 모두 담는다.** 모든 문형을 읽는 파서가 6,560건 공지를 왕복 복원해야 한다(테스트로 고정). 그래서 오답은 판독 실패이고, 과제가 모호해서 생기는 오답은 없다.
- **규칙 기준선은 학습 문형만 아는 리더**이다. 생성기를 뒤집는 완전 파서는 항상 만점이므로 비교 대상이 아니라 sanity check로만 쓴다. 실질적인 경쟁자는 LLM 추출기 + Resolver이다(Phase 2).
- **사용자 브랜치 `experiment/public-time-evidence`와 합치는 방식:** 행사 날짜 연결, 서명본/초안 권위, 숫자 단어 상대일 현상을 `narrate.py`의 문형·현상 목록으로 옮겨, 평가를 하나의 runner와 지표 체계로 모은다. 사용자 결정이 필요하다(아래 열린 질문).
- **통계:** 독립 단위는 family이다. family 단위 짝 sign-flip 검정과 family cluster bootstrap 구간을 쓴다. 학습 방법은 3 seed 이상으로 돌린다.

## 작업 목록 (상세는 [todo.md](todo.md))

### Phase 1 — CPU, 12/5–12/8
- [x] Task 1: 결정 요소 라벨
- [x] Task 2: TimelineGen-NL과 공지 판독 기준선
- [ ] Task 3: family 단위 비교 도구 (sign-flip, cluster bootstrap, family별 표)
- [ ] Task 4: Qwen 선택기의 공지 텍스트 입력 모드 (NL 데이터 학습·평가)
- [ ] Task 5: 결정 요소 할당량과 조합 분할을 갖춘 생성기 v2
- [ ] Task 6: 사용자 공지 브랜치의 현상을 NL 문형으로 통합 (사용자 결정 후)

### Checkpoint A (12/8)
- [ ] 모든 테스트 통과, 작은 Qwen으로 NL 학습·평가 경로가 끝까지 동작
- [ ] v2 test에서 두 줄 지름길 ≤ 80%, `link` 결정 질의 ≥ 100개
- [ ] 사람 검토

### Phase 2 — HF 접근 환경 (AMX CPU / A100), 12/8–12/14
- [ ] Task 7: 날짜 읽기 프로브 (원본·기존 SFT)
- [ ] Task 8: NL 종단 SFT 격자 (seen 문형 학습 → seen/unseen·heldout 평가, 3 seed, 대조군·순서 섞기 유무)
- [ ] Task 9: LLM 추출기 + Resolver (Qwen3-1.7B 프롬프트·LoRA, A100에서 Qwen3-8B), 필드 정확도와 링크 P/R
- [ ] Task 10: 기록별 VALID 점수화와 임계값 보류

### Checkpoint B = Gate R1 (12/14)
- [ ] 반증 기준 판정 (아래)

### Phase 3 — 12/15–12/22
- [ ] Task 11: 실데이터 부분집합 (MemConflict static·conditional, MINTEval History)과 rms_bench 짝 프로브 이식
- [ ] Task 12 (선택): best SFT에서 시작하는 GRPO, 3값 보상

### Phase 4 — 12/23–1/4
- [ ] 헤드라인 5 seed, ablation, 12/27 동결, 집필

## 반증 기준 (Gate R1, 12/14)

| 가설 | 접는 조건 |
|---|---|
| 학습 판독기 + Resolver가 같은 크기 프롬프트 추출기보다 Oracle 격차를 줄인다 | 강한 프롬프트 추출기 + Resolver가 Oracle과 2%p 이내 → 측정·원인 분해 논문으로 전환. 학습 판독기의 우위가 family sign-flip p ≥ 0.05(≥10 family, 3 seed)면 기각 |
| NL 트랙이 아직 규칙으로 풀리지 않는다 | 학습 문형 규칙 리더가 unseen 문형에서 95% 초과 → 현상 보강 |
| 생성기 v2가 지름길을 끊는다 | v2 test에서 두 줄 지름길 > 80% |
| 원본 1.7B의 병목은 날짜 읽기이다 | 순수 날짜 비교 프로브 ≥ 90% → 기록별 점수화로 우선순위 이동 |

## 위험과 대응

| 위험 | 영향 | 대응 |
|---|---|---|
| 합성 문형이 단순해 LLM 추출기가 곧바로 만점 | 높음 | 그 자체를 결과로 보고(필드 읽기가 쉬운 영역), 실데이터 부분집합에서 다시 검증 |
| 사용자 공지 브랜치와 작업 중복 | 중간 | Task 6에서 한 runner로 통합, 결정 전에는 그 브랜치를 수정하지 않음 |
| 이 작업 환경은 HF 차단·GPU 없음 | 중간 | Phase 1은 CPU 전용. Phase 2 명령은 실행 스크립트로 넘김 |
| family 수 부족으로 차이 판정 불가 | 높음 | v2에서 test ≥ 30, heldout ≥ 20 family. 결정 요소별 층화 보고 |

## 열린 질문

- `experiment/public-time-evidence`를 main에 따로 병합할지, NL 문형으로 통합할지.
- Phase 2의 A100 사용 가능일(8B 추출기, GRPO).
