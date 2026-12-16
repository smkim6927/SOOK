# 47. 경쟁 방법과 평가 구성 계획 (2026-12-16, 확인 전)

코드에는 아직 반영하지 않았다. 사용자 확인 뒤 §4 순서로 구현한다.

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

## 5. 확인이 필요한 결정

- `ctxdec`를 넣을지. 가정이 강해서 부록으로 미룰 수 있다.
- 공개 벤치마크에 MHEB (Asai et al.)를 더할지.
- 표 2에 API 모델(학습 없음)을 함께 둘지, 따로 둘지.
