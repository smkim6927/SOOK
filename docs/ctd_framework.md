# CTD 평가 틀: Compositional Temporal Dependency (2026-12-08)

> 브랜치 `ctd-eval`. 주제 수정안(가제 *SOOK: Learning Compositional Temporal Dependencies for Version-Aware Reasoning*)의 평가와 데이터를 정한다. 조사 근거는 보고서 "CTD 벤치마크 검증과 공백 분석"(12/8)에 있다.

## 1. 제약과 원칙

- **LLM judge와 사람 평가는 쓰지 않는다.** 모든 주 지표는 정답 ID, 날짜, 버전, 집합, qrels로 계산한다.
  - 공식 채점이 LLM judge인 벤치마크는 결정론적 부분만 쓰거나 뺀다. 해당하는 것: TEMPO의 시간 지표, German QA, Overruled Task 1, NitiBench+ 본점수.
- **합성 데이터의 결과는 통제 점검이다.** SOOK-JTD는 원인을 가르는 진단용이다. 결론은 공개 데이터와 실데이터 기반 SOOK-KR로 확인한다.
- **평가 데이터는 학습에 섞지 않는다.** FiscalQA Pro는 canary GUID로 학습 사용 금지를 요청한다. ToT는 데이터 카드에 학습 금지가 적혀 있다.
- **기존 QA 실험(MemConflict 등)은 보조로 둔다.** 기억 보존을 보는 실험이다. 자유 서술 답이라 문자열 채점이 정확도를 낮게 잡는다.

## 2. 네 능력과 데이터

| 능력 | 공개 데이터 (결정론 부분) | SOOK 데이터 |
|---|---|---|
| (1) 판단마다 기준 시점 결정 | CALRK-Bench type-1 (한국, 100문항, 라이선스 없음) · TALD(미공개) | SOOK-KR T4 (행정기본법 제14조 기본 규칙) · SOOK-JTD L3 |
| (2) 여러 규정의 버전 공동 선택 | FiscalQA Pro(단일 조문) · LexTemporis(한국 SME, 규칙 작성 과제) | SOOK-KR T3 (법률–시행령) · SOOK-JTD L5 |
| (3) 버전 조합으로 판단 | LexTemporis · CoTempQA · Complex-TR (구간·다중홉 조합) | SOOK-JTD L4–L5 |
| (4) 정정 후 영향받는 판단 식별 | (같은 사례에서 결정론적으로 묶은 공개 데이터 없음) | SOOK-JTD L6 |
| 여러 시기 근거 검색 | TEMPO (nDCG@10, 단계별 포함) | SOOK-KR 검색형 |

**공백 주장은 좁혀야 한다.**
- arXiv 2611.24055(LexTemporis, 2026-11)가 한국 법령에서 (1)–(3)을 같은 사례에 두고 결정론적으로 채점한다.
- 그래서 우리가 주장할 수 있는 것은 두 가지이다.
  - (4)를 (1)–(3)과 같은 사례에 묶어 정답 집합 일치로 채점하는 것.
  - 복잡도 요인을 하나씩 조절해 실패 원인을 가르는 것.
- 방법의 저랭크 고차 상호작용은 HOFM, TNTComplEx 같은 CP 분해 상호작용과 형태가 같다. 그래서 새 모델 구조로 주장하지 않는다. 주장은 실험으로 확인된 경험적 발견으로 한정한다.

## 3. 연결 상태

| 데이터 | 상태 | 명령 | 지표 |
|---|---|---|---|
| FiscalQA Pro (CC BY 4.0) | 연결됨. lock에 SHA-256 고정 | `fetch_external.py --datasets fiscalqa`, `-m benchmarks.adapters.fiscalqa`, `-m evaluation.retrieval_eval --data data/processed/fiscalqa --date-filter --group-field cid` | 버전 정확도(success@1), 조문 정확도(group@1), nDCG@10 |
| TEMPO (HF, 학습 split 없음) | 변환기 작성. A100에서 실행 | `scripts/fetch_tempo.py`, `retrieval_eval` | nDCG@10, Recall (시간 지표 제외) |
| TGQA (MIT), CoTempQA | LLM 실행기 작성. A100에서 실행 | `-m evaluation.temporal_qa` | EM, token F1, 집합 EM/F1 |
| SOOK-KR (legalize-kr, `69d0128`) | 구축됨 (`dcfbd8b`) | `scripts/build_kr_law.py` | 버전 ID, 공동 버전(JVA), BEIR |
| SOOK-JTD | 구축됨 (`6e0e15a`) | `scripts/build_jtd.py` | JVA, HDA(k), TCC, TCVR, 전파 F1, Brier·ECE·AURC |
| Complex-TR (CC BY-SA, 15.6GB) | 보류. 파일과 split 대응이 미확인 | — | Set Acc, Answer F1 (구분자 ` $and `) |

### 첫 측정 (12/8, CPU, 이 컨테이너)

FiscalQA Pro의 209문항을 BM25로 측정했다. 대상은 32,436개 조문 버전 중 질문 날짜에 시행 중인 버전을 찾는 과제이다.

| 방법 | 버전 정확도 (success@1) | 조문 정확도 (group@1) | nDCG@10 |
|---|---|---|---|
| BM25 | 0.067 | 0.828 | 0.253 |
| BM25 + 날짜 필터 | 0.794 | 0.799 | 0.904 |

- 날짜를 보지 않는 검색기는 조문은 대부분 찾는다. 하지만 버전은 거의 맞히지 못한다.
- 날짜 필터 하나로 버전 정확도가 0.79까지 오른다. 남은 오차는 대부분 조문을 찾는 데서 나온다(0.799).
- 이는 FiscalQA 논문이 단일 기준 날짜 버전 선택에서 보고한 결과와 같은 방향이다. 그래서 학습 필요성은 단일 날짜에서는 주장하지 않는다. 기준 시점 결정과 공동 적용에서 본다.

### SOOK-KR test (BM25, CPU, 12/8)

test는 보류된 법령 4개(8,355 qrels)이다. success@1은 버전 정확도, group@1은 조문 정확도이다.

| 과제 | BM25 버전 | BM25 조문 | +날짜 필터 버전 |
|---|---|---|---|
| T1 시점별 버전 | 0.229 | 0.859 | 0.806 |
| T2 as-known | 0.235 | 0.851 | 0.567 (아래 주의) |
| T3 법률–시행령 | 0.214 | 0.866 | 0.781 |
| T4 기준 시점 | 0.140 | 0.963 | 0.841 |

- 주의: T2의 날짜 필터 값은 과소평가된 것이다. as-known에서는 관측일에 아직 공포되지 않은 후속 판본이 직전 판본의 종료일을 정하면 안 된다. 그런데 지금 필터는 그 종료일을 그대로 쓴다. 고칠 때까지 T2 필터 값은 쓰지 않는다.
- T4의 필터는 질의에 적힌 기준일을 쓴다. 그래서 기준 시점을 이미 안다고 가정한 값이다. 기준 시점을 모델이 정하는 조건은 아직 측정하지 않았다.

### SOOK-JTD 진단 기준선 (test_iid + test_heldout 1,200사례, joint EM %)

브랜치 `jtd-interaction-order`에서 다시 생성했다(차수 통제 후). 릴리스 전체 8,600사례가 `scripts/validate_jtd.py`의 독립 검증(문장 판독, 검사기 라벨, 요인 재계산, 복합 조항 pivotal, 입력 폐포)을 실패 0으로 통과한다.

| 기준선 | 전체 | L1 | L2 | L3 | L4 | L5 | L6 |
|---|---|---|---|---|---|---|---|
| 최신 버전 | 21.6 | 55.3 | 64.7 | 18.7 | 17.6 | 2.0 | 0.8 |
| 단일 기준점 | 35.2 | 72.0 | 80.7 | 29.3 | 42.0 | 10.4 | 7.2 |
| 규칙별 독립 | 61.6 | 100 | 100 | 100 | 44.8 | 34.8 | 36.0 |
| 관측 시점 무시 | 96.0 | 100 | 68.0 | 100 | 100 | 100 | 100 |
| 정정 무시 | 79.8 | 100 | 100 | 100 | 100 | 100 | 2.8 |
| 첫 사건만 확인 | 97.5 | 100 | 100 | 100 | 92.8 | 98.0 | 97.2 |

- 각 휴리스틱은 무시하는 요인이 처음 등장하는 수준에서 무너진다. 그래서 수준 설계가 원인을 가른다.
- 차수 k: 이전에는 k를 올리면 복합 조항 적용률이 떨어져 조항을 무시하는 방법이 높은 k에서 유리했다(85→100%). 지금은 k가 연구 변수인 곳(order sweep, test_heldout k=3–4)에서 복합 조항을 fires/near miss 50:50으로 통제하고, 나열 사건이 실제로 pivotal인지 확인한다. 통제 후 order sweep에서 규칙별 독립은 k=2–5 모두 50%로 평평하다.
- 첫 사건만 확인하는 판독기는 k ≥ 3의 near miss에서만 틀린다(order sweep 36/40/30%, 늦은 사건이 첫 자리일 확률 근처). 셀당 50사례라 k=3–5 사이 차이는 잡음 범위다.
- 남은 차이: 최신 버전과 gold의 일치율(0.35–0.42)과 near miss의 늦은 사건 유형이 k마다 다르다. HDA(k)는 `factors["compound"]`로 층화하고 사건 유형별로도 확인한다.

## 4. 지표

| 단계 | 지표 | 비고 |
|---|---|---|
| 검색 | Recall@k, Success@k, nDCG@10, MRR, group@1 | `evaluation/retrieval_metrics.py`. 동점은 문서 ID로 깬다 |
| 적용 | 버전 정확도, JVA (버전 벡터 완전 일치), TCVR | JVA는 exact match의 적용이다. 새 지표라고 주장하지 않는다 |
| 판단 | 판단 정확도, 근거 F1, 전파 F1, TCC (contrast-set 일관성) | 변경 쌍과 불변 쌍을 따로 보고한다 |
| 차수 | HDA(k): 상호작용 차수 k별 정확도, 요인별 sweep | 사건 수와 차수를 분리한다 |
| 보정 | Brier, ECE (구간 수 명시), AURC | 정답 여부는 결정론적으로 정한다 |

- 구간은 family(사례, 조문, 이야기) 단위로 다시 뽑는다.
- 방법 간 비교는 family 단위 sign-flip 검정으로 한다(`evaluation/compare.py`).

## 5. 기준선 (검증 결과에 따른 역할)

- **실행**
  - BM25, BGE-M3, Qwen3-Embedding 0.6B·4B. 8B는 추론만 한다.
  - 날짜 필터 변형(R4).
  - TSM, TEMPS(시각 있는 데이터만), Diver-Retriever-4B(검색기만).
  - 규칙 기준선(최신 버전, 단일 기준점, 규칙별 독립, as-of-now).
  - 기호 파이프라인. LLM이 필드를 추출하고 규칙 Resolver가 실행한다. 리뷰어가 반드시 요구할 기준선이다.
- **선택:** TPOUR. 학습은 A100 한 장에 맞지만, 여러 날짜의 Wikipedia 덤프를 준비하는 비용이 크다.
- **인용만:**
  - 코드나 체크포인트가 없는 것: Q-TIE(저장소 비공개), TempRetriever, TS-Retriever, MRAG, TMRL.
  - 입력이 다른 것: TFLEX(구조화 TKG 질의).
  - 검색기가 아닌 것: TG-LLM(QA 판독기), RLCR(보정 학습 방법).
- **제외:** DIVER 전체 파이프라인(14B–32B LLM 필요).

## 6. 관문

1. **G1:** 기존 검색기와 LLM이 기준 시점 결정, 공동 버전 선택, 차수 k 증가에서 단일 날짜보다 크게 실패하는가?
   - 실패가 규칙별 독립 오류의 곱보다 큰지 검정한다. 비교 대상은 결합 정확도와 Π p_i이다.
2. **G2:** 고차 상호작용이 매개변수를 맞춘 MLP·attention보다 held-out 조합에서 나은가?
3. **G3:** 외부 데이터에서도 이득이 남는가? 대상은 FiscalQA, TEMPO, SOOK-KR, 그리고 접근이 가능하면 LexTemporis이다.
4. **G4:** 보정 학습이 정확도를 유지하면서 Brier와 AURC를 개선하는가?
