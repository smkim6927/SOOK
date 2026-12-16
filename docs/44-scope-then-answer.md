# 44. 범위 먼저, 답은 그다음 (scope-then-answer, 2026-12-14)

> 38번 CFR이 기각된 뒤의 방법이다. 40번 3절의 개선안 중 "수리 입력에 판정 단서"를, 단서를 모델이 스스로 만들고 프로그램이 입력을 다시 쓰는 형태로 구체화했다.
> 표기: [측정] 기존 결과 · [제안] 새 설계 · [가설] 실험으로 확인할 것. 최초성은 주장하지 않는다.

## 1. 근거 [측정, 12/14 재채점]

| CFR 조건 | 누출된 초안 출력 비율 | 그중 표시 | 전체 표시 비율 | 누출 출력 / 맞은 출력의 확신도 | 그중 수리 성공 |
|---|---:|---:|---:|---|---:|
| cfr-sup | 12.0 | 2.2 | 23.1 | 0.81 / 0.82 | 1.1 |
| cfr-nopen | 12.2 | 7.4 | 26.5 | 0.78 / 0.81 | 2.1 |
| cfr-noown | 9.7 | 4.0 | 20.1 | 0.80 / 0.82 | 1.3 |
| cfr | 12.8 | 0.0 | 0.0 | 0.83 / 0.83 | 0.0 |
| repair (전부 수리) | 11.7 | 100 | 100 | — | 7.8 |

- **확신도는 누출을 보지 못한다.** 누출된 출력의 확신도가 맞은 출력과 같다(누출 0.78–0.83, 맞음 0.81–0.83; 한 쌍만 들 때는 cfr-noown의 0.80 / 0.82). 그래서 평균보다 덜 표시된다(2–7% 대 20–27%).
- **표시해도 고치지 못한다.** 모든 출력을 수리하게 한 repair에서도 누출 출력의 7.8%만 고쳐졌다. 같은 입력을 다시 보니 같은 답이 나온다.
- **gold 값 NLL(정답 값 토큰만):** cad+ 0.041–0.045, cfr 계열 0.34–0.46, rlcr-only 0.62다. 수리를 학습했지만 확신도 블록이 없는 repair는 0.044다. 확신도 블록을 학습한 조건에서 gold 값의 확률이 떨어졌다(H12 기각).
- **읽기 문제가 아니다.** base 모델은 gold 구조를 받아도(solve) 누출한다(f test leaked 16.2%, direct 23.5%).

결론: 누출은 "질의가 쓸 수 있는 기록의 범위"를 정하지 못해서 생긴다. 고치려면 두 번째 답이 다른 입력을 봐야 한다.

## 2. 방법 [제안]

1. **범위(scope):** 모델이 질의 컷오프 때문에 쓸 수 없는 기록의 id를 나열한다. 컷오프 뒤에 기록된 사건과 정정, 컷오프 뒤에 공포된 규정 판본이다. 출력은 `{"late": ["E3", "C1", "R2.v3"]}`다. 컷오프가 없는 사례는 이 단계를 건너뛴다.
2. **다시 쓰기(프로그램):** 나열된 기록을 기준으로 사례를 "그 시점에 알려진 사례"로 고친다.
   - 정정과 판본은 지운다.
   - 사건은 날짜를 미상으로 바꾼다.
   - 컷오프는 없앤다.
3. **답(answer):** 같은 모델이 다시 쓴 사례에 평소 답 프롬프트로 답한다.

- **다시 쓰기가 정답을 보존하는가:** 정확한 목록으로 다시 쓰면 해석기의 답이 원래 사례(컷오프 적용)와 같다. 컷오프가 있는 4,400 사례 전부에서 확인했고, 렌더링 실패는 0건이다(`tests/test_view.py`).
- **누출 칸이 사라지는 이유:** 컷오프 뒤에 정정이 기록된 family에서는, 다시 쓴 C11과 C10이 같은 사례가 된다(누출되는 정정이 지워진다). 범위가 맞으면 누출 효과는 구성상 0이다. 따라서 방법의 실제 기여는 다음 셋에 달려 있다.
  1. 모델이 범위를 스스로 맞히는가(학습 분포 밖 포함)
  2. 다시 쓴 사례에서의 정답률(C10, 그리고 정정이 컷오프 앞인 family의 적용 비용)
  3. 컷오프가 없는 사례(v2 대부분)를 해치지 않는가
- **학습 (`view` 조건):** cad r17에서 시작하고, 2단계 예산을 cad+와 같게 둔다(MAX_PAIRS 1600, 200 step).
  - 쌍의 각 세계마다, 컷오프가 있으면 범위 NLL과 정확한 목록으로 다시 쓴 사례의 답 NLL을, 없으면 평소 답 NLL을 쓴다.
  - 범위 시퀀스만큼 처리 토큰이 늘어나므로 함께 보고한다.
- **추론:** `--mode view`는 모델의 범위로, `--mode view-oracle`은 정확한 범위로 다시 쓴다. view-oracle은 상한이고, 학습 없이 기존 adapter에도 쓸 수 있다.
- **비교의 정직성:** SOOK에서는 기록일이 구조화돼 있어 프로그램으로도 범위를 정할 수 있다(= view-oracle). 방법의 주장은 "모델이 범위를 명시적으로 정하게 하면 누출이 사라지고 정답률이 오른다"이다. 범위 판정을 학습할 필요가 있느냐는 질문에는, 범위 정확도의 OOD 결과(특히 ood_time의 2031년 이후 날짜)로 답한다. 자연어 기록에서 범위를 정하는 실험(SOOK-Case, ExAnte 형식)은 한계와 다음 연구로 적는다.

## 3. 가설과 기각 조건 [가설]

| | 가설 | 지표 | 기각 |
|---|---|---|---|
| H14 | 정확한 범위로 다시 쓰면 cad+가 나아진다 (학습 없이) | cad+-s777 view-oracle 대 cad+-s777: f IID·OOD joint, 누출 효과, 적용 비용 | f IID joint가 오르지 않음. **이 경우 학습 실험을 하지 않는다** |
| H15 | 모델이 범위를 맞힌다 | 범위 정확 일치, id 재현율·정밀도 (IID, OOD 각각) | IID 정확 일치 < 95% 또는 OOD < 90% |
| H16 | view > cad+ | f IID·OOD joint, TCC, 누출 효과 (두 seed) | bootstrap 차이 구간이 0 포함, 또는 누출 효과가 두 seed 모두에서 10점 넘게 줄지 않음 |
| H17 | 컷오프 없는 사례를 해치지 않는다 | v2 IID joint | cad+보다 1점 넘게 낮음 |

## 3.1 H14 1차 결과 (12/14, cad+-s777, view-oracle, 컷오프 줄 제거)

| split | cad+-s777 | view-oracle |
|---|---:|---:|
| f-test joint | 44.6 | 44.1 |
| f OOD joint (5개 평균) | 31.7 | 30.4 |
| v2 IID joint | 55.0 | 56.2 |
| v2 OOD joint (5개 평균) | 33.0 | 32.7 |
| f-test 상호작용 I | +27.0 | −3.0 |
| f-test NSR | 약 68 | 1.8 |

- 누출은 설계대로 사라졌다. 상호작용이 0 근처가 됐고, 같아야 할 쌍에서 답이 바뀌는 비율(NSR)이 거의 0이다.
- 그런데 joint는 오르지 않았다. C11-이후 칸만 좋아졌다면 f-test joint가 약 +3.6 올라야 한다(누출 효과 28.7 × 150/1200). 그만큼을 다른 칸에서 잃었다는 뜻이다.
- 가장 그럴듯한 원인: 원래 C10은 "컷오프가 있으면 늦게 기록된 사건에 걸린 규정은 insufficient"라는 쉬운 단서로 풀린다. 다시 쓴 사례에는 컷오프 줄이 없어, 날짜 미상을 논리로 전파해야 한다.
- 확인 방법:
  1. `scripts/factorial_cells.py`로 칸별 오류를 비교한다(CPU, 몇 초).
  2. 컷오프 줄을 남기는 변형(`--keep-cutoff`)을 잰다. 다시 쓴 사례는 컷오프를 남겨도 정답이 같고(테스트로 확인), C11-이후와 C10-이후는 여전히 같은 사례가 된다.
- 판정은 두 결과를 본 뒤 한다. 사전에 정한 기준(f IID joint 상승)은 유지한다.
- **칸별 비교 (f-test, 오류 %):**

  | | joint | E_C00 | E_C01 | E_C10 이전 | E_C11 이전 | E_C10 이후 | E_C11 이후 | 누출 효과 | 적용 비용 | I |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | cad+-s777 | 44.6 | 61.3 | 64.0 | 36.0 | 66.7 | 30.7 | 59.3 | 28.7 | 30.7 | 27.0 |
  | view-oracle (컷오프 줄 제거) | 44.1 | 61.3 | 65.3 | 52.0 | 54.0 | 44.0 | 44.0 | 0.0 | 2.0 | −3.0 |

  - 원인이 확인됐다. C11은 두 절반 모두 13–15점 좋아졌고, C10은 13–16점 나빠졌다. C00/C01은 그대로다(프롬프트가 같고, 1.3점 차이는 vLLM 배치 잡음).
  - 학습 모델이 C10을 쉽게 푸는 이유의 일부는 "컷오프 줄이 있으면 늦게 기록된 사건은 insufficient"라는 표면 단서다. 컷오프 줄 없이 날짜 미상만 남기면 오류가 13–16점 오른다. 이는 진단 절에 쓸 수 있는 발견이다.
  - 다시 쓴 사례에서는 C10과 C11의 오류가 같아진다(누출 효과 0, 적용 비용 30.7 → 2.0).

## 3.2 H14 판정: 통과 (12/14, 컷오프 줄을 남긴 다시 쓰기)

| | f-test joint | f OOD 평균 | v2 IID | v2 OOD 평균 | E_C10 이전 | E_C11 이전 | E_C10 이후 | E_C11 이후 | 누출 효과 | 적용 비용 | I |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cad+-s777 | 44.6 | 31.7 | 55.0 | 33.0 | 36.0 | 66.7 | 30.7 | 59.3 | 28.7 | 30.7 | 27.0 |
| view-oracle (줄 제거) | 44.1 | 30.4 | 56.2 | 32.7 | 52.0 | 54.0 | 44.0 | 44.0 | 0.0 | 2.0 | −3.0 |
| **view-oracle (줄 유지)** | **46.9** | **34.4** | 56.2 | 33.1 | 36.7 | 66.7 | 35.3 | 35.3 | 0.0 | 30.0 | 10.3 |

- **통과:** 학습 없이 정확한 범위로만 다시 써도 f-test +2.3, f OOD +2.7이다. 누출 효과는 0이 되고, v2는 해치지 않는다. 사전 기준(f IID joint 상승)을 넘었으므로 `view-cut`을 학습한다.
- **남은 오류:** 정정이 컷오프 앞에 기록된 family의 적용 비용(30.0)이다. C11 이전 칸은 66.7로 그대로다. 컷오프 줄을 지운 다시 쓰기에서는 이 칸이 54.0으로 내려갔다. 그래서 답 단계를 다시 쓴 사례로 학습하면(view-cut) 이 칸도 줄 수 있다. 줄지 않으면 이 칸은 다음 개선 대상이고, 논문 한계로 적는다.
- **상한의 뜻:** view-oracle은 범위를 정확히 아는 경우다. 학습한 범위 단계의 정확도가 이 상한에 얼마나 다가가는지가 H15다.

## 3.3 view-cut 학습 1차 결과 (12/14, seed 777)

| | f-test joint | f OOD 평균 | E_C00 | E_C01 | E_C10 이전 | E_C11 이전 | E_C10 이후 | E_C11 이후 | 누출 효과 | 적용 비용 | 수정 비용 | I |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cad+-s777 | 44.6 | 31.7 | 61.3 | 64.0 | 36.0 | 66.7 | 30.7 | 59.3 | 28.7 | 30.7 | 2.7 | 27.0 |
| cad+ + view-oracle (줄 유지) | 46.9 | 34.4 | 60.3 | 65.0 | 36.7 | 66.7 | 35.3 | 35.3 | 0.0 | 30.0 | 4.7 | 10.3 |
| **view-cut-s777** | **47.7** | **33.3** | 63.3 | 63.3 | 38.0 | 50.7 | 38.0 | 38.7 | **0.7** | **12.7** | 0.0 | 6.7 |

f OOD 평균은 depth 8.7, ops 20.7, roles 49.8, time 45.7, arity 41.8의 평균이다. v2 OOD는 roles 57.3, time 55.3, arity 19.7이 보였다(IID·ops·depth는 화면 밖).

- **좋아진 점:** 학습한 범위 단계로도 누출 효과가 0.7로 남았다(cad+ 28.7). 답 단계를 다시 쓴 사례로 학습하자 적용 비용이 30.7에서 12.7로 줄었다(C11 이전 66.7 → 50.7). 정확한 범위를 준 상한(46.9)보다 joint가 높다.
- **비용:** C10 이후 오류가 30.7 → 38.0이다. 정확한 범위로도 35.3이었으니 일부는 다시 쓴 형식 탓이다. 나머지가 범위를 잘못 잘라서(over-cut)인지는 `scripts/scope_cells.py`로 본다. 한 칸이 150건이라 짝짓지 않은 차이의 표준오차가 약 5.5점이다. seed 911에서 같은 방향이면 한계로 적는다.
- **판정 상태:** H16은 seed 하나만 통과(joint +3.1, 누출 −28.0). H15(범위 정확 일치 IID ≥95%, OOD ≥90%)와 H17(v2 IID ≥ 54.0)은 `scope_cells.py` 출력으로 판정한다.
- **공정성:** view-cut은 기존 f-test 결과를 보고 골랐다. 최종 숫자는 docs/40 1.3의 새 f-test에서 한 번만 낸다. 학습은 이와 무관하므로 seed 911과 Llama 학습을 먼저 진행한다.

## 3.4 H15·H17 판정 (12/15, view-cut-s777, `scripts/scope_cells.py`)

| | 범위 정확 일치 | over-cut | under-cut | joint |
|---|---:|---:|---:|---:|
| f-test (600) | 98.8 | 0.7 | 0.8 | 47.7 |
| f OOD 5개 (각 300) | 94.0–99.0 | 1.0–6.0 | 0.7–3.7 | |
| v2-test_iid (100) | **63.0** | 16.0 | 27.0 | 54.7 |
| v2 OOD roles·time (각 50) | **52.0, 62.0** | 24.0, 18.0 | 30.0, 34.0 | |
| IID pooled (700) | **93.7** | 2.9 | 4.6 | |
| OOD pooled (1,600) | 94.3 | 4.2 | 3.6 | |

- **H15 기각(사전 기준 그대로):** IID pooled 93.7 < 95. OOD pooled는 94.3으로 넘지만, 1,600건 중 1,500건이 f라 v2의 52–62%가 가려진다. f에서는 범위를 배웠고(94–99%) v2에서는 못 배웠다.
- **H17 통과:** v2-test_iid joint 54.7(cad+ 55.0, −0.3). v2는 컷오프가 있는 사례가 600건 중 100건이고, 정확한 범위를 줘도 +1.2라 범위 오류가 joint에 크게 드러나지 않는다.
- **C10 진단:** f-test의 C10 이후 칸 범위 정확 일치는 98.7, over-cut 0.7이다. 그래서 3.3의 C10 이후 비용(+7.3)은 범위를 잘못 자른 탓이 아니다. 다시 쓴 형식과 답 단계 학습 쪽이다.
- **원인 [측정, 데이터]:** 학습 쌍 1,600개 중 범위 행은 f 1,089개, v2 166개(13%)다. v2의 범위는 더 어렵다. 늦은 기록이 0–8개이고(f는 1–2개), 규칙 판본(issued 날짜)이 들어가고, 빈 목록이 약 22%다(f는 없음). 학습 데이터에는 컷오프가 있는 v2 세계가 400개 있는데 그중 166개만 봤다.
- **수정 `view-cut-bal`:** view-cut과 같은 쌍과 같은 순서에(같은 난수 흐름), 컷오프가 있는 v2 학습 세계 400개마다 범위만 묻는 행을 두 번 더한다(800행, 무게는 view_loss의 범위 행과 같은 1/2). 바뀌는 것은 이 행뿐이다. 학습 단위가 1,600에서 2,400으로 는다.
- **공정성:** 이 수정은 v2 test의 범위 정확도를 보고 정했다. 그래서 채택 여부는 dev로 먼저 판단한다. 채택 기준(사전에 적음): dev v2 범위 정확 일치가 view-cut보다 10점 넘게 오르고, f-test joint가 view-cut(47.7)보다 1점 넘게 떨어지지 않는다. 그러면 view-cut-bal을 최종 방법으로 하고 seed 911·Llama에 쓴다. 아니면 view-cut을 유지하고 H15 기각을 v2 범위의 한계로 적는다.

## 3.5 view-cut-bal 채택 (12/15)과 Llama 기준선

**채택 판정 (3.4에 미리 적은 기준):** dev v2 범위 정확 일치 42.0 → 63.0(+21, 기준 +10 초과), f-test joint 47.7 → 47.3(−0.4, 기준 −1 이내). 둘 다 맞으므로 **view-cut-bal을 최종 방법으로 한다.**

| Qwen3-8B s777 | f IID | f OOD | v2 IID | v2 OOD | E_C00 | E_C01 | E_C10 이전 | E_C11 이전 | E_C10 이후 | E_C11 이후 | 누출 | 적용 비용 | 수정 비용 | I |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cad+ | 44.6 | 31.7 | 55.0 | 33.0 | 61.3 | 64.0 | 36.0 | 66.7 | 30.7 | 59.3 | 28.7 | 30.7 | 2.7 | 27.0 |
| view-cut | 47.7 | 33.3 | 54.7 | 31.3 | 63.3 | 63.3 | 38.0 | 50.7 | 38.0 | 38.7 | 0.7 | 12.7 | 0.0 | 6.7 |
| **view-cut-bal** | **47.3** | **33.6** | **55.3** | 30.9 | 61.7 | 68.3 | 38.7 | 51.3 | 35.3 | 36.0 | 0.7 | 12.7 | 6.7 | 0.0 |

| 범위 정확 일치 | dev v2 | dev f | v2-test_iid | v2 OOD roles·time | f-test | f OOD | IID pooled | OOD pooled |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| view-cut | 42.0 | 96.0 | 63.0 | 52.0, 62.0 | 98.8 | 94.0–99.0 | 93.7 | 94.3 |
| view-cut-bal | 63.0 | 97.7 | 72.0 | 78.0, 76.0 | 97.7 | 95.3–99.3 | 94.0 | 96.1 |

- **H15:** 여전히 기각(IID pooled 94.0 < 95). v2 범위가 63–72%로 남는다. 여기서 더 고치면 test에 맞추는 셈이라 멈춘다. 논문에는 v2 범위 정확도(72–78%)를 한계로 적는다. dev v2에서 under-cut은 52 → 24로 줄고 over-cut은 17 → 20이다.
- **H17:** 통과(v2 IID 55.3, cad+ 55.0).
- **좋아진 점:** C10 이후 오류가 38.0 → 35.3으로 정답 범위를 준 상한(35.3)과 같아지고, I가 0.0이 됐다.
- **지켜볼 점 (seed 911에서 확인):**
  - E_C01 68.3(view-cut 63.3, cad+ 64.0). C00·C01 칸은 300건이라 짝짓지 않은 차이의 표준오차가 약 3.9점이다.
  - v2 OOD 30.9(cad+ 33.0). v2 OOD 다섯 split 중 ops·depth·arity에는 컷오프가 없어 프롬프트가 cad+와 같다. 차이는 학습이 바꾼 것이다.

**Llama-3.1-8B-Instruct s777 기준선 (`results-Llama-3.1-8B-Instruct.md`):**

| | v2 IID | v2 OOD | f IID | f OOD | TCC | 누출 효과 (f IID) | leaked (f) | I |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 1.3 | 0.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 0.0 |
| cad-r17 | 58.5 | 34.0 | 41.3 | 28.8 | 22.7 | 31.3 | 40.7 | 26.0 |
| cad+ | 57.0 | 34.6 | 47.1 | 32.0 | 24.5 | 22.7 | 26.3 | 19.7 |
| dpo | 50.7 | 31.9 | 42.6 | 27.2 | 20.5 | 30.0 | 41.1 | 21.0 |

- Qwen과 같은 모양이다. cad+가 가장 강한 기준선이고 dpo는 cad+보다 낮다. cad+ 뒤에도 누출 효과가 22.7 남는다.
- base는 답 형식을 거의 못 맞춘다(joint 0–1%, Qwen base도 0.5–6%). 그래서 base의 2×2 표는 모든 칸 오류가 98–100%라 상호작용을 말하는 데 쓰지 않는다. 학습한 모델의 표를 쓴다.
- base 외부 진단: ExAnte leak 84.2(Qwen 54.6), Belief-R update 27.2 / 36.6 (direct / cot; Qwen 6.3 / 1.3), ALTER GOD explicit 11.7(Qwen 40.2).

## 3.6 두 번째 seed와 Llama (12/15 저녁)

| run | f IID joint | f OOD 평균 | v2 IID | E_C00 | E_C01 | 누출 | 적용 비용 | 수정 비용 | I |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen cad+-s777 | 44.6 | 31.7 | 55.0 | 61.3 | 64.0 | 28.7 | 30.7 | 2.7 | 27.0 |
| Qwen view-cut-bal-s777 | 47.3 | 33.6 | 55.3 | 61.7 | 68.3 | 0.7 | 12.7 | 6.7 | 0.0 |
| Qwen cad+-s911 | 44.4 | 30.6 | 57.7 | 56.0 | 63.7 | 38.0 | 16.7 | 7.7 | 19.7 |
| **Qwen view-cut-bal-s911** | **49.7** | **35.1** | 56.7 | 59.0 | 64.7 | **1.3** | 18.0 | 5.7 | 4.0 |
| Llama cad+-s777 | 47.1 | 32.0 | 57.0 | 56.0 | 58.3 | 22.7 | 21.3 | 2.3 | 19.7 |
| Llama cad+-s777 + 정답 범위 | 49.8 | | | 56.3 | 59.0 | 0.0 | 36.0 | 2.7 | 15.3 |
| **Llama view-cut-bal-s777** | **49.4** | 31.6 | 56.5 | 55.7 | 61.7 | **−0.7** | −2.7 | 6.0 | −7.7 |
| Llama cad+-s911 | 51.3 | | | 50.7 | 57.3 | 12.7 | 8.7 | 6.7 | 4.0 |

(f OOD 평균은 `scope_cells.py`의 split별 joint 5개 평균. 빈칸은 결과 md가 필요하다.)

- **H16 통과 (Qwen 두 seed):** 같은 stage-1에서 시작한 짝끼리 joint +2.7, +5.3이고 누출은 28.7 → 0.7, 38.0 → 1.3이다. f OOD도 +1.9, +4.5.
- **Llama 재현 (seed 1개):** joint +2.3, 누출 22.7 → −0.7. 정답 범위를 준 상한(49.8)에 거의 닿는다. 다만 f OOD는 31.6으로 cad+(32.0)와 같다. Llama cad+는 seed 간 차이가 크다(47.1 대 51.3)라 seed 911 짝이 있어야 판단한다.
- **H15:** Llama는 통과(IID pooled 95.1, OOD 94.6). Qwen s911은 IID 94.9로 0.1 모자라다(s777 94.0). v2 범위는 Qwen 74–80%, Llama 56–77%다.
- **H17:** Qwen s911 v2 IID 56.7(cad+ 57.7, −1.0, 경계), Llama 56.5(57.0, −0.5).
- **E_C01 (수정만 있고 컷오프 없는 칸):** 세 짝 모두 오른다(+4.3, +1.0, +3.4, 평균 +2.9). 각각은 표준오차(약 3.9) 안이지만 방향이 같다. 컷오프가 없는 칸이라 다시 쓰기가 일어나지 않는다. 학습이 정정을 덜 반영하게 만들었을 가능성이 있어, 세 번째 seed와 cad++ 대조에서 다시 본다. 논문에는 비용으로 적는다.
- **계산량 대조군 `cad++`:** view-cut-bal은 학습 단위 2,400개(300 step), cad+는 1,600개(200 step)다. cad++는 cad+에 쌍 2,400개를 줘 단위와 step을 맞춘다.

## 3.7 프롬프트만 쓰는 비교 (12/15 구현, 연구실 서버의 API 모델과 HPC 학습 모델 공통)

| mode | 범위 | 답 입력 | 가르는 것 |
|---|---|---|---|
| answer | 없음 | 원래 사례 | 기준 |
| recall | 없음 | 원래 사례 + "Stance(컷오프 재진술), Overview(그 시점에 쓸 수 있는 기록) 한 줄씩 쓰고 답" | Asai et al.(EMNLP 2026) SR→QR식 프롬프트 기준선 |
| view | 모델 | 그 시점 사례로 다시 씀(컷오프 줄 유지) | 우리 방법(학습 없이) |
| view-oracle | 정답 | 같음 | 상한 |
| view-list | 모델(view와 같은 응답) | 원래 사례 + "컷오프 뒤 기록: E3, C1 (쓰지 말 것)" | 목록을 아는 것 대 프로그램이 입력을 바꾸는 것 |
| view-list-oracle | 정답 | 같음 | 위와 같음, 범위 오류 없이 |

- view-list는 같은 폴더 구조에서 view의 `scopes.jsonl`을 복사해 쓴다(run.sh가 처리). 그래서 두 조건의 범위 목록이 같고, 차이는 쓰는 방식뿐이다.
- 기대: view-list < view이면 "목록을 알려 주는 것만으로는 누출이 남고, 입력을 바꿔야 한다"는 주장이 선다. 같으면 주장을 "범위를 명시하는 것"으로 좁힌다.
- 코드: `src/sook/lm/evaluate.py` (`RECALL`, `list_note`, `VIEW_MODES`), `experiments/lm/run.sh` api 단계의 `API_MODES`.

## 3.8 TCFT식 비평 학습 기준선 (12/16 구현)
- **근거:** TCFT(Ding et al., NeurIPS 2026 poster)는 답을 모방시키지 않는다. 질의, 컷오프, 후보 답을 주고 그 답이 컷오프에서 허용되는지 판정하고 누출을 짚는 비평을 NLL로 학습시킨다. 원 논문은 teacher 모델이 비평을 만든다.
- **논문 확인 (12/16, arXiv 2605.14636 HTML을 읽기 도구의 요약으로 확인. 인용 전에 표 1과 4.4절을 원문으로 대조한다):**
  - 추론: 학습한 모델이 질의와 컷오프만 받고 바로 답한다. 비평 생성이나 답 수정 단계는 없다. 우리 구현과 같다.
  - 학습 정답은 근거와 판정("Conclusion: right/wrong")을 이어 붙인 비평이고, 기술된 학습은 비평만 쓴다. 그래서 논문에 충실한 행은 `tcft`이고 `tcft-mix`는 우리가 더한 변형이다.
  - 후보는 허용되는 답과 누출된 답을 짝지어 쓴다. 후보의 출처와 질의당 개수는 논문에 없다.
  - 학습 설정: Qwen2.5-7B/14B-Instruct, LoRA rank 16(alpha 32), lr 1e-5, 3 epoch, 최대 길이 1,024. teacher는 GPT-5.4이고 비평 품질 검사는 없다.
  - 데이터: ExAnte의 QA 9,072개와 Wiki 5,268개를 8:1:1로 나눈다.
  - 표 1의 QA 평균 누출: 7B zero-shot 76.75, SFT 35.50, TCFT 0.75. 14B 69.80, 20.75, 5.80. 초록의 감소폭(41.89, 37.79점)은 표 1과 맞지 않으니 표 값을 인용한다.
- **논문과 다른 점 (표 각주에 적는다. 이름은 "TCFT-style"):**

  | | TCFT 논문 | 우리 구현 |
  |---|---|---|
  | 비평 작성 | teacher(GPT-5.4), 품질 검사 없음 | 해석기가 정확히 만듦 |
  | 비평 형식 | 자유 서술 근거 + 판정 | 위반 출력 id 목록 + 판정(JSON) |
  | 시작점 | base 모델 | 답 형식을 배운 stage 1(cad). base는 우리 답 형식을 못 맞춘다(joint 0–1%) |
  | 학습량 | 3 epoch | cad+와 같은 쌍 1,600개, 200 step (공정 비교) |
  | 누출 출처 | 모델 가중치 속 지식 | 입력 안의 기록 |
- **구현 (`src/sook/lm/critique.py`, 조건 `tcft`, `tcft-mix`):**
  - 후보 답: 정답, 또는 컷오프를 무시했을 때의 답(해석기가 모든 기록을 쓴 답). 두 답이 다른 세계에서는 반반으로 고른다.
  - 비평 정답: `{"violations": ["R2", "D1"], "verdict": "inadmissible"}`. 컷오프 뒤 기록을 써야만 나오는 출력의 id와 판정이다. teacher 없이 해석기로 정확히 만든다.
  - `tcft`는 비평만 학습한다. `tcft-mix`는 답 NLL과 비평을 각각 1/2로 학습한다. 둘 다 cad+와 같은 쌍 1,600개를 같은 순서로 쓴다(200 step).
  - seed 777의 학습 쌍 기준: 세계 3,200개 중 컷오프가 있는 것 1,255개, 컷오프를 무시하면 답이 달라지는 것 1,102개다. 그래서 비평 행의 약 17%가 위반이다(컷오프가 있는 세계에서는 약 44%).
- **읽는 법:** tcft-mix가 누출을 줄이면 "판정 감독만으로도 된다"는 뜻이고, 우리 방법의 이점은 입력 다시 쓰기의 추가분으로 좁혀 쓴다. 줄이지 못하면 CFR과 같은 방향이다(판정할 줄 알아도 답에 반영하지 않음).

## 3.9 TEMPO식 누출 판정을 Claude로 재현 (12/16, `scripts/tempo_judge.py`)
- **목적:** TEMPO(Zhang and Stadie, NeurIPS 2026)는 모델이 근거마다 단 source_date를 LLM 판정기(Gemini 3 Flash)가 검사하고 고친 뒤, 날짜가 컷오프 뒤인 주장을 누출로 센다(식 11, OLR은 식 12). 날짜 없는 주장은 누출이 아니다(App. B.1). 이 측정이 얼마나 믿을 만한지 정답을 아는 시험 세트에서 잰다.
- **판정 프롬프트:** 원 논문 프롬프트는 공개되지 않았다(코드 저장소를 찾지 못함). 논문 서술(App. B.1, App. I.1)대로 썼다: 법령 개정은 공포일, 판결은 선고일, 사건은 일어난 날이 source_date이고, 그럴듯하지 않으면 고친 날짜를 낸다.
- **시험 세트:** SOOK-Case에서 사람이 확인한 판결 12건으로 만든 백테스트 사례 12개, 주장 76개. 컷오프 K는 어떤 개정의 공포일과 시행일 사이다. 정답(처음 공개된 날)은 법령 이력의 공포일, 판결 선고일, 확인된 사건일로 정확하다.
  - 일부러 넣은 오류: 개정에 시행일을 단 주장(공포는 K 전이라 누출 아님, 12개), 판결 주문에 사건일을 단 주장(선고는 K 뒤라 누출, 12개), 날짜 없는 판결 요지(누출, 12개).
  - 나머지는 날짜가 맞는 주장 40개(개정, 사건, 원심 선고).
  - 주장 목록은 실제 모델 출력이 아니라 오류 유형을 넣어 만든 것이다.
- **판정기:** Claude Haiku와 Sonnet. 하위 에이전트로 프롬프트 파일만 보고, 웹과 다른 파일 없이 각 1회 판정했다(정답을 모름).

| 판정 | OLR (참값 42.8%) | 맞은 판정 | 놓친 누출 | 잘못된 경보 | 시행일 단 개정 | 사건일 단 주문 | 날짜 없는 요지 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 판정 없음 | 26.9% | 40/76 | 24 | 12 | 0/12 | 0/12 | 0/12 |
| Haiku (논문 규칙) | 24.1% | 42/76 | 24 | 10 | 2/12 | 0/12 | 0/12 |
| Sonnet (논문 규칙) | 17.3% | 49/76 | 23 | 4 | 8/12 | 1/12 | 0/12 |
| Haiku + 날짜 없이 기각하면 누출 | 40.0% | 54/76 | 12 | 10 | 2/12 | 12/12 | 0/12 |
| Sonnet + 날짜 없이 기각하면 누출 | 31.8% | 60/76 | 12 | 4 | 8/12 | 12/12 | 0/12 |

(날짜가 맞는 주장 40개는 모든 행에서 맞았다.)

- **알아보지만 고치지 못한다:** 사건일을 단 판결 주문 12개를 두 판정기 모두 12개 전부 "그럴듯하지 않다"고 했다. 그러나 고친 날짜는 Haiku 0개, Sonnet 1개만 냈다. 식 11은 고친 날짜가 없으면 단 날짜를 그대로 쓰므로, 누출은 거의 다 놓쳤다.
- **날짜 없는 주장은 규칙상 빠진다:** 12개 모두 누출인데 OLR에 들어가지 않는다. 판정기도 날짜를 추정하지 못했다.
- **판정을 붙이면 누출을 더 낮게 잰다:** 교정이 한 방향으로만 작동한다. 시행일을 단 개정(잘못된 경보)은 지우지만(Sonnet 8/12), 숨은 누출은 되살리지 못한다. 그래서 OLR이 참값 42.8%에서 판정 없음 26.9%, Haiku 24.1%, Sonnet 17.3%로 오히려 멀어진다.
- **교정 날짜의 근거:** Sonnet이 낸 교정 10개 중 5개, Haiku의 2개 중 2개는 같은 목록 안 다른 주장의 날짜를 그대로 빌려 왔다. 정확히 맞힌 것은 Sonnet 3개뿐이다.
- **판정기마다 다르다:** OLR이 Haiku 24.1%, Sonnet 17.3%다. 논문도 외부 판정기 의존을 한계로 적는다.
- **보수 규칙(우리가 더한 것):** "날짜 없이 기각하면 누출"로 세면 사건일을 단 주문은 모두 잡지만, 날짜 없는 주장은 여전히 놓친다.
- **논문에서 쓰는 법:** 주장 단위 판정 지표는 모델이 날짜를 숨기거나 잘못 달면 누출을 낮게 잰다. 우리 누출 효과(E11 − E10)는 정답이 같은 두 칸의 행동 차이라 이 문제를 피한다. 부록 또는 Discussion에 넣는다. TEMPO의 실제 출력에서 이런 오류가 얼마나 나오는지는 모르므로, "TEMPO의 OLR이 낮게 나왔다"고 쓰지 않고 "이 지표는 구조적으로 낮게 재는 방향으로 치우칠 수 있다"까지만 쓴다.
- **한계:** 76개, 한국 법령 한 영역, 판정 1회씩. Gemini Flash와는 비교하지 않았다.
- **재실행:** `python3 scripts/tempo_judge.py build --data <sample.jsonl이 있는 곳> --review <review.csv>`, API 판정은 연구실 서버에서 `judge --model <id>`, 채점은 `score <replies...>`. 이번 판정 응답은 `data/processed/tempo_judge/replies-claude-*.json`.

## 4. 실행 (HPC)
```sh
git pull
PYTHONPATH=$PWD/src:$PWD ./.venv-lm/bin/python -m unittest tests.test_view tests.test_lm -k view   # 1분
# H14: 학습 없이, 기존 cad+ adapter로 (약 30–40분)
PYTHONPATH=$PWD/src:$PWD ./.venv-bench/bin/python -m sook.lm.evaluate --adapter experiments/runs/lm-Qwen3-8B/cad+-s777/adapter \
    --mode view-oracle --output experiments/runs/lm-Qwen3-8B/eval/cad+-s777-oracleview
# H14가 통과하면: 학습과 평가 (학습 약 1.5–2시간, 평가 약 40분)
STAGES="train eval report" CONDS="view-cut" SFT0=no sh experiments/lm/run.sh   # H14 결과로 view-cut 선택
```
- view의 평가 폴더에는 범위 답(`scopes.jsonl`)과 다시 쓴 사례에 대한 답(`replies.jsonl`)이 따로 저장된다. 결과표에 "Scope, then answer" 절이 붙는다.
- seed 911과 view-oracle 대조(같은 adapter의 view 대 view-oracle)는 seed 777 결과를 본 뒤 정한다.

### 4.1 seed 777 다음 (12/15, H15 기각으로 4.2로 대체)
```sh
git pull
# H15·H17 판정과 C10 진단 (CPU, 1분)
python3 scripts/scope_cells.py experiments/runs/lm-Qwen3-8B/eval/view-cut-s777
# 통과하면 (IID pooled 정확 일치 ≥95%, OOD pooled ≥90%, v2-test_iid joint ≥54.0): GPU 하나로 차례로
STAGES="train eval report" SEEDS=911 CONDS="view-cut" SFT0=no sh experiments/lm/run.sh && \
MODEL=meta-llama/Llama-3.1-8B-Instruct STAGES="diag factorial train eval report" CONDS="cad+ dpo view-cut" SFT0=no \
    sh experiments/lm/run.sh && \
PYTHONPATH=$PWD/src:$PWD ./.venv-bench/bin/python -m sook.lm.evaluate --model meta-llama/Llama-3.1-8B-Instruct \
    --adapter experiments/runs/lm-Llama-3.1-8B-Instruct/cad+-s777/adapter --mode view-oracle --keep-cutoff \
    --output experiments/runs/lm-Llama-3.1-8B-Instruct/eval/cad+-s777-oracleview-cut
```
- Qwen seed 911은 기존 `cad-r*-s911`에서 시작하고, 비교 대상 cad+-s911(44.4 / 30.6)은 이미 있다.
- Llama는 seed 777만 먼저 돌린다. 범위 단계가 Llama에서도 학습되는지 본 뒤 seed 911(cad+, view-cut)을 붙인다(docs/40 1.2: cad+·최종 방법 2 seed, 나머지 1).
- Llama는 gated 모델이라 HPC에 Hugging Face 토큰과 접근 승인이 있어야 한다.

### 4.2 view-cut-bal과 recipe와 무관한 Llama 기준선 (12/15 밤)
```sh
git pull
STAGES="train eval report" CONDS="view-cut-bal" SFT0=no sh experiments/lm/run.sh && \
for r in view-cut-s777 view-cut-bal-s777; do \
    PYTHONPATH=$PWD/src:$PWD ./.venv-bench/bin/python -m sook.lm.evaluate --adapter experiments/runs/lm-Qwen3-8B/$r/adapter \
        --splits dev --output experiments/runs/lm-Qwen3-8B/eval-dev/$r; done && \
MODEL=meta-llama/Llama-3.1-8B-Instruct STAGES="diag factorial train eval report" CONDS="cad+ dpo" SFT0=no \
    sh experiments/lm/run.sh
# 아침에 (CPU)
python3 scripts/scope_cells.py experiments/runs/lm-Qwen3-8B/eval-dev/view-cut-s777 \
    experiments/runs/lm-Qwen3-8B/eval-dev/view-cut-bal-s777 experiments/runs/lm-Qwen3-8B/eval/view-cut-bal-s777
python3 scripts/factorial_cells.py experiments/runs/lm-Qwen3-8B/eval/cad+-s777 \
    experiments/runs/lm-Qwen3-8B/eval/view-cut-s777 experiments/runs/lm-Qwen3-8B/eval/view-cut-bal-s777
```
- dev 평가는 `eval-dev/`에 둔다. 결과표(`eval/*`)에 섞이지 않는다.
- Llama의 cad, cad+, dpo는 범위 학습 방식과 무관하므로 먼저 돌린다. seed 911과 Llama의 view 조건은 3.4의 채택 판정 뒤에 돌린다.

### 4.3 view-cut-bal로 seed 911과 Llama (12/15)
```sh
git pull
STAGES="train eval report" SEEDS=911 CONDS="view-cut-bal" SFT0=no sh experiments/lm/run.sh && \
MODEL=meta-llama/Llama-3.1-8B-Instruct STAGES="train eval" CONDS="view-cut-bal" SFT0=no sh experiments/lm/run.sh && \
PYTHONPATH=$PWD/src:$PWD ./.venv-bench/bin/python -m sook.lm.evaluate --model meta-llama/Llama-3.1-8B-Instruct \
    --adapter experiments/runs/lm-Llama-3.1-8B-Instruct/cad+-s777/adapter --mode view-oracle --keep-cutoff \
    --output experiments/runs/lm-Llama-3.1-8B-Instruct/eval/cad+-s777-oracleview-cut && \
MODEL=meta-llama/Llama-3.1-8B-Instruct STAGES="train eval report" SEEDS=911 CONDS="cad+" SFT0=no sh experiments/lm/run.sh
# 끝나면 (CPU)
python3 scripts/factorial_cells.py experiments/runs/lm-Qwen3-8B/eval/cad+-s911 experiments/runs/lm-Qwen3-8B/eval/view-cut-bal-s911
L=experiments/runs/lm-Llama-3.1-8B-Instruct/eval
python3 scripts/factorial_cells.py $L/cad+-s777 $L/cad+-s777-oracleview-cut $L/view-cut-bal-s777
python3 scripts/scope_cells.py experiments/runs/lm-Qwen3-8B/eval/view-cut-bal-s911 $L/view-cut-bal-s777
```
- Llama의 seed 911 view-cut-bal은 Llama seed 777의 범위 정확도를 본 뒤 붙인다. cad+-s911은 방법과 무관하므로 먼저 돌린다.
- 결과 md는 HPC에서 커밋한다(로컬에 추적되지 않은 같은 이름 파일이 있으면 `git pull`이 멈추므로 여기서는 커밋하지 않는다).

### 4.4 4.3 체인 완료 뒤 (12/15 저녁)
- W&B: lm/view-cut-bal/s911(Qwen), lm/view-cut-bal/s777(Llama, 300 step, 50분, 마지막 train/scope 0.002), Llama lm/cad·cad+/s911이 모두 finished. 평가 숫자는 W&B에 없고 HPC 결과 md에 있다.
- 판정용 (CPU):
```sh
python3 scripts/factorial_cells.py experiments/runs/lm-Qwen3-8B/eval/cad+-s911 experiments/runs/lm-Qwen3-8B/eval/view-cut-bal-s911
L=experiments/runs/lm-Llama-3.1-8B-Instruct/eval
python3 scripts/factorial_cells.py $L/cad+-s777 $L/cad+-s777-oracleview-cut $L/view-cut-bal-s777 $L/cad+-s911
python3 scripts/scope_cells.py experiments/runs/lm-Qwen3-8B/eval/view-cut-bal-s911 $L/view-cut-bal-s777
```
- 다음 GPU (방법이 정해졌으므로 판정과 무관하게 필요한 것): Llama view-cut-bal s911(docs/40 1.2의 2 seed), Qwen 세 번째 seed 123(cad, cad+, view-cut-bal).
```sh
MODEL=meta-llama/Llama-3.1-8B-Instruct STAGES="train eval report" SEEDS=911 CONDS="view-cut-bal" SFT0=no sh experiments/lm/run.sh && \
STAGES="train eval report" SEEDS=123 CONDS="cad+ view-cut-bal" SFT0=no sh experiments/lm/run.sh
```
- W&B 점검: 12/17 09:00–10:30 KST. 이 시간에 학습을 시작하면 `WANDB_MODE=offline`으로 돌리고 나중에 `wandb sync`한다.

### 4.5 오늘 밤 (12/15)
```sh
git pull
MODEL=meta-llama/Llama-3.1-8B-Instruct STAGES="train eval report" SEEDS=911 CONDS="view-cut-bal" SFT0=no sh experiments/lm/run.sh && \
STAGES="train eval report" SEEDS="777 911" CONDS="cad++" SFT0=no sh experiments/lm/run.sh && \
STAGES="train eval report" SEEDS=123 CONDS="cad+ view-cut-bal" SFT0=no sh experiments/lm/run.sh
```
- 순서: Llama 짝 완성(약 1.5시간) → Qwen cad++ 두 seed(약 4–5시간) → Qwen seed 123(약 6시간). 합쳐 약 12시간(추정).

### 4.6 연구실 서버 실험 (12/15 제안, 순서대로)
공통: `cd ~/sumin/sook && git pull`, 셸에서만 `export OPENROUTER_API_KEY=...`, 앞에 `PY_EVAL=$(command -v python3) WANDB_MODE=disabled OPENROUTER_WORKERS=4`를 붙인다. 키의 일일 한도($10, 12/14에 걸림)를 먼저 올린다.

| # | 실험 | 모델 | 들어갈 곳 |
|---|---|---|---|
| L1 | 학습 안 한 API 모델, 12 split + 외부 진단 | 3–4개(계열별 1개, reasoning 끔) | 본문: 누출이 학습 모델만의 현상인가 |
| L2 | 프롬프트 비교 5종(3.7), f-test + v2-test_iid | L1 중 2개(닫힌 1, 열린 1) | 본문: 방법 절 ablation |
| L3 | reasoning 켬 대 끔, f-test answer·view-oracle | reasoning을 끌 수 있는 모델 1개 | 부록: thinking이 누출을 없애는가 |
| L4 | SOOK-Case v2 재추출 140행 | Gemini Pro급 1개 | 부록 파일럿 확대 여부 |

```sh
python3 scripts/api_cost.py --find gpt claude deepseek qwen llama gemini        # id·가격·reasoning 확인
python3 scripts/api_cost.py --model <id> ... --out-tokens 150                    # L1 비용 추정
# L1 (reasoning을 끌 수 있는 모델)
STAGES=api API_MODELS="<id> <id>" API_EXTRA='{"reasoning": {"enabled": false}}' sh experiments/lm/run.sh
# L1 (reasoning을 끌 수 없는 모델: 가장 낮은 effort로 따로)
STAGES=api API_MODELS="<id>" API_TAG=low API_EXTRA='{"reasoning": {"effort": "low"}}' API_MAX_NEW_TOKENS=4096 sh experiments/lm/run.sh
# L2
STAGES=api API_MAIN=no API_MODELS="<id> <id>" API_EXTRA='{"reasoning": {"enabled": false}}' \
    API_MODES="recall view view-oracle view-list view-list-oracle" sh experiments/lm/run.sh
# L3
STAGES=api API_MAIN=no API_MODELS="<id>" API_TAG=reasoning API_EXTRA='{"reasoning": {"enabled": true}}' \
    API_MAX_NEW_TOKENS=8192 API_MODES="answer view-oracle" API_MODE_SPLITS=f-test sh experiments/lm/run.sh
```
- 결과는 `experiments/runs/api-lm/<모델>[-tag][-mode]/`에 쌓인다. 집계 파일만 HPC로 옮겨 `report`에 넣는다(docs/40 7.3).
- 2026-12 OpenRouter 목록(일부만 읽음): 최상위 모델 다수가 reasoning 필수다. 그래서 "reasoning 끔"은 끌 수 있는 모델에서만 지키고, 필수인 모델은 effort low로 따로 표시한다.
- HPC에서도 같은 비교를 학습 모델에 돌린다(cad+, view-cut-bal에 `--mode view-list` 등). 그래야 ablation 표가 학습 전후로 이어진다.

### 4.7 HPC 대기열 (12/16, GPU 학습 우선)
W&B 확인(12/16 00:35): 4.4 체인이 끝났다(Llama view-cut-bal s911, Qwen seed 123의 cad·cad+·view-cut-bal). **cad++는 아직 돌지 않았다.**

| 순서 | 종류 | 내용 | 시간(추정) |
|---|---|---|---|
| H0 | 테스트 | 새 조건(cad++, tcft, tcft-mix) 학습 경로 | 2분 |
| H1 | 학습 | Qwen cad++ seed 777·911·123 (계산량 대조군) | 2.7h |
| H2 | 학습 | Qwen tcft-mix, tcft seed 777 (발표된 학습 방법 기준선) | 1.9h |
| H3 | 학습 | Llama cad++, tcft-mix seed 777 | 1.8h |
| H4 | 평가 | `ablate`: view-cut-bal에 answer·recall·view-list·view-list-oracle·view-oracle, cad+에 recall·view-list-oracle·view-oracle (f-test, v2-test_iid) | 2.5h |
| H5 | 평가 | `diagrun`: ExAnte, Belief-R, ALTER를 학습 모델에 (cad+, dpo, tcft-mix, view-cut-bal) | 1.2h |
| H6 | 평가 | `fresh`: 새 f-test(seed 2027)에서 최종 점수. **방법을 고정한 뒤 한 번만** | 5h |

```sh
cd ~/sumin_data/sook && git pull
PYTHONPATH=$PWD/src:$PWD ./.venv-lm/bin/python -m unittest tests.test_view tests.test_lm -k view      # H0
L=meta-llama/Llama-3.1-8B-Instruct
STAGES="train eval" SEEDS="777 911 123" CONDS="cad++" SFT0=no sh experiments/lm/run.sh && \
STAGES="train eval" SEEDS=777 CONDS="tcft-mix tcft" SFT0=no sh experiments/lm/run.sh && \
MODEL=$L STAGES="train eval" SEEDS=777 CONDS="cad++ tcft-mix" SFT0=no sh experiments/lm/run.sh && \
STAGES=ablate ABL_RUNS="view-cut-bal-s777 view-cut-bal-s911 view-cut-bal-s123" \
    ABL_MODES="answer recall view-list view-list-oracle view-oracle" sh experiments/lm/run.sh && \
STAGES=ablate ABL_RUNS="cad+-s777 cad+-s911 cad+-s123" ABL_MODES="recall view-list-oracle view-oracle" sh experiments/lm/run.sh && \
MODEL=$L STAGES=ablate ABL_RUNS="view-cut-bal-s777 view-cut-bal-s911" \
    ABL_MODES="answer recall view-list view-list-oracle view-oracle" sh experiments/lm/run.sh && \
MODEL=$L STAGES=ablate ABL_RUNS="cad+-s777 cad+-s911" ABL_MODES="recall view-list-oracle view-oracle" sh experiments/lm/run.sh && \
STAGES="diagrun report" DIAG_RUNS="cad+-s777 dpo-s777 tcft-mix-s777 view-cut-bal-s777" sh experiments/lm/run.sh && \
MODEL=$L STAGES="diagrun report" DIAG_RUNS="cad+-s777 dpo-s777 tcft-mix-s777 view-cut-bal-s777" sh experiments/lm/run.sh
```
- 결과: 학습 조건은 `eval/<run>`, ablation은 `eval/<run>-<mode>`, 외부 진단은 `runs/diag-<모델>-<run>`에 쌓이고 결과 md에 함께 나온다.
- view-list는 같은 adapter의 view 평가에서 나온 범위 응답(`scopes.jsonl`)을 복사해 쓴다.
- **H6 (방법 고정 뒤에):**
```sh
STAGES="fresh report" FRESH_RUNS="base cad+-s777 cad+-s911 cad+-s123 cad++-s777 cad++-s911 cad++-s123 dpo-s777 grpo-s777 \
    tcft-s777 tcft-mix-s777 view-cut-s777 view-cut-bal-s777 view-cut-bal-s911 view-cut-bal-s123" sh experiments/lm/run.sh
python3 scripts/scope_cells.py --factorial data/processed/jtd-factorial-s2027 experiments/runs/lm-Qwen3-8B/eval-fresh/view-cut-bal-s*
```
- **새 f-test 해시 기준 (12/16, 이 작업공간에서 생성):** `fresh files` 줄이 f-test `0ca965ce526f`, ood_depth `2193d3af7751`, ood_ops `20eeb46d7864`, ood_roles `95f38cfd9d95`, ood_time `8e67e5a14f0b`, ood_arity `d6388b767e69`로 나와야 한다. 기존 factorial 전체(7,200 사례)와 입력이 같은 사례는 0건이다.
- 연구실 서버에서 새 f-test를 API 모델로 평가할 때: `STAGES=fresh FRESH_RUNS=""`로 데이터를 만들고 해시를 대조한 뒤, `STAGES=api API_MAIN=no API_TAG=fresh API_DATA=data/processed/lm-fresh-s2027 API_FACTORIAL=data/processed/jtd-factorial-s2027 API_MODES="answer view view-oracle" API_MODE_SPLITS="f-test f-test_ood_depth f-test_ood_ops f-test_ood_roles f-test_ood_time f-test_ood_arity"`.
