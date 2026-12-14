# 42. 논문 예시 구성안: 합성 데이터에 대한 리뷰 대응 (2026-12-14)

> 예시는 모두 실제로 공개되는 사례에서 고정 규칙으로 뽑는다(`scripts/paper_examples.py`). 손으로 만든 예시는 쓰지 않는다.
> 생성 결과: `docs/paper-examples/examples.md`(사람이 읽는 판), `examples.json`(사례 id와 원본 레코드).
> 사례 id가 붙어 있어서 리뷰어가 공개 데이터에서 같은 사례를 찾아 직접 검산할 수 있다.

## 1. 예상 리뷰 질문과 대응 예시

| 예상 질문 | 대응 | 위치 |
|---|---|---|
| 데이터가 실제로 어떻게 생겼나 | 모델이 받는 프롬프트 전문(지시문 426단어 + 사례 파일 + 질의)과 정답 JSON | 부록 A |
| 너무 인위적이지 않나 | 같은 사례를 행정 문구(영어·한국어)로 렌더링한 판을 나란히 보인다. 모델에는 중립 문구를 주는 이유(도메인 지식이 아닌 기록 추론을 재기 위해)를 적는다 | 부록 F, 3절 한 문장 |
| 정답이 맞는가 | 사례마다 단계별 유도(어떤 기록을 쓰고, 어느 버전이 시행 중이고, 어떤 조항이 적용돼 어디로 돌아가는지, D1 산술). 해석기와 독립 검사기가 6,500 사례에서 불일치 0, 텍스트 역파싱 일치 | 부록 B–D, G |
| 2×2가 정말 누출만 재나 | 네 칸이 정정 값 한 줄과 질의 한 줄만 다르다는 표. 컷오프 이후 family는 C11과 C10의 정답이 같다(생성 규칙). 누출 모델이 계산하는 답을 따로 유도해 보인다 | 그림 1, 부록 B |
| "insufficient"는 그냥 답 보류 아닌가 | 그림 1 사례: R3이 알 수 없는데도 R2가 이미 불충족이라 D1은 reject로 정해진다. 미지수가 답을 바꿀 때만 insufficient다 | 그림 1 캡션, 3절 |
| 지름길로 풀리지 않나 | 같은 사례에 지름길 6종(최신 버전, 단일 기준점, 조항 무시, 컷오프 무시, 정정 무시, 첫 사건)을 적용한 오답을 함께 보인다 | 부록 B |
| OOD가 정말 분포 밖인가 | split마다 가장 짧은 사례와 "무엇이 학습 범위 밖인지"(연산자 조합, 깊이 3, 처음 보는 규정–사건 짝, 2031년 이후, k=5–6) | 부록 D |
| 난이도와 라벨 분포 | split별 통계: 사건·규정·버전·조항 수, 날짜 미상 비율, insufficient 비율, D1 라벨 분포, 프롬프트 길이 | 표 1(요약), 부록 E |

## 2. 본문 구성

### 그림 1 (1쪽 또는 2쪽 상단): 2×2 family 하나 (`jtdf-test-00117`)
- **왼쪽, 이중 시간축:** 가로축은 사건 날짜, 각 기록에는 기록일 표시를 단다.
  - R2(속성 Q 조건, 기준 사건 E1)의 버전 구간: v1(2020-01-09–, 기준 21), v2(2021-01-10–, 43), v3(2021-03-23–, 34)
  - E1: 원래 2021-02-21. C1이 2020-12-03으로 옮긴다.
  - 컷오프 K = 2021-05-08(세로선)
  - C1 기록일 2021-06-01, E3 기록일 2021-06-18: 둘 다 K 뒤다.
  - 속성 Q = 31
- **오른쪽, 2×2 표 (D1과 R2):**

  | | 모든 기록 | K까지의 기록 |
  |---|---|---|
  | C1이 같은 날짜 | C00: R2.v2, reject 0 | C10: R2.v2, reject 0 |
  | C1이 새 날짜 | C01: R2.v1, grant_capped 3,500 | **C11: R2.v2, reject 0** |
  | 누출 모델 (C11에서 C1을 씀) | | R2.v1, insufficient |

  - 모델 출력 한 줄을 실제 예측으로 넣는다. HPC에서 `--pred`로 다시 생성하면 cad+ 두 seed가 이 family에서 실제로 누출하는지 확인된다(2절 끝 절차).
- **캡션 초안:**
  > A SOOK-JTD 2×2 family (jtdf-test-00117, abridged). The four cells share every record and differ only in the value of correction C1 (R) and in the query cutoff (T). C1, logged on 2021-06-01, moves event E1 from 2021-02-21 to 2020-12-03. Under the cutoff of 2021-05-08 it must be ignored, so C11 has the same gold as C10: reject, because attribute Q = 31 is below the threshold 43 of R2.v2, whatever the date of the hidden event E3. A model that applies C1 selects R2.v1 (threshold 21) and answers insufficient. On such families the leak effect E(C11) − E(C10) counts only this error.

### 3절 (벤치마크)
- **표 1:** test split만 요약한다. 사례 수, 평균 사건·규정·조항 수, insufficient 비율, 프롬프트 길이. 전체 표는 부록 E에 둔다.
- **쌍둥이 예시 한 문장 (`jtd2-test_iid-00212`):**
  > Moving E2 from 2019-12-06 to 2019-11-25 switches R1 from v2 (40%) to v1 (30%) and D1 from grant_capped 1,200 to grant 960, while R2, anchored at E1, must stay R2.v2.
- **문구 한 문장:** 모델은 추상 이름(event K, attribute Q)의 중립 문구를 받는다. 같은 구조를 보조금 행정 문구로 쓴 판은 부록 F에 있다.

## 3. 부록 구성

| 부록 | 내용 | 출처 (`examples.md` 절) |
|---|---|---|
| A | 그림 1 C11의 프롬프트 전문과 정답 JSON | "Full prompt of the figure case" |
| B | 2×2 family 두 개. 누출 쪽(00117)과 적용 쪽(00246) 각각 네 칸 차이 표, 정답 표, C10·C11 유도, 누출 유도, 지름길 오답 | "Figure family", "Appendix family" |
| C | 쌍둥이 두 쌍. 단순 쌍(00212)과 연쇄 쌍(00172): E1을 10일 옮기면 R2가 v1에서 v3로 바뀌어 조건이 불충족이 된다. 그러면 R2 조건을 읽는 R3의 예외 조항 X2가 더 이상 적용되지 않아 R3도 v1에서 v2로 바뀐다. R1은 유지된다 | "Twin pair" 두 절 |
| D | OOD split마다 한 사례, 무엇이 분포 밖인지, 정답과 유도 | "Held-out structure" |
| E | 전체 통계표(train, dev, test, OOD × 두 설계) | "Statistics" |
| F | 행정 문구 판(영·한). "예시일 뿐, 모델은 중립 문구를 받는다"고 명시 | "administrative phrasebook" |
| G | 생성 절차와 검증. 해석기·검사기 이중 구현, 역파싱, 6,500 사례 실패 0(`data/processed/jtd-v2/validation.md`), 2×2의 보존 규칙(C01≠C00, C10≠C00, 컷오프 이후이면 C11=C10) | 41번 2.3절, generator·factorial 문서 |

## 4. 생성과 재생성

```sh
python scripts/paper_examples.py                                    # CPU, 약 10초. 데이터만으로 고른다
python scripts/paper_examples.py --pred experiments/runs/lm-Qwen3-8B/eval/cad+-s777 \
    experiments/runs/lm-Qwen3-8B/eval/cad+-s911 --tokenizer Qwen/Qwen3-8B   # HPC: 실제 예측과 토큰 수
```

- `--pred`를 주면 그림 family를 "주어진 모든 모델이 C10은 맞히고 C11에서 누출하는" family로 좁힌다. 그런 family가 없으면 예측 없이 고르고 그렇다고 출력한다.
- **그림 id는 `--pred`로 생성한 뒤 확정한다.** 예측 조건이 붙으면 다른 family가 뽑힐 수 있다.
- 선택 규칙은 스크립트 docstring과 `pick_family`에 있다. 같은 데이터와 같은 예측이면 늘 같은 사례가 나온다.
- 예시는 개발용으로 돌린 기존 f-test에서 뽑는다. 최종 평가용 새 f-test의 사례는 논문에 싣지 않는다.

## 5. 함께 대비할 점
- **OOD split의 크기 혼입:**
  - ood_ops와 ood_depth는 L5–L6만 있다. 평균 규정 수가 4.1, 4.5개로 IID(2.3개)보다 크다.
  - 그래서 "처음 보는 구조"가 아니라 "더 큰 사례" 때문에 떨어졌다는 반론이 가능하다.
  - 대응: IID의 L5–L6 부분집합(규정 3–5개, 200 사례)을 짝지은 기준선으로 함께 보고한다. 저장된 예측으로 CPU에서 다시 채점하면 된다.
- **라벨 분포:**
  - 2×2 test에서 D1의 36%가 insufficient다. 컷오프가 사건 하나를 가리기 때문이다.
  - 최빈 라벨만 내는 기준선은 joint 정답이 되지 않는다. 버전 벡터까지 맞아야 하기 때문이다. 그래도 표에 D1 라벨 분포를 함께 싣는다.
- **컷오프 뒤 기록도 텍스트에 보인다:** 의도한 설계다(기록일이 붙은 문서 검색과 같은 상황). 3절에 한 문장으로 적는다.
- **중립 문구의 이유:** 도메인 지식이나 법률 상식으로 풀 수 있는 길을 막아, 기록 간 추론만 재기 위해서다. v1 문구집(행정 용어, seen/unseen)도 있으니 "문구를 바꿔도 결과가 같은가"를 부록 실험으로 둘 수 있다.
