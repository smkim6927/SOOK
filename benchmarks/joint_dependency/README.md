# SOOK-JTD: Joint Temporal Dependency 벤치마크

여러 사건의 날짜와 여러 규정의 버전을 **함께** 따져야 어느 버전이 적용되고 결정이 무엇인지 정해지는 사례를 합성한다. 나중에 들어온 정정이 어떤 결정을 바꾸는지도 묻는다. 평가는 완전히 결정적이다. LLM judge나 사람 평가 없이, 모든 gold는 기호 해석기(`resolver.py`)가 만들고 별도 구현의 검사기(`checker.py`)가 다시 유도한다. 둘이 다르면 생성이 멈춘다.

```sh
python scripts/build_jtd.py                      # data/processed/jtd/ (gitignore 대상), 약 20초
python scripts/validate_jtd.py                    # 독립 검증, 실패 0이어야 본 실험 진행 (약 20초)
python -m baselines.jtd_baselines --data data/processed/jtd --splits test_iid test_heldout
PYTHONPATH=.:src python -m unittest tests.test_joint_dependency
```

## 릴리스

| 릴리스 | 폴더 | 내용 |
|---|---|---|
| v1.0 | ctd-eval `f24b34a`의 `build_jtd.py` | 처음 공개한 판(차수 통제 전) |
| v1.1 | `data/processed/jtd` (`build_jtd.py`) | 차수 통제(아래 interaction order 통제). 이후 변경에도 바이트 단위로 같다(`tests/test_jtd_v2.py` 골든 해시) |
| v2.0 | `data/processed/jtd-v2` (`build_jtd.py --release 2`) | 도메인 독립 논리 계열: 연산자 any / at_least / none, neutral 문구집, 연산자×상태 균형, 방해 사건 분리, OOD split(연산자 조합·깊이 3·역할·2031년 이후·arity 5–6), calibration split. 설명: `logic.py`, `docs/ctd_model.md` |

v2 규칙 기준선(joint EM %, seed 911, 원본+반사실):

| 기준선 | test_iid | ood_ops | ood_depth | ood_roles | ood_time | ood_arity |
|---|---|---|---|---|---|---|
| 최신 버전 | 25.0 | 0.7 | 0.0 | 25.3 | 26.0 | 8.7 |
| 단일 기준점 | 40.8 | 5.3 | 4.3 | 42.7 | 39.3 | 24.7 |
| 규칙별 독립 | 63.5 | 18.0 | 14.7 | 64.3 | 64.0 | 34.0 |
| 관측 시점 무시 | 95.2 | 100 | 100 | 95.7 | 95.3 | 100 |
| 정정 무시 | 83.8 | 54.0 | 53.0 | 83.3 | 84.0 | 68.7 |
| 첫 사건만 확인 | 94.2 | 72.7 | 91.7 | 96.0 | 97.7 | 61.3 |

v2 검증: 6,500사례 실패 0. 상태가 정의된 사례의 상호작용 차수 d는 조항 크기 m과 같고, k(arity)는 m보다 크거나 같다(`validation.md`의 "Arity k against interaction degree d").

## 사례 구성

보조금 사건 하나가 사례 하나다(`case["input"]`).

- **사건**: 신청·승인·협약 체결·집행·위반행위·정산·제재 처분과 방해 사건 13종. 각 사건에는 발생일(`date`, 없으면 `null`)과 기록일(`recorded`)이 있다.
- **규정**: `gate`(사실값 ≥ 기준), `rate`(보조율 %), `cap`(지원 한도), `penalty`(환수율 %). 규정마다 버전 2–5개가 있고, 버전에는 공포일(=기록일), 시행일, 값, 선택적 조항이 있다. 시행 종료일은 다음 버전의 시행일이며 저장하지 않고 gold의 `intervals`에 기준일 기준으로 준다. 저장하면 기준일 이전 질문에 아직 공포되지 않은 후속 버전이 새어 나가기 때문이다.
- **기준 정책(anchor)**: 규정마다 버전을 고르는 사건이 다르다(R1은 신청일, R2는 승인일, R3는 협약일 등). 한 사례 안에서 규정들이 서로 다른 사건에 묶이는 것이 핵심 결합 의존성이다.
- **조항**: 버전에 붙는 `transitional`(나열된 사건이 모두 이 버전 시행일 전이면 직전 버전, 경과조치), `exemption`(다른 규정의 요건을 충족하면 직전 버전, 규정 간 의존성), 규정에 붙는 `lenity`(제재 처분일에 시행 중인 버전이 더 가벼우면 그 버전, 경한 신법 우선). 직전 버전으로 간 뒤에는 그 버전의 조항을 다시 확인한다.
- **정정**: 사건 날짜, 버전 시행일, 버전 값을 고치는 기록. 기록일이 따로 있다(bitemporal).
- **질문**: 기준일(`known_at`, 없으면 모든 기록)과 답할 규정·결정·정정 ID.
- **결정**: D1 지원(`reject`/`grant`/`grant_capped`/`insufficient` + 금액), 환수 규정이 있으면 D2 제재(`none`/`clawback`/`revoke`/`insufficient` + 금액). 금액은 만 원 단위 정수(내림).
- **누락 증거**: 날짜를 모르는 비교는 "알 수 없음"이고 3치(Kleene) 논리로 전파한다. 이미 결정된 조건(알려진 날짜 하나가 앞서지 않음, 요건 하나 미충족)은 그대로 결정된다. 그 밖에 미지수에 좌우되는 출력은 `insufficient`이다. 사건 순서로 날짜를 추정하지 않는다(지시문에 명시).

## 수준 L1–L6

| 수준 | 내용 | 기능 확인 조건 (짝수/홀수 색인으로 절반은 답을 바꾸고 절반은 바꾸지 않음) |
|---|---|---|
| L1 | 사건 1개 + 시행일, 규정 1개 | 기준 버전이 최신 버전인지 |
| L2 | L1 + 관측 기준일(공포가 시행보다 늦은 소급 버전) | 기준일 답과 전체 기록 답이 다른지 |
| L3 | 규정 2–3개가 서로 다른 사건에 묶임 | 최근 사건 하나로 고른 벡터와 다른지 |
| L4 | 경과조치·경한 신법 조항(k=2) | 조항이 평가되고, 적용되는지 |
| L5 | 규정 3–5개, exemption 의존 깊이 1–2 | exemption이 평가되고, 적용되는지 |
| L6 | L5 + 정정 1–2개 | 정정 하나 이상이 결정을 바꿈(항상) |

## 복잡도 요인과 통제 sweep

요인은 완성된 사례에서 측정해 `factors`에 기록하며, sweep에서는 설정과 같아야 생성된다.

| 요인 | 정의 | sweep 값 (그 밖의 요인 고정) |
|---|---|---|
| events | 사건 수(2–20), 아무 규정도 읽지 않는 사건은 방해 사건 | 2, 4, 6, 8, 12, 16, 20 |
| order (k) | 한 규정의 버전 선택이 직접 읽는 서로 다른 입력 수의 최댓값(기준 사건, 조항 사건, lenity 사건, 참조 규정의 요건) | 2, 3, 4, 5 (조항 1개, 복합 경과조치, fires/near miss 50:50) |
| depth | exemption 의존 사슬의 최대 길이 | 0, 1, 2, 3 (규정 gate×3+rate, 조항 3개 고정) |
| versions | 규정당 버전 수 | 2, 3, 4, 5 |
| exceptions | 조항 수(복합 경과조치는 1개로 셈) | 1, 2, 3, 4 |
| corrections | 정정 수 | 0, 1, 2, 3 |
| missing | 날짜 없는 사건 수 = round(비율 × 사건 수), 전체 사건에서 균등 추출 | 0, .1, .2, .3, .5 (사건 10개) |

기본 설정은 규정 2, 사건 6, 버전 3, depth 0, k 2, 조항 1, 정정 0, 누락 0이다. `tests`가 각 sweep에서 다른 요인(규정 종류 구성 포함)이 바뀌지 않음을 확인한다.

### interaction order 통제

k는 세기만 하지 않고 통제한다. 차수 k인 규정은 기준 사건, 참조 규정·lenity 사건 외의 나머지 입력을 **복합 경과조치** 하나("나열된 사건이 모두 이 버전 시행일 전이면 직전 버전")에 사건으로 나열한다(다른 입력이 기준 사건뿐이면 k−1개). 그대로 두면 k가 클수록 조항이 덜 적용되어 조항을 무시하는 방법이 높은 k에서 유리해진다(이전 버전에서 `independent`가 k 2→5에 85→100%). 그래서 k가 연구 변수인 곳(order sweep, test_heldout의 k=3–4)에서는 복합 조항이 평가되고 상태가 다음 둘 중 하나인 추출만 남긴다(색인으로 번갈아).

- `fires`: 나열 사건이 모두 시행일 전. 어느 사건 하나를 시행일 뒤로 옮겨도 그 규정의 버전이 바뀐다.
- `near_miss`: 정확히 하나만 시행일 전이 아님. 그 사건을 앞으로 옮기면 버전이 바뀌고, 나머지를 뒤로 옮기면 바뀌지 않는다.

이 pivotal 조건은 생성기가 해석기로 실제 날짜를 옮겨 확인한다. lenity가 결과를 덮거나 날짜를 모르면 상태는 `None`이다. 복합 조항은 "k개 입력을 가진 첫 규정에서 사건을 가장 많이 나열한 경과조치(하나뿐일 때)"이고, 나열 사건은 그 규정이 다른 경로로 읽지 않는 사건에서만 고른다(참조 규정의 기준 사건 등은 제외). 그래야 버전 변화가 그 조항 때문이라고 말할 수 있다. 나열 순서는 섞는다(늦은 사건이 목록 끝에 몰리지 않게). 상태는 모든 사례(반사실 사본은 옮긴 날짜로 다시 계산)의 `factors["compound"]`에 기록되어 층화 보고에 쓴다.

## Gold

`gold`: `anchors`(규정별 기준 사건 날짜), `versions`와 `acceptable_versions`(현재 의미론에서는 항상 벡터 1개), `intervals`, `outcomes`, `decisions`, `fired`(버전을 바꾼 조항, 버전이 결정된 규정만), `evidence`(읽은 사건, 버전을 바꾼 조항, 읽은 날짜나 버전을 바꾼 정정), `propagation`(정정마다 기록 전날 대비 기록 당일에 바뀐 규정·결정 ID), `constraints`(검사 가능한 hard constraint: `cutoff` 기준일까지 공포된 버전, `order` 읽는 가장 늦은 날짜 이전 시행(소급 금지), `interval` 조항이 없으면 기준일에 시행 중인 버전, `transitional` 적용된 경과조치 이전 버전, `dependency` 예측한 참조 규정 버전에 따른 이 규정의 버전 표, `lenity` 위반일 버전보다 무겁지 않음, `decision` 예측 버전 벡터에서 나오는 결정).

반사실 쌍: 원 사례마다 사건 날짜 하나를 옮긴 사본(`~cf`, 같은 family)을 만든다. `edit.must_change`/`must_stay`가 바뀌어야 할 출력과 유지되어야 할 출력이다. 바뀌는 쌍과 바뀌지 않는 쌍을 절반씩 목표로 뽑는다(실제 test_iid 135/165).

검사기의 차이: 해석기는 정정을 기록 순으로 다시 적용하고, 정렬된 시행일에서 이분 탐색하며, 조항을 반복문으로 따라가고, 의존 규정을 재귀로 평가한다. 검사기는 필드마다 시점 붙은 주장 목록에서 최신 것을 고르고, 사례 기간의 모든 날짜에 대해 명시 구간 [시작, 다음 시작)으로 일별 표를 만들며(하루에 두 버전이면 실패), 경과조치를 날짜 비교 대신 표의 버전 순위로 판정하고, 조항 사슬은 "자신의 조항은 성립하지 않고 기준 버전까지 위의 조항은 모두 성립하는 유일한 후보"라는 선언적 조건으로 고르며, 규정 의존은 고정점 반복으로 푼다. 결정·근거·구간·전파도 따로 구현했다.

## 표현

1. 구조화 JSON(`input`).
2. 한국어·영어 문장(`nl.ko`, `nl.en`). `seen`과 `unseen` 문형집은 줄 템플릿, 날짜 형식, 단위, 규정·사실·절차 사건 이름을 공유하지 않는다. `render.parse`는 한 언어·한 문형집만 읽는 엄격한 판독기로, 모든 줄이 템플릿에 맞고 날짜·숫자가 같은 문자열로 다시 쓰여야 한다. 생성 시 두 언어 모두 구조화 입력 전체가 그대로 복원되지 않으면 멈춘다. 지시문과 답 형식은 `render.INSTRUCTIONS`, 모델 입력은 `render.prompt(case, lang)`이다. 답은 JSON(버전 ID, 결정 라벨·금액, 영향받은 ID, 근거 ID, confidence)이라 채점이 정확 일치로 끝난다.

## 분할

| 파일 | 내용 |
|---|---|
| `train`, `dev`, `test_iid` | L1–L6 균등, k ≤ 2, depth ≤ 2, 학습에 보이는 kind:anchor 쌍만, seen 문형집 |
| `test_heldout` | 짝수: k = 3–4(L4–L6, 복합 조항 fires/near miss 균형: L4는 목표 조건이 나누고 L5–L6는 번갈아), 홀수: 학습에 없는 쌍(`gate:signed`, `rate:executed`, `cap:filed`, L1–L6). `heldout` 태그로 구분 |
| `test_iid-unseen`, `test_heldout-unseen` | 같은 사례를 unseen 문형집으로. 구성×표현 2×2 비교 |
| `sweep-<factor>` | 위 통제 sweep, 값마다 100사례 |

기본 크기(원 사례 기준): train 1,200, dev 300, test_iid 300, test_heldout 300. 반사실 사본을 더하면 각각 2배(2,400/600/600/600)이고 sweep은 3,200사례이다. seed는 `jtd/{seed}/{split}/{index}/{attempt}` 문자열로 정해지며 같은 seed는 같은 파일을 만든다. `manifest.json`에 설정, split·수준·요인별 개수, 파일 SHA-256이 있다.

## 릴리스 검증 (`scripts/validate_jtd.py`)

본 실험 전에 만든 파일 전체를 생성기와 해석기를 쓰지 않는 코드로 다시 검사한다. 입력은 저장된 문장을 엄격한 판독기로 읽은 구조이고, 라벨은 독립 검사기에서 나온다. 실패가 하나라도 있으면 종료 코드 1이다. 결과는 `validation.md`, `validation.json`(데이터 폴더).

| 검사 | 내용 |
|---|---|
| text | 두 언어 문장 모두 `render.parse`로 읽은 구조가 저장된 `input`과 같음 |
| labels | 그 구조에서 검사기가 낸 모든 gold 필드가 같고, 허용 버전 벡터가 하나뿐 |
| factors | 사건·규정·버전·depth(반복 패스로 층을 매김, 순환이면 실패)·order(규정별 입력 집합)·조항·정정·누락 수를 다시 세어 `factors`와 같음 |
| compound | 복합 조항 상태를 검사기 상태로 다시 계산. fires/near miss는 사건을 옮겨 검사기로 pivotal인지 확인(조항이 실제로 평가됐는지를 해석기 없이 행동으로 확인)해야 인정 |
| closure | 그 규정의 입력 폐포(자기 입력 + exemption이 참조하는 규정의 입력) 밖 사건을 옮기면 버전이 절대 바뀌지 않음 |

분포 보고: 파일별 수준·k·depth·복합 상태 개수, order sweep의 k별 복합 상태, 다른 구조 요인이 상수인지, 최신 버전과 gold가 같은 비율, D1 다수 라벨 비율, near miss에서 늦은 사건의 나열 위치와 유형.

현재 결과(seed 911, 8,600사례): 실패 0. order sweep은 k마다 fires 50 / near miss 50, 다른 요인 상수, D1 다수 라벨 51–60%, 최신 버전 일치 0.35–0.42. 늦은 사건 위치는 대략 균등(k=5: 15/13/14/8)이지만 유형은 k마다 다르다(k=3에서 `approved` 31/50). 표면 단서 가능성은 아래 한계에 적었다.

## 지표 (`evaluation/joint_metrics.py`, `evaluation/calibration_metrics.py`)

- 규정별 버전 정확도, **JVA**(버전 벡터 전체의 정확 일치, 허용 벡터 중 하나와 일치), 결정 정확도(라벨과 금액), joint exact match(버전과 결정 모두).
- **HDA(k)**: `by_factor(rows, "order")`. 같은 함수로 수준과 모든 요인별 집계, 함수를 넘기면 k×복합 상태 같은 조합 집계.
- **TCC**: contrast-set 일관성. 원 사례와 반사실 사본이 모두 joint exact일 때만 맞음. 바뀌는 쌍과 바뀌지 않는 쌍을 따로 보고.
- **TCVR**: 검사 가능한 hard constraint 중 예측이 어긴 비율(유형별 포함). 해당 버전을 예측하지 않았거나 `insufficient`이면 검사 대상이 아니므로 보류는 위반이 아니다. 정확도와 함께 읽어야 한다.
- 전파 precision/recall/F1(사례·정정·출력 ID 단위 micro)과 정정 집합 정확 일치율, 근거 F1(인용 ID micro).
- 보정: Brier, ECE(등폭 10구간), AURC(동점은 한 묶음으로 덮음). 대상은 "버전과 결정 모두 정답"이다.
- `cluster_bootstrap`: family(또는 사례) 단위 재표집, seed 911, `evaluation/compare.py`와 같은 백분위(quantiles n=40) 95% 구간.

## 진단 기준선 결과

기준선은 해석기 규칙에서 한 부분씩 뺀다. `first_event`는 경과조치가 나열한 첫 사건만 확인한다(k−1개 조건을 결합하지 않는 판독기). 명령: `python scripts/build_jtd.py && python -m baselines.jtd_baselines --data data/processed/jtd --splits test_iid test_heldout` (seed 911, 1,200사례 = test_iid 600 + test_heldout 600, 반사실 포함).

| method | version acc | JVA | decision acc | joint EM | TCVR | prop F1 | evidence F1 | TCC change | TCC no-change | Brier | ECE(10) | AURC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | 100.0 | 100.0 | 100.0 | 100.0 | 0.0 | 100.0 | 100.0 | 100.0 | 100.0 | 0.000 | 0.000 | 0.000 |
| latest_version | 32.0 | 21.6 | 43.9 | 21.6 | 57.9 | 6.0 | 11.4 | 0.0 | 26.2 | 0.141 | 0.149 | 0.623 |
| single_anchor | 50.3 | 35.2 | 59.5 | 35.2 | 42.1 | 29.0 | 45.3 | 13.8 | 37.9 | 0.193 | 0.219 | 0.456 |
| independent | 81.3 | 61.6 | 77.5 | 61.6 | 8.5 | 75.8 | 84.9 | 52.7 | 59.6 | 0.145 | 0.034 | 0.176 |
| as_of_now | 98.4 | 96.0 | 96.8 | 96.0 | 1.5 | 99.4 | 100.0 | 93.3 | 94.0 | 0.033 | 0.032 | 0.002 |
| stale | 89.7 | 84.2 | 80.6 | 79.8 | 5.2 | - | 93.1 | 83.0 | 75.7 | 0.035 | 0.077 | 0.033 |
| first_event | 99.0 | 97.5 | 98.4 | 97.5 | 0.4 | 99.6 | 98.3 | 95.8 | 97.8 | 0.028 | 0.030 | 0.002 |

수준별 joint exact match(%):

| method | L1 | L2 | L3 | L4 | L5 | L6 |
|---|---|---|---|---|---|---|
| cases | 150 | 150 | 150 | 250 | 250 | 250 |
| oracle | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| latest_version | 55.3 | 64.7 | 18.7 | 17.6 | 2.0 | 0.8 |
| single_anchor | 72.0 | 80.7 | 29.3 | 42.0 | 10.4 | 7.2 |
| independent | 100.0 | 100.0 | 100.0 | 44.8 | 34.8 | 36.0 |
| as_of_now | 100.0 | 68.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| stale | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 2.8 |
| first_event | 100.0 | 100.0 | 100.0 | 92.8 | 98.0 | 97.2 |

test_heldout의 k×복합 상태별 joint exact match(%, 상태가 정의된 사례):

| method | k2 fires | k2 near miss | k3 fires | k3 near miss | k4 fires | k4 near miss |
|---|---|---|---|---|---|---|
| cases | 35 | 55 | 92 | 87 | 45 | 56 |
| independent | 0.0 | 58.2 | 0.0 | 56.3 | 0.0 | 57.1 |
| first_event | 100.0 | 100.0 | 100.0 | 92.0 | 100.0 | 58.9 |
| stale | 88.6 | 85.5 | 71.7 | 60.9 | 71.1 | 64.3 |

order sweep(k마다 100사례, fires 50 / near miss 50):

| method | k=2 | k=3 | k=4 | k=5 | k=3–5 near miss |
|---|---|---|---|---|---|
| independent | 50.0 | 50.0 | 50.0 | 50.0 | 100 / 100 / 100 |
| first_event | 100.0 | 68.0 | 70.0 | 65.0 | 36 / 40 / 30 |
| latest_version | 9.0 | 16.0 | 15.0 | 19.0 | 32 / 30 / 38 |
| single_anchor | 37.0 | 40.0 | 41.0 | 47.0 | 46 / 40 / 64 |

각 휴리스틱은 무시한 요소가 등장하는 수준에서만 무너진다: 최신 버전은 L1부터, 단일 기준일은 L3(다중 사건)부터, 독립 규정은 L4–L6(조항·의존), as-of-now는 L2(관측 기준일)만, 정정 무시는 L6만, 첫 사건만 보는 판독기는 k ≥ 3의 near miss에서만. 통제 후 order sweep에서 `independent`는 k와 무관하게 50%(fires에서 0, near miss에서 100)로 평평하다. 이전 버전의 k 2→5에서 85→100% 상승은 통제로 사라졌다. `first_event`는 k=2(사건 하나)에서 100%, k ≥ 3의 near miss에서는 늦은 사건이 첫 자리에 올 확률 근처(기대 50/33/25%, 관측 36/40/30%)로 떨어진다. 셀당 50사례라 k=3–5 사이 차이는 잡음 범위다. depth sweep에서 `independent`는 depth 0→3에 52→24%로 떨어진다. confidence는 gold 없이 사례 구조만으로 정한 값이라(무시한 요소 수 n에 대해 1/(1+n)) 보정 지표의 동작 확인용이다.

## LLM 실행 (`evaluation/jtd_llm.py`)

```sh
python -m evaluation.jtd_llm --data data/processed/jtd --splits test_iid test_heldout sweep-order \
    --modes direct cot extract --lang en --model Qwen/Qwen3-8B --output runs/jtd/qwen3-8b
```

| 조건 | 내용 |
|---|---|
| `direct` (T0) | 사례 문장 + `render.INSTRUCTIONS`. 답의 JSON이 예측 |
| `cot` (T1) | 같은 지시 + 단계별 추론 후 마지막에 JSON |
| `extract` (T3) | 모델은 판단 없이 사례를 구조(`EXTRACT` 스키마)로 옮겨 적기만 하고, 해석기가 실행한다(extract-then-execute) |
| `extract_oracle_anchor` | 같은 전사에서 규정별 기준 사건, 그 사건 기록, 그 사건의 날짜 정정만 gold로 바꿔 실행. 기준점 판독 오류와 나머지 판독 오류를 가른다 |

- 생성은 사례·모드당 한 번이다. `extract`의 한 번 생성이 두 조건에 쓰인다. 같은 모델·revision·언어·프롬프트·문맥 길이면 `replies.jsonl`을 재사용한다.
- JSON이 없는 답, 스키마에 맞지 않는 전사, 해석기가 실행하지 못하는 전사(예: 기준일에 시행 중인 버전이 없음)는 빈 예측(전부 오답)이고 원인별로 센다.
- `metrics.json`: `joint_metrics.summarize`, 수준별·k별·k×복합 상태별 joint EM, extract 조건은 항목별 전사 정확도(사건 날짜·기록일, 규정 종류·기준 사건·lenity·사실 연결, 버전 공포일·시행일·값·조항, 정정, 질문)와 사례 단위 완전 전사율, 없는 항목을 지어낸 수.
- 출처: `config.json`에 `repo_commit`, `model_commit`, 데이터 `manifest.json` SHA-256, 프롬프트 hash, 채점기 `jtd-joint-v1`. W&B는 조건·split마다 run 하나이고 id는 이 설정에서 만든다.
- 확인 범위: 대역 생성기(완전 전사·완전 답·쓰레기 답·기준점 오독)로 `tests/test_jtd_llm.py`가 끝까지 확인한다. 실제 모델로는 아직 돌리지 않았다(A100).

## 알려진 한계와 검토할 설계 선택

- **복합 경과조치와 k**: k를 "모든 사건이 앞서면" 형태의 복합 조항으로 올리고, k가 연구 변수인 곳에서는 fires/near miss를 50:50으로 통제한다(위 절). 그 밖의 split(train·dev·test_iid의 k ≤ 2)에서는 통제하지 않으므로 HDA(k)는 `factors["compound"]`로 층화해 읽는다. 통제 후에도 남는 차이: 최신 버전과 gold가 같은 비율이 k마다 0.35–0.42로 다르고(`latest_version` near miss 18→38%), near miss에서 늦은 사건의 유형 분포가 k마다 다르다. 유형으로 늦음을 맞히는 표면 단서가 될 수 있으므로 모델 결과는 사건 유형별로도 확인한다. 셀당 50사례는 k 간 작은 차이를 가르기에 부족하다(`--sweep 200` 권장).
- 시행 종료일은 저장하지 않고 다음 버전으로 정한다. 일몰(공백 구간)은 없다.
- 누락 날짜는 3치 논리로 처리하고 사건 순서로 추정하지 않는다. 생성된 사건은 실제로는 절차 순서를 따르므로, 순서 추론을 하는 모델은 규약상 틀린다(지시문에 명시).
- 전파는 "정정 기록 전날 대비 당일"이다. 이후 기록과의 상호작용으로 "정정이 없었다면 지금"과 다를 수 있다. 정정 기록일은 다른 모든 기록보다 늦고 서로 다르다.
- 근거 gold는 선언적 규칙(읽은 사건, 버전을 바꾼 조항, 관련 정정)이다. 인용 단위가 다른 합리적 근거는 감점된다.
- hard constraint 중 `interval`은 조항이 없는 규정에서 버전 정확 일치와 같다. TCVR은 유형별로 읽는 것이 낫다.
- kind:anchor 쌍만 held-out이다. 정책 조합(공출현)의 held-out은 아니다. depth 3은 sweep에만 있고 test_heldout에는 없다.
- 반사실 이동은 사건 경계(절차상 이웃 사건) 안, ±120일로 제한된다. 바뀌는 쌍이 목표(50%)보다 조금 적다(test_iid 136/300).
- 복합 상태는 조항이 하나로 정해지고, 평가되고, pivotal일 때만 정의한다. 사건 하나를 나열한 조항이 같은 규정의 다른 버전에도 있거나, 조항이 평가되지 않았거나, 날짜를 모르면 `None`이다. 통제하지 않는 train의 k=2 사례는 대부분 `None`이라 층화 표본이 작다.
