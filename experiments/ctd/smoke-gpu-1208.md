# A100 smoke 분석 (2026-12-08)

입력: `smoke-gpu-a100-1208.md`(A100 집계, commit `0e9aa87`, Qwen3-Embedding-0.6B revision `97b0c61`, SOOK-JTD v2 manifest `2d156430…`), 실행 log, run 폴더의 metrics/provenance. 같은 데이터(manifest 해시 일치)로 CPU에서 재현 실험을 했다. 논문 결과가 아니라 진단이다. seed는 911 하나다.

## 1. 결론

1. **GPU 수치는 학습 예산을 잰 것이다.** gate 1은 200건 × 2 epoch = 26 step만 학습했다(CPU smoke는 2,400건 × 12 epoch = 1,800 step).
   - 해시 인코더로 같은 예산(26 step)을 돌리면 GPU와 거의 같은 수치가 나온다. 예를 들어 unary는 dev 0.535로 두 쪽이 같고, MLP도 0.275로 같다.
   - 같은 해시 인코더로 예산만 1,800 step으로 늘리면 MLP는 test_iid 0.27 → 0.93으로 오른다.
   - D1 신경 head도 26 step에서는 모든 run이 상수 "grant"를 예측했지만, 1,800 step에서는 0.91을 맞힌다.
   - 따라서 GPU, bf16, Qwen 인코더가 원인이라는 근거는 없다.
2. **상호작용 모듈의 매개변수 수가 통제되지 않았다.** latent 256에서 크기는 다음과 같다.

   | 모듈 | 매개변수 수 |
   |---|---|
   | unary | 257 |
   | bilinear | 16.6k |
   | MLP(고차에 맞춤) | 8.8k |
   | 고차 | 8.6k |
   | attention | 1.05M |

   - 1,800 step에서 attention이 가장 높았다(test_iid 0.952, ood_arity 0.763).
   - 나머지 넷은 test_iid 0.92–0.93으로 같았다.
   - 고차 모델은 ood_ops(0.697)와 ood_arity(0.543)에서 가장 낮았다.
   - 손으로 만든 후보 기준 시간 특징이 있으면 독립 점수(unary)만으로도 IID 0.92가 나온다. 즉 이 트랙의 성능은 주로 특징에서 온다.
   - 따라서 이 결과로 고차 상호작용의 이점을 주장할 수 없다. 예산을 맞춘 비교는 G3에서 한다.
3. **시간 특징이 없는 표현(frozen, contrastive, contrastive_role, tpour)은 GPU에서도 0.22–0.27이다.** CPU와 같다. Qwen3 문장 임베딩만으로는 날짜 관계를 추론하지 못한다는 뜻이다. 리뷰가 짚은 핵심 공백(자연어에서 시간 관계 학습, G2)이 그대로 확인됐다.
4. **LLM extract-then-execute의 실행기는 정상이다.**
   - v2의 정답 구조 6,500건(11개 split 전부)을 추출 스키마로 옮긴 뒤 실행하면 joint 1.0이다(전사 불일치 0, 실행 오류 0).
   - 실패는 Qwen3-8B의 전사 오류다. 맞힌 비율은 다음과 같다(test_iid / ood_arity).
     - `rules.lenity`: 0.40 / 0.50
     - `versions.clause`: 0.45 / 0.69
     - 나머지 필드: 0.97 이상
     - `rules.anchor`: 1.0
   - oracle-anchor는 anchor 전사가 이미 완벽했으므로 extract와 같을 수밖에 없었다.
   - 다음 실행부터는 `extract_oracle_clause`(조항·lenity를 gold로 바꿈)와 오류 종류 분해(absent / missing / spurious / wrong:<필드>, 예외 유형)를 함께 낸다.
   - 기존 응답은 캐시되어 있으므로 다시 생성하지 않고 재채점한다.

## 2. 같은 예산에서의 재현 (해시 인코더, latent 256, rank 32, 차수 4, lr 3e-4, batch 16)

joint EM. 앞쪽 두 열은 26 step(`budget-hash-200x2.md`), 뒤쪽 여섯 열은 1,800 step(`budget-hash-allx12.md`)이다.

| 상호작용 | A100 dev / test_iid (26 step) | 해시 dev / test_iid (26 step) | 해시 test_iid | ood_ops | ood_depth | ood_roles | ood_time | ood_arity |
|---|---|---|---|---|---|---|---|---|
| unary | 0.535 / 0.425 | 0.535 / 0.435 | 0.920 | 0.737 | 0.667 | 0.890 | 0.887 | 0.597 |
| bilinear | 0.490 / 0.420 | 0.465 / 0.390 | 0.923 | 0.750 | 0.727 | 0.930 | 0.923 | 0.683 |
| MLP | 0.275 / 0.270 | 0.280 / 0.270 | 0.928 | 0.737 | 0.727 | 0.867 | 0.920 | 0.603 |
| attention | 0.605 / 0.620 | 0.570 / 0.610 | 0.952 | 0.850 | 0.807 | 0.957 | 0.967 | 0.763 |
| 고차 | 0.480 / 0.425 | 0.450 / 0.400 | 0.920 | 0.697 | 0.717 | 0.893 | 0.903 | 0.543 |

- 1,800 step에서 D1 신경 라벨 정확도(test_iid)는 0.905–0.918이다. 26 step의 A100에서는 모든 run이 0.390이었다(상수 예측).
- OOD split은 각 300건이라 표준오차가 약 2.5–2.9 포인트다. 몇 포인트 차이는 seed 하나로 판단하지 않는다.

## 3. LLM 전사 (Qwen3-8B, 각 40건)

| 필드 | test_iid | ood_arity |
|---|---|---|
| facts.base, events.recorded, rules.kind, rules.anchor, rules.fact, versions.promulgated/effective | 0.97–1.0 | 0.97–1.0 |
| events.date, versions.value | 0.99 | 1.0 |
| rules.lenity | 0.40 | 0.50 |
| versions.clause | 0.45 | 0.69 |
| question | 0.95 | 1.0 |
| case_exact | 0.0 | 0.0 |

- 실행 오류는 13건(test_iid)과 12건(ood_arity)이다. 잘못 전사된 조항이 resolver를 깨뜨린 경우로 보이지만, 예측 파일을 받지 못해 아직 확인하지 못했다. 다음 실행의 `execute_error_types`로 확인한다.
- direct 답변은 joint 0.05 / 0.0이다. JVA는 0.20 / 0.125로 버전은 일부 맞히지만, 결정까지 함께 맞힌 경우는 거의 없다.

## 4. 이번에 고친 것(G0)과 검증

| 리뷰 항목 | 문제 | 수정 | 검증 |
|---|---|---|---|
| 2.1 미래 정보 | 의존 참조·수준을 숨은 버전의 예외 조항까지 넣어 계산했다(순서가 바뀌거나 순환 오류). 숨은 기록의 id·자리표시가 `Observed.texts`에 남았다. | 보이는 버전만으로 계산한다. 문장은 item과 질문 규칙의 것만 남긴다(`FEATURES = ctd-features-v2`). | `sook.ctd.audit`: v2 전 split 5,700건에서 편집 5종과 gold 바꾸기 모두 변화 0(`leakage-audit.md`). 같은 감사를 수정 전 코드에 돌리면 버전·정정 편집 100%가 변화를 냈고, 예외 조항 편집은 100%가 순환 오류였다(test_iid·dev 각 150건). 단위 테스트는 실제로 읽히는 늦은 사건과 숨은 예외 조항을 만든 사례로 확인한다. |
| 2.2 재개 | 재개할 때 TPOUR 참조 투영과 집합 선호 참조 모델을 이미 학습된 가중치로 다시 만들었다. epoch 끝 체크포인트가 dev 평가보다 먼저 저장됐다. | 참조를 체크포인트에 저장·복원하고, dev 평가 뒤에 저장한다. | `tests/test_ctd_resume.py`: 5개 regime(joint CE, contrastive, TPOUR, 집합 선호, pretrain→reason 경계)에서 중단 run과 무중단 run의 가중치·best·지표가 같다. 수정 전 코드에서는 TPOUR와 집합 선호가 실패한다. 중단된 dev 평가는 다시 수행된다. |
| 2.3 수치 | `logits.sum() * 0`(-inf 포함)이 NaN이었다. `softmax → nan_to_num`의 gradient가 NaN이었다. | -1e9 마스크와 마스크 softmax로 바꿨다. 빈 근거 집합은 건너뛴다. invalid 입력을 집계한다. | `tests/test_ctd_stability.py`: 양성·음성이 없는 규칙, 패딩뿐인 행, insufficient만 있는 규칙, 쓸 수 없는 전사에서 유한한 loss와 gradient를 확인했다. invalid 입력은 분모에 남고 오답으로 센다. |
| 2.4 식별 | run id가 설정 해시뿐이었다. 데이터·특징화가 바뀌어도 같은 run으로 재개됐다. `ls \| head -1`이 남아 있었다. | 식별에 설정, 데이터 release, `FEATURES`, 지표 버전을 넣었다. 재개할 때 encoder revision을 확인한다. `--print-run-id`를 추가했다. encoder revision을 고정했다. | `tests/test_ctd_identity.py`. |

- 수정 전후 결과는 같다: 같은 설정(unary·MLP, 26 step)에서 1,600건의 예측·확률·신뢰도가 비트 단위로 같았다. run id만 바뀐다. v2에는 숨은 예외 조항, 규칙이 읽는 늦은 사건, 늦은 정정이 없어서 2.1의 누출은 기존 결과에 영향을 주지 않았다.
- v2 데이터의 한계: 기준일 질문 800건은 버전 792개와 규칙이 읽지 않는 사건 922개만 숨긴다. as-known 경계를 실제로 시험하는 사례(읽히는 늦은 사건, 숨은 조항, 늦은 정정)가 없다. 그래서 감사 표의 `event`와 `reference` 행은 v2에서 비어 있다. 이런 사례는 SOOK-TRD T7로 넣는다(G1).

## 5. 다음 A100 실행

```sh
git pull   # main
sh experiments/ctd/smoke_gpu.sh 2>&1 | tee experiments/ctd/smoke-gpu.log   # 약 1시간
```

- gate 0: 검증과 누출 감사(각 split 300건)를 한다. 감사에서 변화가 하나라도 나오면 멈춘다.
- gate 1: 전체 train으로 12 epoch를 학습한다.
- gate 2: 캐시된 LLM 응답을 재채점하고, 새 조건과 오류 분해를 낸다.
- 결과를 보낼 때는 스크립트 머리말의 `tar` 명령을 쓴다(LLM 예측 파일 포함, 외부 벤치마크 문장 없음).
