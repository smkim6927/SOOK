# CTD 신경 추론 패키지 (`src/sook/ctd`)

SOOK을 시간 기억 평가 틀에서 도메인 독립 신경 추론 모델로 넓힌다. 연구 질문은 하나다: 역할 조건 시간 표현과 명시적 곱셈 상호작용이 변하는 지식 위의 조합 일반화를 개선하는가. 법률·행정 데이터는 선택적 다운스트림 평가로만 남긴다.

## 1. 데이터: SOOK-JTD v2 (`benchmarks/joint_dependency/logic.py`)

- v1(`data/processed/jtd`)은 바이트 단위로 그대로다(골든 해시 테스트). v2는 `python scripts/build_jtd.py --release 2` → `data/processed/jtd-v2`.
- 경과조치 연산자: all, any(사건 2개 이상), at_least j(3개 이상, 2 ≤ j ≤ m−1), none(부정). 날짜 미상은 Kleene 3값(모든 채우기가 같은 답일 때만 결정). 해석기는 채우기를 열거하고, 검사기는 양 끝 채우기로 판단한다(연산자가 참 개수에 단조). 둘 다 m ≤ 4의 모든 술어 벡터에서 전수 열거와 일치한다(테스트).
- neutral 문구집: 추상 사건·속성·규칙 이름(문자는 공정 순서와 무관하게 섞음), ISO 날짜, 숫자 그대로. 엄격 판독기로 되읽기.
- 통제: 수준별로 fires/near_miss, 연산자, 목표 조건을 색인으로 돌려 연산자×상태가 균형(L4는 목표가 "조항 적용"이라 상태가 목표를 따름). 방해 사건 수는 따로 뽑아(1–5) arity와 분리.
- split: train 1200, dev 300, test_iid 300, calibration 300(각 반사실 쌍 포함), OOD 각 150: ops(any + 의존 규칙의 none, 학습엔 서로 다른 비-all 연산자가 한 사례에 없음), depth(3, 학습 ≤ 2), roles(보류된 kind:anchor 쌍), time(2031년부터, 학습은 2019년부터), arity(k 5–6, 학습 k ≤ 4). sweep-op(연산자별), sweep-order(k 2–5, 방해 사건 4 고정).
- 검증(`scripts/validate_jtd.py`): 문장 되읽기, 검사기 라벨, 해석기 라벨, 요인 재계산(방해 사건 포함), 연산자 인식 상태·술어, pivotal, 폐포, split 무결성(가족·입력 중복 없음, 쌍은 원본과 같은 파일). 결과: v1.1 8,600 / v2 6,500사례 실패 0.
- arity ≠ 상호작용 차수: k는 규칙이 읽는 입력 수, d는 선택 버전을 조항 술어 m개의 함수로 볼 때 Möbius 계수가 0이 아닌 최대 부분집합 크기(2^m 채우기를 검사기로 계산). 상태가 정의된 사례에서는 d = m이고, k는 m에 기준 사건·참조 규칙·lenity 입력이 더해진다(예: k=3, m=1, d=1).

## 2. 입력과 목표의 분리 (`data.py`)

- 특징은 `observe(record, texts, visibility)` 하나만 만든다. 사례 dict를 받지 않으므로 gold 버전·기준일·근거·제약·라벨·요인·반사실 편집이 들어갈 길이 없다. `targets(case, observed)`만 gold를 읽는다.
- 트랙 두 개를 섞지 않는다.
  - `structured`: 관측 가능한 구조 메타데이터.
  - `nl_extracted`: LLM이 사례 문장에서 옮겨 적은 구조(`evaluation/jtd_llm.py` extract). 중간 구조가 명시적이므로 이것도 종단 자연어 추론이 아니다.
- 기본 `as_known`: 기준일 뒤에 기록된 기록은 특징도 문장도 아니다. 기준일 뒤에 나온 버전과 그 조항은 어디에도 세지 않는다. 그래서 예외 조항이 만드는 규칙 간 참조와 의존 수준도 보이는 버전만으로 계산한다(12/8 수정 전에는 숨은 버전의 예외 조항까지 세서 점수 순서가 바뀌거나 순환 오류가 났다). 모델은 자기 item과 질문 규칙의 문장만 받는다. 숨은 기록은 보이는 기록이 가리킬 때만 "unknown at the cutoff" 자리표시로 나타나고, 그 밖에는 id·개수·문장 어느 것도 드러나지 않는다. `all`이면 모든 기록이 특징이고 기록일−기준일이 붙는다(모델이 기준일을 배워야 함). 이 특징화의 이름은 `data.FEATURES`(현재 `ctd-features-v2`)이고 run 식별에 들어간다.
- 누출 감사 `python -m sook.ctd.audit`: 기준일 뒤의 것만 바꾸는 편집 5종(숨은 사건 날짜, 숨은 버전 추가·삭제, 숨은 버전의 예외 조항, 그 참조 대상, 늦은 정정)과 gold·메타데이터 바꾸기에 대해, `observe` 결과 전체와 무작위 추론기의 logit·예측이 그대로인지 센다. LLM 추출 프롬프트는 과제 정의대로 사례 전체를 보고(기준일은 질문의 일부), 특징화가 옮겨 적은 기록일로 같은 `as_known` 경계를 적용한다.
- 후보: 질문 규칙마다 보이는 버전 + insufficient. 후보마다 근거 집합(그 규칙의 기준 사건, 버전, 조항, 조항 사건, lenity, 정정)을 후보 기준 특징으로 만든다. exemption 조항은 참조 규칙의 통과 확률을 모델 자신의 하위 수준 예측에서 받는다(gold 아님).

## 3. 모델

| 모듈 | 내용 |
|---|---|
| `encoder` | 고정 Qwen3-Embedding-0.6B(마지막 토큰 pooling) 또는 해시 대역(테스트·CPU 전용). 캐시 키 = (모델, revision, 토크나이저, pooling, 길이, 문장) |
| `temporal` | 의미 투영 + 역할·연산자 임베딩 + 시간 특징(후보 시작·끝 간격, 조항 소유 버전 시작, 기준·lenity·기준일과의 부호·크기, 절대 시간, 결측 마스크) 융합. 표현 기준선: frozen, contrastive, contrastive_role, tpour, full |
| `interactions` | unary, bilinear, 파라미터 맞춘 DeepSets MLP, set attention(맞추지 않음: 한 층만으로 더 큼), 저랭크 고차(rank R, 차수 K까지 k중 곱의 평균 = 대칭 다항식/C(n,k)). 모두 패딩·순서 불변, 크기 정규화. 새 텐서 구조라고 주장하지 않는다 |
| `model` | 규칙을 의존 순서대로 점수화, 후보 softmax. 결정 헤드(신경 전용, 라벨만), 근거 헤드 |
| `losses` | joint CE, multi-positive, SOOK 집합 선호(고정 참조 대비), InfoNCE(같은 규칙의 다른 버전 = 의미는 같고 시간이 어긋난 hard negative, 다른 정답은 마스크), TPOUR식 선호(λ·CE + (1−λ)·선호, β 0.3) |
| `calibration` | raw, temperature, logistic, latent 신뢰도. 목표는 joint 정답(모든 버전과 최종 결정). calibration split에서만 적합. Brier, ECE(bin 수 명시), NLL, AURC, risk-coverage, 목표 위험에서의 coverage |
| `reasoner` | 결정적 decoding, hybrid 단계(예측 버전 → 결정 실행, 기준일 읽기) |
| `evaluate` | neural(버전 정확도, JVA, D1/D2 라벨) / hybrid(joint EM 등) 분리 보고, 후보 recall, 확장 지표, 그룹별, 가족 bootstrap, 독립 오류 참조, Holm 쌍 비교, 트랙별 평가 |
| `probe` | 역할·순서·의존 탐침, 용량·어휘·메타데이터·통제 과제 대조, 개입(역할 교체, 시간 뒤집기, 부분공간 제거)과 무작위 대조, PCA(UMAP 선택) |

TPOUR(첨부 zip): Contriever 계열 파일에 Facebook 저작권 표시가 있고 저장소에 라이선스가 없다. 코드를 가져오지 않고 목적만 독립 구현했다. momentum encoder·negative queue는 쓰지 않고 in-batch부터 비교한다.

## 4. 실행

```sh
python scripts/build_jtd.py --release 2 && python scripts/validate_jtd.py --data data/processed/jtd-v2   # gate 0
sh experiments/ctd/smoke_cpu.sh                      # CPU, 해시 인코더(진단용, 논문 결과 아님)
sh experiments/ctd/smoke_gpu.sh                      # A100 소규모 smoke (gate 1-2)
STAGES=diagnostics sh experiments/ctd/run_gpu.sh     # 고정 임베딩·독립·쌍·MLP·attention·표현 기준선·LLM
STAGES=proposed SEEDS="911 777 42" sh experiments/ctd/run_gpu.sh   # 진단을 본 뒤에만
python -m sook.ctd.evaluate run RUN --track nl_extracted --transcriptions LLM_RUN
python -m sook.ctd.evaluate compare RUN_A RUN_B
python -m sook.ctd.probe RUN --split test_iid
```

run 폴더 이름: `ctd-<track>-<표현>-<상호작용>[-sp][-pre<n>][-mp]-s<seed>-<식별 해시>`. W&B run id도 같다. 식별 해시는 설정 전 필드(encoder revision 포함, `base.json`에 고정), 데이터 release(manifest 해시, 없으면 split 파일 해시), 특징화(`FEATURES`), 지표 버전을 덮는다. `python -m sook.ctd.train --config ... --set ... --print-run-id`가 학습 없이 이름을 알려 주므로 스크립트는 폴더를 glob으로 고르지 않는다.

재개: 같은 식별·같은 encoder revision의 `last.pt`만 이어 받는다(다른 commit이면 알리고 이어 감). 모델·optimizer·scheduler·단계·epoch·위치·best·난수 상태와 함께 선호 목적의 고정 참조(TPOUR의 초기 투영, 집합 선호의 추론 단계 시작 시점 모델)를 저장·복원한다. epoch 끝 체크포인트는 dev 평가 뒤에 쓴다. 중단 후 재개한 run은 중단 없는 run과 가중치·best·지표가 같다(`tests/test_ctd_resume.py`). bf16 autocast에는 gradient scaler가 없어 따로 저장할 상태가 없다. CUDA에서 `deterministic`이면 결정적인 math attention 커널을 쓴다.

수치: -inf 패딩은 softmax·cross entropy·합에서 유한한 -1e9로 다룬다(전에는 배울 규칙이 없는 batch에서 `logits.sum() * 0`이 NaN이었다). 쓸 수 없는 전사처럼 관측 기록이 없는 사례는 invalid로 표시되어 아무것도 예측하지 않고 모든 분모에 남는다(`metrics.json`의 `inputs.invalid`).

## 5. 결과 상태 (12/8 밤)

- 구현·테스트: 위 모듈 전부와 G0 정확성 수정(미래 정보, 재개, 수치, 식별). 전체 테스트 통과.
- CPU smoke(해시 인코더, latent 64, 2,400건 × 12 epoch, seed 911): `experiments/ctd/smoke-cpu.md`. 수정 뒤 다시 돌린 수치가 수정 전과 같다. 파이프라인 확인용이며 논문 결과가 아니다.
- A100 smoke(12/8, Qwen3-Embedding-0.6B): `experiments/ctd/smoke-gpu-a100-1208.md`, 분석은 `experiments/ctd/smoke-gpu-1208.md`.
  - 26 step 예산이라 학습이 덜 된 수치였다. 해시 인코더로 같은 예산을 돌리면 같은 수치가 나온다.
  - 해시 인코더, latent 256, 1,800 step의 joint EM(test_iid / ood_arity)과 매개변수 수:

    | 모듈 | test_iid | ood_arity | 매개변수 |
    |---|---|---|---|
    | attention | 0.952 | 0.763 | 1.05M |
    | bilinear | 0.923 | 0.683 | 16.6k |
    | MLP | 0.928 | 0.603 | 8.8k |
    | 고차 | 0.920 | 0.543 | 8.6k |
    | unary | 0.920 | 0.597 | 257 |

  - 시간 특징 없는 표현(frozen, contrastive, contrastive_role, tpour)은 Qwen3 임베딩에서도 0.22–0.27이다.
  - LLM(Qwen3-8B) extract-then-execute는 joint 0.40 / 0.20이다. 조항·lenity 전사가 병목이고 실행기는 정상이다(정답 구조 왕복 6,500건에서 joint 1.0).
- 판단:
  - 손으로 만든 후보 기준 특징이 있으면 독립 점수만으로도 IID 0.92가 나온다. 이 트랙에서 고차 상호작용의 이점은 보이지 않는다.
  - 크기를 맞춘 비교(G3)에서도 차이가 없으면 음성 결과로 보고하고 벤치마크를 바꾸지 않는다.
  - 다음 중심은 자연어에서 시간 관계를 배우는 표현(G2, strict text-only 트랙)이다. 계획은 `tasks/plan.md` 맨 위에 있다.
- 미실행: 전체 예산 A100 smoke, Track A(텍스트 전용), SOOK-TRD와 공개 데이터 어댑터, 예산 통제 구조 비교, 보정 목표 분리, 실제 모델 탐침.
