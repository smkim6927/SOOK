# 54. SOOK 평가 부분 감사 (2026-12-18)

대상: `feature/diagnose-and-train` @ `daef3c4`. 읽은 것: `src/sook/lm/evaluate.py`, `evaluation/factorial.py`, `src/sook/lm/real.py`(fam_rows, groups), `src/sook/lm/view.py`(scope_score), `scripts/paired_bootstrap.py`, `scripts/paper_tables.py`, `scripts/factorial_cells.py`, `evaluation/joint_metrics.py`(cluster_bootstrap), `evaluation/jtd_llm.py`(last_json, answer).
방법: 배포 zip으로 lm-real-v3 시험 세트를 다시 만들고(ms `5c314f820bc3`, mt `899a18692894` 일치), 규칙 예측기를 실제 채점 코드에 넣어 지표가 어떻게 움직이는지 확인했다. 모델 출력(predictions)은 이 작업공간에 없다.

## 지표 정의 (코드 기준)

- 칸 오류: E_c = 1 − (1/N) Σ_family 1[칸 c의 모든 출력 정답]
- 누출 효과: LE = E_C11 − E_C10 (after family) = P(C10 정답 ∧ C11 오답) − P(C10 오답 ∧ C11 정답)
- 반영 비용: AC = E_C11 − E_C10 (before family)
- leaked(출력 단위): Σ 1[ŷ_f = y_f^leak] / |{f : y_f^leak ≠ y_f}| (C11, after)
- joint: J_cell = (1/4N) Σ_family Σ_c 1[칸 c 정답]

## 규칙 예측기 결과 (실제 채점 코드, %)

| 시험 | 예측기 | J_cell | family 네 칸 모두 | LE | leaked | AC |
|---|---|---:|---:|---:|---:|---:|
| ms | 기준일 무시(항상 누출) | 87.6 | 50.5 | 100 | 100 | 0 |
| ms | C11에서 누출값도 정답도 아닌 답 | 75.0 | 0.0 | 100 | 0 | 100 |
| ms | C11에서 토글 기록을 항상 뺌 | 87.4 | 49.5 | 0 | 0 | 100 |
| rc | 기준일 무시 | 86.4 | 45.6 | 100 | 100 | 0 |
| rj | 기준일 무시 | 81.5 | 26.0 | 100 | 100 | 0 |
| rj | C11에서 토글 기록을 항상 뺌 | 75.0 | 0.0 | **100** | 0 | 100 |
| rt | 기준일 무시 | 87.7 | 51.0 | 100 | 100 | 0 |

## 고쳐야 하는 것

1. **LE는 누출이 아닌 오류도 누출로 센다** (`evaluation/factorial.py` L102–111, `paired_bootstrap.py` L81, `paper_tables.py` L76–77). 위 표 둘째 줄: 누출값을 한 번도 내지 않아도 LE = 100. 두 단계 방법의 C11 오류는 범위 단계의 과잉 삭제에서 나올 수 있는데(50번 §3) 지금은 그것도 "누출"이다. 고침: 표의 leak 열을 이미 계산되는 `leaked`로 바꾸고 LE는 보조로 둔다.
2. **rj에서는 LE의 전제가 깨진다.** after family 196개 전부에서 C10과 C11의 정답이 다르다(표기 없는 조문은 늦은 기록을 반영해야 함). 늦은 기록을 전혀 쓰지 않는 예측기가 LE = 100을 받는다. 50번의 rj 11.7 대 1.0은 누출이라고 읽을 수 없다. 고침: rj는 `leaked`와 "반영해야 하는 출력"의 정답률을 따로 낸다.
3. **joint가 문서와 다르고 바닥이 87%다** (`evaluate.py` L51–52, `paired_bootstrap.py` L79). 48번 §4는 "family 네 칸을 함께 본 joint"라고 적었지만 코드는 칸 평균이다. 기준일을 무시해도 81–88%다. 고침: family 단위 joint(네 칸 모두 정답, 바닥 26–51%)를 추가해 주 지표로 쓰거나, 본문에서 칸 평균이라고 적고 지름길 바닥을 표에 함께 낸다.
4. **신뢰구간이 seed 분산을 빼고 계산된다** (`paired_bootstrap.py` L88–91, L104). family만 복원 추출하고 seed 3개는 고정이다. Var(Ā − B̄) ≈ σ²_family/N + (σ²_A + σ²_B)/S 중 둘째 항이 없다. 모의실험(N = 496, seed 3개, 참 차이 0, 오류율 10%): seed 표준편차 0 / 1 / 2 / 3점에서 †가 붙는 비율 5.5 / 14.5 / 28.2 / 44.3%. 53번 §4의 "구간이 0을 포함하지 않으면 주 주장" 판정이 이 구간에 걸려 있다. 고침: 추출마다 seed도 복원 추출하고(몇 줄), seed별 차이 3개를 표 아래에 적는다.
5. **ms-test는 법령 4개이고 두 개가 95%다.** 지방자치법 530, 지방계약법 423, 보조금법 41, 행정기본법 9 (조문 712개). family 1,003개를 독립으로 본 구간은 "처음 보는 법령" 일반화에 대해서는 너무 좁다. rs도 같다. 고침: 법령별 행을 표나 부록에 내고, 주장을 "법령 4개의 조문 712개"로 적는다. 법령 수가 16개인 rc·rf, 판결 단위인 rj를 일반화 근거로 함께 쓴다.

## 고치면 좋은 것

6. **†가 방향을 말하지 않고 보정이 없다** (`paper_tables.py` L93–95, L144). SFT보다 나쁜 칸에도 같은 †가 붙는다. 시험 9개 × 방법 7개 × 모델 2개 × 지표 2개 ≈ 250번 검정이라 차이가 없어도 12개쯤 붙는다. 고침: 좋음/나쁨 표시를 나누고, 미리 정한 주 비교(ms 누출, 우리 대 SFT) 밖은 Holm 보정(33번 계획에 있었음).
7. **seed 수가 다른 평균이 표시 없이 섞인다** (`paper_tables.py` L53–60, L82). 실패한 seed가 있으면 2개 평균이 3개 평균처럼 나온다. 고침: 3개가 아닌 칸에 seed 수를 붙인다.
8. **본문 표에 반영 비용이 없다** (`paper_tables.py` L147–158). 표의 셋째 줄처럼 누출 0은 과잉 억제로도 얻는다. joint 칸 평균은 이를 12점만 깎는다. 고침: leak 옆에 `apply_cost`(이미 계산됨)를 둔다.
9. **잘린 프롬프트 수가 결과에 남지 않는다** (`llm.py` L149–151, `evaluate.py` L425–427). 긴 파일(rl-test)에서 기록이 잘려도 모델 오류로만 잡힌다. 고침: `summary["truncated"] = generate.truncated` 한 줄.
10. **쌍둥이 정답률만 채점 규칙이 다르다** (`paper_tables.py` L194 대 `evaluate.py` L50). 본 채점은 정답 필드만 보고, twins는 출력 dict 전체가 같아야 한다. 여분의 키가 있으면 한쪽에서만 오답이다. 고침: 같은 필드별 비교를 쓴다.

## 있으면 좋은 것

11. 답이 중간에 잘리면 `last_json`이 안쪽 객체를 집어 `unparsed`에 안 잡힌다(오답 처리는 맞음). 512 토큰 한도 확인(53번 §6) 때 `unparsed`만 보면 놓친다.
12. 표 1은 API 모델 150 family, 8B는 전체다. 같은 150 family로 맞춘 8B 행을 함께 낸다.

## 괜찮은 것

- 채점은 결정적이고, 부트스트랩의 점추정이 metrics.json과 같다(테스트). 방법 사이 짝짓기는 같은 family 위에서 한다.
- rs, rc, rf, rt, ms, mt의 after family 전부에서 C10과 C11의 정답이 같다. LE의 전제는 rj만 빼고 성립한다. ra는 `reversed` 하위 집합으로 처리돼 있다.
- 관련 테스트 31개 중 27개 통과, 4개는 이 작업공간에 합성 데이터가 없어서 난 오류다.

## 근거 문헌 (기억 기반, 서지 확인 필요)

- seed 분산: Reimers & Gurevych, EMNLP 2017; Bouthillier et al., MLSys 2021.
- 유의성 검정과 다중 비교: Dror et al., ACL 2018; Holm, 1979.
- 묶음 전체 정답(일관성) 지표: Gardner et al., Findings of EMNLP 2020 (contrast sets).

## 확인하지 못한 것

학습 코드, `admit.py`, `dllm.py`, 합성 JTD 경로, 프로브 세트, rk(KoLEG), 실제 실행 결과. 빌더의 정답 자체는 2×2 관계만 확인했다.

## 반영 (12/18, 커밋 31165ef)

1–12 모두 반영했다. 항목별 내용은 53번 §7. 모두 기존 predictions에서 다시 채점하므로 다시 학습할 것은 없다. 남은 것:
- 5는 코드(법령별 그룹, `paired_bootstrap.py --by-law`)만 했다. 본문 문장("법령 4개의 조문 712개", 일반화 근거 rc·rf)은 초안을 쓸 때 반영한다.
- 4의 seed 재추출은 seed 3개라 거친 근사다. 코드에 `shortcut:` 주석으로 남겼다.
- 6의 Holm 보정은 표 단위다. 미리 정한 주 비교(ms leaked, 우리 대 SFT)는 53번 §4 판정에서 따로 본다.
