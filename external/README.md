# 외부 저장소

`sh scripts/fetch_external.sh --with-references`는 아래 10개 프로젝트를 `external/repos/<이름>/`에 준비한다. 데이터만 필요하면 `sh scripts/fetch_external.sh`로 GitHub 배포 데이터의 저장소 3개와 Hugging Face 파일을 가져올 수 있다. 합성 TimelineGen 실행은 SOOK 단독으로 가능하다. 전체 커밋 SHA는 [source lock](../configs/sources.lock.json)에서 확인할 수 있다.

| 로컬 이름 | 고정 커밋 | 현재 용도 | 공식 저장소 |
|---|---|---|---|
| `prism_edit` | `23d1a021cfe5` | TimeConflict factual/fictional 데이터, 원본 model-editing 코드 | [CheerCHuang/PRISM-Edit](https://github.com/CheerCHuang/PRISM-Edit) |
| `memconflict` | `ec51d5d36e87` | 최종 JSONL, 세션 충돌 평가 코드 | [TaoZhen1110/MemConflict](https://github.com/TaoZhen1110/MemConflict) |
| `atoke` | `a1b42e34e413` | EE·SE·ME 시간 지식 편집 데이터 | [Arvid-pku/ATOKE](https://github.com/Arvid-pku/ATOKE) |
| `minteval` | `3dd82be34f4b` | 다중 목표 간섭 평가 코드. 실제 데이터는 Hugging Face에서 수집 | [amy-hyunji/MINTEval](https://github.com/amy-hyunji/MINTEval) |
| `longmemeval` | `9e0b455f4ef0` | 세션 검색 프로토콜·평가 코드. S 데이터는 Hugging Face에서 수집 | [xiaowu0162/LongMemEval](https://github.com/xiaowu0162/LongMemEval) |
| `memoryagentbench` | `538026089d1a` | 4개 평가 영역과 원본 채점기 | [HUST-AI-HYZ/MemoryAgentBench](https://github.com/HUST-AI-HYZ/MemoryAgentBench) |
| `transmem` | `1d7cab87015c` | 상태 전이를 명시하는 검색 비교군 소스. 저자 실험은 Qwen·BGE-M3·Neo4j 서비스 필요 | [Aries-chen/TransMem](https://github.com/Aries-chen/TransMem) |
| `gnm` | `cfdff746af75` | 자연어 지시로 제어하는 neural memory 참고 | [maxbennett/Generalized-Neural-Memory](https://github.com/maxbennett/Generalized-Neural-Memory) |
| `memory_r1` | `f5ca10a45a08` | 강화학습 기반 기억 관리 참고 | [yansikuan/memory-r1](https://github.com/yansikuan/memory-r1) |
| `memo` | `a679d322cf77` | 지식을 별도 기억 모델에 SFT로 넣는 방식(파라메트릭 팔) 참고. 같은 이름의 연상 기억 프로젝트(humancentricart/MeMo)와 다르다 | [arunv3rma/MeMo](https://github.com/arunv3rma/MeMo) |

각 clone에서 upstream README와 라이선스를 확인할 수 있다. SOOK의 초기 데이터 수집은 외부 프로젝트의 학습 패키지를 설치하거나 유료 모델 서비스를 호출할 필요가 없다.
