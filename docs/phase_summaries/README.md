# Phase Summaries

각 phase의 **한 문서 요약** 모음. 원본 실험 리포트와 artifacts는
`archive/cc-nqe-p1-p4.8` 브랜치에 보존되어 있다:

```bash
git show archive/cc-nqe-p1-p4.8:artifacts/cc_nqe_p4_8/P4_8_FINAL_REPORT.md
```

## 요약 문서 목록

| Phase | 요약 문서 | 원본 (archive 브랜치) | 상태 |
|---|---|---|---|
| CC-NQE P1–P4 | [cc_nqe_p1_p4.md](cc_nqe_p1_p4.md) | `artifacts/cc_nqe_p1_p4/REPORT.md` | SEALED |
| CC-NQE P4.5 | [cc_nqe_p4_5.md](cc_nqe_p4_5.md) | `artifacts/cc_nqe_p4_5/REPORT.md` | XPU-BLOCKED (미실행) |
| CC-NQE P4.6 | [cc_nqe_p4_6.md](cc_nqe_p4_6.md) | `artifacts/cc_nqe_p4_6/P4_6_FINAL_REPORT.md` | SEALED |
| CC-NQE P4.7 | [cc_nqe_p4_7.md](cc_nqe_p4_7.md) | `artifacts/cc_nqe_p4_7/P4_7_FINAL_REPORT.md` | SEALED |
| CC-NQE P4.8 | [cc_nqe_p4_8.md](cc_nqe_p4_8.md) | `artifacts/cc_nqe_p4_8/P4_8_FINAL_REPORT.md` | SEALED-PARTIALLY-SUPPORTED |
| AB Confirmatory | [ab_confirmatory.md](ab_confirmatory.md) | `artifacts/cc_nqe_ab_confirmatory/` | COMPLETED |
| QPU Validation | [qpu_validation.md](qpu_validation.md) | `artifacts/qute_qpu_validation/` | COMPLETED (6Q/12Q/24Q) |

## 작성 규칙

- 요약 문서는 **요약만** 담는다. 원본을 대체하지 않는다.
- 각 요약은: (1) 질문, (2) 방법 한 줄, (3) 핵심 결과, (4) 판정, (5) 후속 조치 순.
- 판정 문구는 원본의 sealed verdict를 그대로 인용한다 (의역 금지).
- 원본 경로와 commit hash를 반드시 표기한다.
- 미작성 문서는 아래 스텁 상태로 두고 `SUMMARY_STUB` 마커를 유지한다.

참고: P4.5–P4.8의 판정 리포트/verdict JSON은 anchor 증거로 `governance/`가 요구하므로
main에도 유지된다 (`artifacts/cc_nqe_p4_*/`). 나머지 원본 전체는 archive 브랜치에 있다.
