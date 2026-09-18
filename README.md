# QuTE

QuTE (Quantum Transformation Emulator) explores reusable neural representations of quantum transformations.

## Project direction

QuTE compiles restricted, verified quantum workloads into physics-constrained neural execution backends on classical AI hardware, with uncertainty/OOD detection and simulator or QPU fallback. It is not an arbitrary quantum simulator or a physical quantum computer.

**Compile quantum workloads into verified neural execution backends.**

Start with the [Project Anchor](PROJECT_ANCHOR.md) and [full North Star](docs/QU_TE_NORTH_STAR.md). Current sealed status is **P4.8 partially supported**: recurrent evidence is qualified, composition consistency is not supported, candidate roles remained frozen, and no formal significance is claimed. Immediate coordinated programs are **R1 Operator-Semantic Benchmark** and **M1 Workload Emulator MVP**. Every new phase must pass the [Research Proposal Gate](docs/templates/RESEARCH_PROPOSAL_GATE.md).

## Archive layout

Completed CC-NQE phases (P1–P4.8, AB confirmatory, QPU validation) are preserved on the
[`archive/cc-nqe-p1-p4.8`](https://github.com/faransansj/QuTE/tree/archive/cc-nqe-p1-p4.8) branch with full
code, artifacts, reports, and tests. This branch carries only the active programs.
Phase summaries (some pending) live in [docs/phase_summaries/](docs/phase_summaries/README.md).

## Active programs

### R1 operator-semantic benchmark

R1 v1 evaluates representation consistency across syntactically different but equivalent four-qubit circuits and basic discrimination against clearly non-equivalent matched controls. **R1 v1 does not certify fine-grained near-operator discrimination.** A hard-negative benchmark requires a separate protocol version.

The execution order is capacity → cross-process reproducibility → pilot → evaluation/power freeze → full planner → scientific-development corpus. Pilot, scientific-development, and sealed payload generation require separate authorization.

Four canonical preflight entry points live under `artifacts/r1_operator_semantic_benchmark/preflight/`:

- `capacity_report.json`
- `reproducibility_report.json`
- `pilot_viability_report.json`
- `preflight_evidence.json`

Detailed coordinate ledgers remain subordinate to those reports. Core modules: `r1_corpus.py`, `r1_gate4.py` (importing the shared `cc_nqe` package under `src/cc_nqe/`, retained as an R1 dependency).

### M1 / R2 amortized backend (M2 profiling · M3 exact regime · QPU smoke)

- Emulator pilot: `qute_r2_pilot.py`, `run_qute_r2_pilot.py`; package: `src/qute_r2/`.
- M3 exact-regime scale gate (live protocol: [V13](docs/M3_EXACT_REGIME_PROTOCOL_V13.md), [report](docs/M3_EXACT_REGIME_REPORT.md)); config `configs/r2/m3_exact_regime_scale_gate_v13.yaml`.
- QPU smoke protocol: [QPU_SMOKE_PROTOCOL_V1.md](docs/QPU_SMOKE_PROTOCOL_V1.md), CLI `qute-qpu-smoke`.

## Completed phases (archived)

| Phase | Verdict | Summary |
|---|---|---|
| CC-NQE P1–P4 | sealed feasibility | [cc_nqe_p1_p4.md](docs/phase_summaries/cc_nqe_p1_p4.md) |
| CC-NQE P4.5 | XPU-BLOCKED (not run) | [cc_nqe_p4_5.md](docs/phase_summaries/cc_nqe_p4_5.md) |
| CC-NQE P4.6 | screening done | [cc_nqe_p4_6.md](docs/phase_summaries/cc_nqe_p4_6.md) |
| CC-NQE P4.7 | C1 general-purpose | [cc_nqe_p4_7.md](docs/phase_summaries/cc_nqe_p4_7.md) |
| CC-NQE P4.8 | SEALED-PARTIALLY-SUPPORTED | [cc_nqe_p4_8.md](docs/phase_summaries/cc_nqe_p4_8.md) |
| AB confirmatory | completed | [ab_confirmatory.md](docs/phase_summaries/ab_confirmatory.md) |
| QPU validation | 6Q/12Q/24Q preflight | [qpu_validation.md](docs/phase_summaries/qpu_validation.md) |

Full reports: `git show archive/cc-nqe-p1-p4.8:<original path>` (see [phase_summaries README](docs/phase_summaries/README.md)).

## Development

```bash
uv sync --extra profiling --extra qpu --group dev
uv run pytest
```
