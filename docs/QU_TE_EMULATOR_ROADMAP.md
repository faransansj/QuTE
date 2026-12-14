# QuTE Emulator Research and Phase Plan

## Direction and status

**Status: proposed follow-up plan; all phases below are pending.** This document specifies
work, required evidence, decision rules, and conditional claims. It neither reports new
results nor authorizes training, corpus generation, sealed access, or QPU execution.

**Research question:** Can a learned execution backend answer repeated requests from a
restricted quantum-workload family at a declared task error, with useful coverage and
lower total cost than the best applicable simulator, while abstaining or falling back
on unsupported or unreliable requests?

QuTE is not an EDA optimizer or a universal quantum simulator. QAOA is an initial benchmark
family, not its product identity. The backend contract is:

```text
circuit + execution request + policy
    -> counts/observables + uncertainty/envelope status + route + resource/provenance metadata
```

This mutable execution plan sits under the unchanged [North Star](QU_TE_NORTH_STAR.md),
[Roadmap v1.0](QU_TE_ROADMAP.md), and [research governance](QU_TE_RESEARCH_GOVERNANCE.md).
Do not edit hashed canonical documents, frozen protocols/results, or consumed authorization
records to implement this plan. Each new phase must complete the ten-question
[proposal gate](templates/RESEARCH_PROPOSAL_GATE.md), select exactly one classification,
freeze thresholds and untouched evaluation sets, and obtain the required approval.
Classifications below are recommended scopes, not approved proposals.

## Starting evidence and unresolved questions

- R1 Gate4 reports `LEARNABILITY-BLOCKED`: semantic pair AUROC about 0.580–0.591,
  fixed-threshold balanced accuracy about 0.548–0.558, and within-class ordering about
  0.709–0.719. This suggests some relative signal, not reliable general operator semantics.
  The older preflight `NOT_RUN` summary is not the latest evaluation outcome.
- The initial six-qubit emulator pilot improved median TVD over uniform sampling
  (0.2709 vs 0.3728) but was about 178 times slower than its exact reference. Feasibility
  passed; practical speed/cost did not. It had no finite latency break-even.
- M3 v13 records a pass under its original gates and approximately 24 ms warm 4096-shot
  latency at 24Q. Its distribution validation needs correction: TVD checks only zero-angle
  parameter index 0; cycle calibration/validation content repeats despite different seeds;
  robustness indices wrap modulo 16; inherited checkpoint/data lineage needs auditing.
- In the saved robustness rows, 15/192 exceed ZZ MAE 0.05 although aggregate gates pass.
  Aggregate success is not a guarantee for every request. Marginal MAE is a weak standalone
  metric for the globally bit-flip-symmetric MaxCut family, and energy/ZZ metrics overlap.
- Circuit IR, Qiskit adapters, and smoke-path `ABSTAIN` already exist. Reuse
  `src/qute_r2/circuit_ir.py`, `qiskit_adapter.py`, and `qpu_smoke.py`; IR gate support
  does not imply neural-model support.

Historical evidence remains historical. Corrected evaluation requires a new protocol
version and new untouched data, not retroactively changing v13's recorded verdict.

## Independent hypotheses and claim boundaries

- **H-S — semantics (R1):** the representation preserves equivalence across unseen syntax
  while separating the declared non-equivalent controls. R1 v1 far/matched negatives
  cannot establish fine-grained near-operator discrimination.
- **H-D — execution accuracy (M3 successor):** one frozen model approximates the declared
  output task on unseen in-envelope workloads, beyond trivial/simple controls.
- **H-R — runtime reliability:** calibrated selection plus fallback controls task error
  at useful neural coverage on the declared request distribution.
- **H-C — amortized value:** teacher/training, deployment, routing, and fallback costs are
  recovered within the intended reuse horizon while H-D/H-R accuracy constraints hold.

None implies all the others. R1 failure does not rule out narrow distribution emulation;
M3 speed does not prove operator understanding. Exact unitarity by construction does not
prove that the predicted unitary is the correct one. Matching noisy QPU output does not
prove ideal quantum correctness.

## Common preregistration and scorecard

Before fresh final evaluation, freeze:

- Workload family, width/depth/angle/gate/topology envelope, initial state, measurement
  basis, output task, shots, precision, and inference resource bounds.
- Content- and lineage-audited development/calibration/validation/final splits; distinguish
  in-envelope interpolation from parameter/topology/depth/width OOD. R1 additionally
  requires operator-equivalence-class isolation, not merely distinct circuit bytes.
- Primary task-error tolerance `epsilon_task`, tail/failure allowance `alpha`, minimum
  useful neural coverage `coverage_min`, baseline-improvement margin `delta`, and target
  reuse horizon `N_use`. Values must be justified by the application and frozen before
  results; this plan deliberately does not recycle permissive pilot gates as certification.
- Methods, model-selection/tuning budget, sample size/precision rationale, seeds, and
  one-time held-out analysis. Multiple candidate/protocol revisions use development data;
  opening a final set consumes it for future confirmatory use.
- Best applicable simulator reference, simple learned/uniform controls, common hardware
  and thread policy, cold/warm timing definitions, and accuracy-matched output contracts.
- Circuit/class-level uncertainty and stratified family/depth/width reporting. Training
  seeds measure training variation; shots and folds are not independent circuit families.

**Accuracy:** exact TVD/Hellinger on tractable nontrivial circuits; finite-shot uncertainty
when using samples; observable, marginal, and correlation errors; median/tail/worst-case
within the evaluated sample. Do not call sparse empirical TVD an accurate full-distribution
estimate at large widths without sufficient sampling evidence.

**Runtime:** neural coverage, false acceptance of high-error/OOD requests, abstention,
final routed task error, simulator/QPU calls avoided, cold/warm latency, throughput,
absolute/incremental memory, teacher/training cost, and end-to-end break-even.

Until the envelope, error/cost thresholds, and untouched data are approved, confirmatory
execution is blocked. A unit-test pass cannot substitute for these declarations.

## Phase map

| Phase | Question | Required output | Decision enabled |
|---|---|---|---|
| P0 | Can the evaluation be trusted? | Corrected content/angle/metric audit | Start a new evaluation, not upgrade v13 |
| P1 (R1 lane) | Is operator-semantic learning viable? | Bounded diagnostic + class-held-out evidence | Retain/revise semantic representation |
| P2 (emulator lane) | Is the restricted output approximation useful? | Frozen nontrivial accuracy study | Certify a narrow candidate envelope |
| P3 | Can the runtime control failures? | Coverage-risk/fallback study | Expose a bounded backend contract |
| P4 | Does reuse pay for the approximation? | Accuracy-matched total-cost frontier | Establish or reject practical value |
| P5 | Which claim transfers beyond development? | Untouched confirmation and optional new-family/QPU study | Publish bounded execution capability |

## P0 — Repair evaluation contracts and establish a fresh evidence boundary

Recommended proposal scope: **ALIGNED_BENCHMARK**.

**Work**
- [ ] Restore a working local runtime and record environment versions. The review machine
  could not import PyTorch because `libstdc++.so.6` was unavailable; fix the environment
  without changing scientific gates or pretending skipped payload checks reproduced results.
- [ ] Separate provenance IDs from execution-content hashes. Audit calibration, full,
  targeted, validation, robustness, and inherited-checkpoint training data for actual
  repeated edges/gates/angles/measurement semantics. Cycle graph seeds are not distinct graphs.
- [ ] Reject out-of-range parameter indices or generate enough points; regression-test
  stored indices against actual angles. Stop silent `[13,17,19,23] -> [13,1,3,7]` wrapping.
- [ ] Use multiple frozen nonzero-angle exact-checkable TVD cases across families/depths;
  keep the Sobol origin as a sanity control, not the distribution-accuracy gate.
- [ ] Require verified unique corpus counts, teacher-data hashes/configuration on reuse,
  checkpoint lineage, required robustness evidence, and metric completeness. A `full`
  stage label is not proof of a 10,000-unique-circuit training set.
- [ ] Reconcile R1 user-facing status and scoring definitions with existing Gate4 results.
  Resolve the protocol's threshold-free wording versus the executable fixed-0.5 / 0.55
  learnability check in a new contract before rerunning; do not retune to rescue old results.

**Required artifacts:** content/lineage overlap report; angle-coordinate audit; metric and
status dictionary; regression results; new protocol/split manifest; missing-payload ledger.

**Gate / failure action:** no unexplained prohibited overlap, coordinate mismatch, or missing
required evidence; all new checks detect deliberately bad fixtures. Old data with unknown
lineage cannot become untouched holdout merely by changing its hash or namespace.

**Inference and conditional claim:** “The new evaluation measures its declared workload
without the identified coverage/identity errors.” This is measurement validity, not model
accuracy. If lineage cannot be established, rebuild a separately authorized dataset.

**Verification:** add regressions, then run
`uv run pytest tests/test_m3_exact_regime.py tests/test_m2_profiling.py tests/test_r1_gate4.py`.

## P1 — Diagnose and establish semantic learnability (independent R1 lane)

Recommended proposal scope: **ALIGNED_CORE** for the bounded representation study;
any separate benchmark redesign needs its own proposal and classification.

**Work**
- [ ] On separately authorized development-only data, test tiny-set overfit and one rewrite
  family at shallow depth before scaling data or model size. Check labels, loss, gradients,
  input encoding, and exact-unitarity constraints before attributing failure to capacity.
- [ ] Compare a syntax baseline, the current learned operator representation, and exact
  operator oracle on identical class-grouped splits. Keep supervision budgets explicit.
- [ ] Report global AUROC, fixed/frozen-threshold balanced accuracy, within-class ordering,
  process fidelity, positive consistency, negative separation, and rewrite/depth breakdowns.
  Name process fidelity accurately: `|Tr(U^dagger V)|^2 / d^2`; it is not state accuracy.
- [ ] Use bounded, preregistered representation/supervision ablations to identify causes.
  Select a candidate on development data, then evaluate new held-out operator classes and
  declared unseen rewrite forms. Quantify class-level uncertainty and seed sensitivity.
- [ ] Retain R1 v1's matched far-negative scope. Near-operator discrimination requires a
  separate versioned negative-distance/difficulty contract and fresh evaluation sets.

**Required artifacts:** overfit/optimization diagnostic; supervision-matched ablation table;
class-held-out semantic scorecard; error taxonomy; candidate or no-learnability verdict.

**Gate / failure action:** tiny-set sanity succeeds and the frozen semantic criteria are
met beyond syntax controls on fresh classes with declared uncertainty. If only within-class
ordering improves, claim relative consistency only. If optimization sanity fails, repair
training first; if generalization fails, revise the representation on development data.
Do not generate a full scientific corpus just to compensate for a failed pilot gate.

**Inference and conditional claim:** “This representation learns the declared equivalence
and control distinctions beyond the tested syntactic shortcuts.” No universal operator
semantics, composition guarantee, or fine-grained discrimination claim follows automatically.

**Verification:** add regressions, then run
`uv run pytest tests/test_r1_corpus.py tests/test_r1_gate4.py tests/test_r1_operator_semantic_protocol.py`.

## P2 — Verify nontrivial restricted output emulation (M3 successor lane)

Recommended proposal scope: **ALIGNED_CORE**.

**Work**
- [ ] Start with the existing model and corrected evaluation; do not enlarge it by default.
  Freeze one restricted family/envelope and keep its output task explicit: samples,
  selected observables, or both. A good observable predictor is not automatically a sampler.
- [ ] Compare uniform, independent-bit, simple observable-regression/autoregressive controls,
  the frozen neural candidate, and exact/MPS references as appropriate to each task.
- [ ] Evaluate nonzero-angle cases, unseen graphs and angle regions, and stated width/depth
  strata. Separate repeated controls from new-content and topology/generalization evidence.
- [ ] Report distribution error where exact validation is affordable, higher-order/output
  checks appropriate to the task, energy and ZZ errors, and failure tails. Marginal agreement
  alone is insufficient for bit-flip-symmetric workloads; energy can hide correlation errors.
- [ ] Train new candidates only after an approved bounded hypothesis/ablation, with data and
  checkpoint lineage retained. Record offline cost from the beginning, even before P4.

**Required artifacts:** frozen checkpoint and supported-envelope manifest; content-disjoint
accuracy table; baseline deltas and intervals; tail/failure atlas; teacher/training cost log.

**Gate / failure action:** the primary task tolerance and baseline-gain criterion pass on
fresh in-envelope validation with declared tail limits. If only observable metrics pass,
restrict the output claim/API accordingly; do not relabel it distributional correctness.
If tails or nontrivial TVD fail, narrow the envelope or iterate on development data under a
new approved evaluation, not by reopening the same final set.

**Inference and conditional claim:** “A frozen model approximates the stated outputs on
unseen workloads within this envelope and error budget.” No outside-envelope, arbitrary
circuit, quantum-advantage, or speed/cost claim is established by this phase alone.

**Verification:** add regressions, then run
`uv run pytest tests/test_m3_exact_regime.py tests/test_qute_r2_pilot.py tests/test_m2_profiling.py`.

## P3 — Turn a candidate model into a bounded, abstaining runtime

Recommended proposal scope: **ALIGNED_RUNTIME**.

**Work**
- [ ] Reuse the IR/adapters. Enforce syntactic and neural-envelope validation on every entry
  point, including direct `Workload` calls: family, width, depth, angles, initial state,
  measurement/output request, shots, and parameter/edge validity.
- [ ] Fit any confidence/risk selector on separate calibration data; freeze it before
  measuring risk versus neural coverage. A known-envelope check is not calibrated uncertainty.
- [ ] Test boundary, malformed, supported, and deliberately shifted request families.
  Measure accepted-request error and high-error false acceptance, not just OOD label accuracy.
- [ ] Provide explicit abstention/resource-bounded simulator fallback, route metadata, and
  cost accounting. Unsupported requests must never silently look like validated inference.
- [ ] Never automatically submit a QPU job. If no permitted reference route fits the
  resource budget, return a declared refusal rather than an unqualified neural answer.

**Required artifacts:** supported contract; coverage-risk curve with uncertainty;
calibration/shift evaluation; fallback/refusal logs; API and route regression evidence.

**Gate / failure action:** task risk meets `epsilon_task`/`alpha` at or above approved
`coverage_min`, including the final routed output. Report evaluated-domain guarantees only.
If low risk requires near-zero coverage or excessive fallback, reliability may be feasible
but useful neural deployment has not been established; reduce scope or reject that regime.

**Inference and conditional claim:** “On the declared request distribution, the runtime
achieves the reported accuracy/coverage by accepting, abstaining, and falling back.”
Do not claim universal OOD detection or unobserved worst-case guarantees.

**Verification:** extend existing IR/backend tests with route assertions, then run
`uv run pytest tests/test_circuit_ir.py tests/test_m3_exact_regime.py tests/test_qute_r2_pilot.py`.

## P4 — Measure accuracy-matched amortized utility

Recommended proposal scope: **ALIGNED_BENCHMARK**.

**Work**
- [ ] Compare the complete routed service with the strongest applicable statevector,
  MPS/TN, or structure-aware method on identical frozen requests, shots, precision policy,
  hardware, threads, and task accuracy. Include batching and request-mix effects.
- [ ] Measure cold/model-load and warm latency, aggregation, routing, fallback, throughput,
  absolute and incremental memory, and p50/p90/p95 latency where sample size supports them.
  Synchronize accelerator work if used; host dispatch timing is not device execution time.
- [ ] Include actual teacher generation, unsuccessful permitted tuning trials, training,
  calibration/certification, packaging, and deployment costs. Report time, money, and energy
  separately when available; do not mix CPU seconds and GPU dollars in one break-even ratio.
- [ ] Estimate saved reference calls and total cost at realistic reuse counts within the
  model's valid lifetime. Include refresh/retraining and drift checks if the workload changes.

Use one consistent cost unit and report the assumptions:

```text
C_base(N) = C_base_setup + N * c_base
C_qute(N) = C_offline + C_deploy + N * c_route
c_route includes neural work, selection, fallback, and aggregation actually incurred.

N_break_even = max(0, C_offline + C_deploy - C_base_setup) / (c_base - c_route)
              only when c_base > c_route; round up for integer requests.
```

If the marginal saving is nonpositive, there is no amortization crossover from a positive
offline premium. If setup is cheaper but marginal cost is worse, report the finite favorable
range rather than claiming increasing reuse will help. Prefer measured cost curves when
batching/concurrency makes the linear approximation invalid.

**Required artifacts:** paired accuracy-cost frontier; raw timing/cost logs; coverage/fallback
accounting; break-even interval/sensitivity study; useful-region or no-value decision.

**Gate / failure action:** accuracy/coverage constraints hold and supported total-cost saving
occurs within approved `N_use`, with uncertainty and unfavorable cases included. If not,
reject H-C for that regime even if warm neural inference is fast. Historical M2/M3 timing
ratios are planning evidence, not a replacement for this paired experiment.

**Inference and conditional claim:** “At this task error and request mix, reuse above the
measured crossover reduces reference calls and/or total cost.” Distinguish latency, memory,
and monetary wins; one does not automatically imply the others.

**Verification:** regression-test accounting and profiling via
`uv run pytest tests/test_m2_profiling.py tests/test_m3_exact_regime.py`;
actual performance claims additionally require the separately approved frozen measurement run.

## P5 — Confirm and expand one boundary at a time

Recommended scope for simulator-side confirmation: **ALIGNED_BENCHMARK**. Any later learned
hardware-response/noise study needs a separate **ALIGNED_HARDWARE_TWIN** proposal, not two
classifications on one proposal.

**Work**
- [ ] Freeze the candidate model, selector, fallback policy, budgets, targets, and analysis,
  then evaluate new untouched workloads with independent reproduction where feasible.
- [ ] Publish success and failure strata, lineage, seeds, cost/error/coverage intervals,
  supported claims, and explicit non-claims. A replay on the development set is not confirmation.
- [ ] Expand one dimension at a time (topology, angles, depth, width, or gate family) only
  after a new proposal and calibration/validation boundary. Bell/GHZ/Clifford/rotation or
  external benchmark subsets test the envelope; the current model must abstain when unsupported.
- [ ] If separately approved, run sparse frozen QPU smoke with independent QuTE-vs-ideal,
  QPU-vs-ideal, and QuTE-vs-QPU comparisons. Record queue, wall time, raw counts, and calibration.
  Circuit execution alone does not establish neural support for every smoke circuit.

**Required artifacts:** untouched confirmation report; reproducibility package; capability
and limitation card; optional new-envelope study or explicitly descriptive QPU appendix.

**Gate / failure action:** preserve the supported restricted claim only if confirmation
meets the frozen accuracy, coverage, and cost criteria. Failed expansion leaves the old
validated boundary unchanged; do not redefine success after observing the new test.

**Target claim, conditional on evidence:** “QuTE provides a verified approximate execution
backend for the declared workload family, with measured error/coverage and reduced total
cost or reference calls over the specified reuse regime.” Append R1 semantic claims only
if separately supported. Never claim a universal simulator, QPU replacement, ideal accuracy
from noisy-QPU agreement, or an EDA optimization contribution.

**Verification:** `uv run python scripts/verify_qute_anchor.py` and `uv run pytest`, plus the
separately approved held-out study. Offline tests and docs never authorize hardware access.

## Sequencing, ownership, and stopping rules

- P0 → P2 → P3 → P4 → P5 is the restricted emulator execution lane.
- P0's relevant contract repairs → P1 is the independent R1 semantic lane. It may proceed
  alongside P2 with separate data and approvals. P1 is required for a semantic-generalization
  claim, not an artificial prerequisite for a narrow sampling surrogate.
- Start P4 cost instrumentation during P2; final utility conclusions wait for P3's accepted
  error/coverage policy. Do not spend on a larger model before locating an actual failure.
- Benchmark owns evidence; Core owns representation/inference; Runtime owns envelope,
  selection/fallback, and accounting. These are responsibilities, not a request for new packages.
- No full scientific corpus, sealed generation/access, QPU submission, or large training run
  follows automatically from this plan. Missing payloads/approvals remain explicit blockers.
- Reuse existing modules and tests before introducing abstractions. The separate EDA projects
  may supply verified workloads, but QuTE's purpose remains execution, not circuit optimization.

Existing test suites must receive the new regression assertions before their passing counts
as phase verification. Report skipped integrity checks separately; they do not reproduce
missing datasets/checkpoints. Keep all frozen/historical evidence and canonical anchor hashes.
