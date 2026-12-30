# Changelog

All notable changes to **Prime-Base Intelligence (`pbi-v2`)** are documented in this file following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

---

## [2.1.0] - 2026-12-30

### Added — Air-Gapped Consilience Judge & Closed-Loop `OpenCI -> OpenDC -> OpenDI -> OpenGI` Promotion Pipeline
- **Consilience Judge Stack in `opendc` ([`src/opendc/consilience_judge.py`](src/opendc/consilience_judge.py)):** Ported `ConsilienceLLMJudge`, `HuggingFaceConsilienceJudge` (`Qwen/Qwen2.5-0.5B`), `APIConsilienceJudge` (Gemini/OpenAI), `DeterministicTestMockJudge`, `JudgeTurnPayload`, `JudgeScore`, `JudgeWorkerConfig`, `PartnerDelegationCertificate`, `ConsilienceReport`, `ConsilienceRouter`, `strict_live_judge=True` enforcement, and `BackgroundConsilienceExecutor` (supporting separate OS background process execution via `multiprocessing` `spawn`, plus async dispatch and `OpenDCGovernor.flush_background()`), with `torch`/`transformers` strictly confined to `opendc`.
- **Extended `prime_bus` Wire Schemas & Air-Gap ACL:** Added `ConsilienceJudgeVerdict` and `CuratedTurnPush` wire dataclasses and extended `L4FrictionEvent` in [`src/prime_bus/schemas.py`](src/prime_bus/schemas.py); added read-only `L3_SNAPSHOT_READ_REQ` on `OPENDC -> OPENDI` while preserving **zero** direct `OPENCI -> OPENDI` writes and **zero** `OPENCI -> OPENGI` routes, plus Theorem 7B validation on both `L4FrictionEvent` and `CuratedTurnPush` in [`src/prime_bus/acl.py`](src/prime_bus/acl.py).
- **End-to-End Closed-Loop Promotion & Cache Refresh:**
  - `OpenCIClient.promote_observation(...)` & `sync_promoted_entry(...)` in [`src/openci/client.py`](src/openci/client.py) route `OpenCI` observations strictly through `OpenDC` (`BackgroundConsilienceExecutor`) to `OpenDI` and `OpenGI`.
  - `OpenDIEngine` ([`src/opendi/engine.py`](src/opendi/engine.py)), [`src/opendi/mass_store.py`](src/opendi/mass_store.py), and [`src/opendi/synthesis_branches.py`](src/opendi/synthesis_branches.py) evaluate judged `CuratedTurnPush` turns (`0/11 -> 11/11`, Corollary 4.1 CAKI erosion & recovery, Blind-Man friction, topic delegation), verify structural candidates with `OpenGI`, enforce strict Human `Ê` Sign-Off + `L4 CAKI > L3 CAKI` + `Reg` closure, crystallize immutable `L3` anchors while archiving superseded `L3` domain anchors, and push stratified `epoch <= t - 1` snapshots to `OpenGI`.
  - `OpenGIEngine` ([`src/opengi/engine.py`](src/opengi/engine.py)) persists its attached bus and automatically emits `PrimeConfigEvolutionDelta` / `HumanSignOffRequest` telemetry to `OpenDC` upon stratified `v_k -> v_{k+1}` evolution, returning `ReadOnlyMemoryEntry` projections for `< 1 ms` `FAST_PATH_EXACT` cache hits in `OpenCI`.
- **Gate 7 Verification Suite ([`tests/test_gate7_ci_to_di_gi_consilience_promotion.py`](tests/test_gate7_ci_to_di_gi_consilience_promotion.py)):** Added `4` deterministic offline tests (`strict_live_judge`, separate OS process + async flush + Air-Gap ACL + Theorem 7B, Corollary 4.1 erosion/recovery + Blind-Man friction, and full `11/11` `L4 -> L3` graduation + `OpenGI` evolution + `< 1 ms` `OpenCI` cache refresh) plus `1` `@pytest.mark.live_hf` separate-process `Qwen/Qwen2.5-0.5B` end-to-end test (`0` `FutureWarning`s).

---

## [2.0.0] - 2026-12-29

### Architecture Overhaul (`v1.3.0 -> v2.0.0`)
- **Decoupled 7-Package Monorepo DAG:** Replaced the single monolithic `AGIOS` loop in `v1.3.0` (`Prime-Base-Intelligence`, left untouched) with an AST-enforced bottom-up DAG: `pbi_kernel -> prime_bus -> {opengi, opendi, openci} -> opendc -> domains` (`domains` strictly `OpenCI`-facing).
- **`8x11` Consilience Standard `v1.4`:** Upgraded macro equilibrium from `7x11` (`v_inf = 0.9050`) to all 8 Pillars `P1–P8` (`N_eff = 8`, `gamma_dom = 0.015`, `v_inf = 1 / 1.12 = 0.8929`, `U_strict = 0.9841`), clearing `110/110` positive Blind-Man KKT pairs (`min >= 0.001109`) and `0/300` sub-`0.90` bifurcation false passes.
- **Tiers 1–4 Orthogonal to MCE `L0–L4`:** Added Tier 4 (`REQUIREMENT_SCOPED`) with zero Tier 2/3 rigidity and zero weakening of Tiers 1–3 guarantees across `Who`, `Should/Ought`, `Why`, and `What if`.

### Added
- **`prime_bus` (`Conceptual Prime Cross-Domain Analogy Bus`):** Typed `PrimeAnalogyPacket` ($\varphi + \text{Reg}$ residuals), `epsilon = 0` exact fast-path (`< 1 ms`), `9/9` `O/J/P` malformed-packet rejection, `100%` scalar-collision blocking across `100` collision pairs (`cos >= 0.999875`), hard transport-level Air-Gap ACL rejecting `100%` of direct `OpenCI -> OpenDI/OpenGI` writes, and pluggable `InProcessBus`, `MultiprocessIPCBus`, and `HTTPJSONBus` transports.
- **`opengi` (Tier 1 — Complexity $c$):** 8-Pillar `L0–L1` immutable cold-start seed (`v_0`), bounded `SymPy`/`BoundedSymbolicSolver`, `VerifiedKnowledgeOracle` / `EnoughThinkingOracleController` (`STOP_CORROBORATED` vs `HALT_MISSING_INFO`), and dynamic versioned Conceptual Prime evolution (`v_0 -> v_1 -> v_2`) reading strictly stratified immutable `epoch <= t - 1` `L2–L3` `OpenDI` snapshots.
- **`opendi` (Tiers 2–3 — Mass $m$):** 11-question synthesis over `MCEMassStore` (`L2–L3`) and `L4SynthesisLedger` (`0/11 -> 11/11` progression), `TwoSpeedConfirm` fast confirmation, and `O(K)` `SuperPositionMCETrainer` over `FrozenMCESuperCluster` primitives for new-knowledge composition.
- **`opendc` (Executive Governor — Entropy $e$ / $\mathrm{Def}(\Omega)$):** `AirGapFirewall` (`Theorem 7B` `100%` `AI_GENERATED` loop rejection + `Corollary 4.1` quarantine), `BranchingGovernor` (`P-19/P-20/Theorem D`), **Dual-Layer HF Mask** (`OuterHFMask` + `InnerTokenMask` hosting `ClusteredLMHeadQCA`, `Direct Grammar Projection`, `Sparse FDSA`, graded Curry–Howard, `PGSA`, `DIEPT`, and `Actualizer`), and sole `HumanSignOffAuthority` SSOT (`human_signoff_required=False` prototype default with explicit audit flag; `True` for strict production sovereignty).
- **`openci` (Tier 4 — Interface & `Nature*` Friction):** Search-First `OpenCIClient`, declarative `RequirementProfile` + `RequirementScopeEvaluator`, Pillar-8 `WisdomMarketplace` (`CoEx <= 0.8929`, `P_wisdom [bits/s]`, exogenous friction attribution), FastAPI ASGI gateway (`create_openci_app`), and `pbi-ci` CLI.
- **`domains` (`OpenCI`-Only Case Studies):** `domains/genomics.py` (`GRCh38` / ClinVar / VEP / `HyenaDNA-tiny-1k` / `Qwen2.5-0.5B` / `gpt2`) and `domains/economics.py` (all 6 deterministic Pillar-8 economic/governance audits + 5 profiles).
- **Publication & CI Suite:** `docs/WHITE_PAPER.md`, `docs/TECHNICAL_SPECIFICATION.md`, `docs/PILLAR7_CONCISENESS_FRAMEWORK_SYNC_RFC.md`, LaTeX paper `papers/academic_paper/pbi_v2_academic_paper.pdf`, publication figures in `docs/figures/` & `papers/academic_paper/figures/`, and split `.github/workflows/ci.yml` (`offline-gates` Python `3.10–3.12` + cached CPU `live-hf-gates`).

### Verified & Calibrated (`2026-12-29`)
- **Live NVIDIA Tesla T4 (`Qwen/Qwen2.5-3B-Instruct`, `bfloat16`, `V=151,936`, `K=64`, `L0=2,048`):** **`2.30x`** E2E KV-cached step speedup vs dense Greedy (`>= 2.0x`), **`15.59x`** CUDA LM-head speedup (`95.7%` of `16.29x` physical HBM roofline; threshold calibrated to `>= 12.0x` in `ARCH-04` and Gate 5), `0.0%` adversarial unsafe acceptance (`N=40`, `SAFE`), `0.0000` 3-/4-gram repetition, `0` `transformers 5.x` `FutureWarning`s.
- **Full Gate 1–6 Test Suite:** `38 passed` (`35` offline deterministic + `3` `@pytest.mark.live_hf`).
