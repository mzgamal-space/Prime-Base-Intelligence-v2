# Prime-Base Intelligence (`PBI v2.1.0`) — Developer Technical Specification

**Version:** `2.1.0` · **Date:** `2026-12-30` · **License:** MIT / CC BY 4.0  
**Related Spec Docs:** [`01_SYSTEM_ARCHITECTURE_V2.md`](architecture/01_SYSTEM_ARCHITECTURE_V2.md) · [`02_PRIME_ANALOGY_BUS_SPEC.md`](architecture/02_PRIME_ANALOGY_BUS_SPEC.md) · [`03_FOUR_MODELS_CONTRACT_SPEC.md`](architecture/03_FOUR_MODELS_CONTRACT_SPEC.md) · [`04_VERIFICATION_MATRIX_AND_ROADMAP.md`](architecture/04_VERIFICATION_MATRIX_AND_ROADMAP.md)

---

## 1. Monorepo Package Dependency Matrix

Every import edge under `src/` is checked via AST parsing in [`tests/test_gate5_domains_genomics_economics_and_colab_contract.py`](../tests/test_gate5_domains_genomics_economics_and_colab_contract.py):

| Package | Allowed Internal Imports | Forbidden Imports (Enforced by Gate 5 AST Audit) |
| :--- | :--- | :--- |
| `pbi_kernel` | *(standard library + `numpy`/`scipy`, optional `jax`/`sympy`)* | `domains`, `prime_bus`, `opengi`, `opendi`, `openci`, `opendc`, `torch`, `transformers` |
| `prime_bus` | `pbi_kernel` | `domains`, `opengi`, `opendi`, `openci`, `opendc`, `torch`, `transformers` |
| `opengi` | `pbi_kernel`, `prime_bus` | `domains`, `opendc`, `opendi`, `openci`, `torch`, `transformers` |
| `opendi` | `pbi_kernel`, `prime_bus` | `domains`, `opengi`, `openci`, `opendc`, `torch`, `transformers` |
| `openci` | `pbi_kernel`, `prime_bus` | `domains`, `opengi`, `opendi`, `opendc`, `torch`, `transformers` |
| `opendc` | `pbi_kernel`, `prime_bus` *(optional `torch`, `transformers`, `httpx`)* | `domains`, `opengi`, `opendi`, `openci` |
| `domains` | `pbi_kernel`, `prime_bus`, `openci` | `opengi`, `opendi`, `opendc`, `torch`, `transformers` |

---

## 2. Package Reference (`src/`)

### 2.1 `pbi_kernel` (`__version__ == "2.1.0"`)
Pure mathematical, type-theoretic, consilience, neural super-cluster, and decoding primitives:
- **Five Primes & Geometry (`primes.py`):** Canonical `PRIME_ORDER = ("O", "J", "K", "M", "P")`, `PrimeVector`, `EQUILIBRIUM_ALPHA`, `D_canon` (`{0.4^4, 8.0}`), `check_dual_condition_bifurcation` ($\lambda_{\min}(D^{(D)}) > 0 \wedge \boldsymbol{\alpha}^\top W_D \boldsymbol{\alpha} > 0.90$), `pullback_b_cost`.
- **Log-Barrier & Simplex (`cost_functional.py`):** `C_train`, `C_inf`, `CostMode`, `proj_jdc_simplex` ($\Delta_{\mathrm{JDC}}$ margin $\ge 0.05$), `tie_weights_3_to_5`.
- **`8×11` Consilience `v1.4` (`caki.py`, `consilience_standard.py`):** `DEFAULT_N_EFF = 8`, `DEFAULT_GAMMA_DOM = 0.015`, `DEFAULT_V_INF_8 = 0.8928571428571428` (`1 / 1.12`), `PILLAR_IDS` (`P1–P8`), `P1_P8_COOPERATION_MATRIX` (`U_strict = 0.9841`), `compute_blind_man_excess_matrix` (`110/110` positive off-diagonal pairs), `ConsilienceStandard`, `ConversationConsilienceSession`.
- **Curry–Howard & Tiers 1–4 (`curry_howard.py`, `tier_router.py`, `question_ops.py`):** `ConservationClass`, `DomainTypeSignature`, `ProofTerm`, `BoundaryRegularizer`, `ExecutionTier` (`TIER1_STRICT`, `TIER2_GRADED`, `TIER3_BOUNDARY_ONLY`, `TIER4_REQUIREMENT_SCOPED`), `TierRouter`, `QuestionOperatorParser` (`11` `Q_omega` classes).
- **Verified Knowledge Oracle (`knowledge_oracle.py`):** `VerifiedKnowledgeOracle` protocol, `InMemoryVerifiedKnowledgeOracle`, `PeerReviewEvidenceRecord`, `EnoughThinkingOracleController` returning `StoppingVerdict` (`CONTINUE`, `STOP_CORROBORATED`, `HALT_MISSING_INFO`, `HALT_BUDGET_EXHAUSTED`) + structured `MissingInfoSignal`.
- **Sparse Inference Pipeline (`qca.py`, `fdsa.py`, `actualizer_numpy.py`, `actualizer_jax.py`, `pipeline.py`):** `ClusteredLMHeadQCA` (mean-centered spherical $k$-means + disjoint `L0` hub + centroid runner-up probing), `VectorizedFDSAPruner` (metric-pullback pruning + $n$-gram anti-cycle), `NumpyActualizerEngine` / `JaxActualizerEngine`, `PBIPipeline`, `PipelineConfig`.
- **MCE & Neural Super Clusters (`mce.py`, `neural.py`):** `KnowledgeLayer` (`L0`–`L4`), `MCEObject`, `MCESearchEngine`, `FrozenMCESuperCluster`, `SuperPositionMCETrainer` ($O(K)$ composition over frozen MCE Super Clusters), `CrystallizedKANPrimitive`.
- **Safety (`safety.py`):** `PGSASafetyStack`, `DIEPTState`, `HardSovereigntyPartition` (`Ê` human vs. `Ĕ` proxy).

### 2.2 `prime_bus` (Analogy Bus & Air-Gap Transport)
- **Wire Payloads (`schemas.py`):** `BusEndpoint` (`OPENGI`, `OPENDI`, `OPENCI`, `OPENDC`), `ProvenanceTag` (`L0_L1_AXIOM`, `PEER_REVIEW_CORPUS`, `EXOGENOUS_REALITY_OUTCOME`, `USER_REQUIREMENT_TELEMETRY`, `HUMAN_SIGNOFF_CERT`, `AI_GENERATED`), `PrimeAnalogyPacket` (deterministic `schema_hash`, `prime_profile`, `W_D_diag`, `k_D`, `D_H`, `epsilon`, `reg_residuals`, `mce_gateway` with $(m, c, e, \text{caki})$), `TwoSpeedConfirmRequest/Response`, `L4FrictionEvent` (including optional promotion/judge flags), `ConsilienceJudgeVerdict`, `CuratedTurnPush`, `HFMaskRequest/MaskedInferenceResult`, `HumanSignOffRequest/Certificate`, `PrimeConfigEvolutionDelta`, `MissingInfoQuery/OracleVerificationResponse`, `PeriodicGrammarConstraint`, `L3SnapshotRequest/Response`.
- **Hard Air-Gap ACL (`acl.py`):** Enforces `ALLOWED_ROUTES` at transport dispatch: **0 direct `OPENCI -> OPENDI` or `OPENCI -> OPENGI` write routes** (raising `BusAirGapViolationError`), rejects scalar collisions via structural type checks, rejects malformed `O/J/P` packets (`validate_prime_analogy_packet`), and verifies `OpenGI` stratified reads (`epoch <= t - 1`, `level < u`).
- **Backends (`transport.py`):** `InProcessBus` (`< 1 ms` confirmation), `MultiprocessIPCBus` (isolated OS worker processes), `HTTPJSONBus` (network JSON transport).

### 2.3 `opengi` (Tier 1 — Dynamic Primes & Complexity $c$)
- **`OpenGIEngine` (`engine.py`):** Initializes immutable 8-Pillar `L0–L1` config (`v_0`), evaluates deductive Tier-1 queries via `BoundedSymbolicSolver` (`SymPy`/deterministic backend), consults `VerifiedKnowledgeOracle`, and emits typed `PrimeAnalogyPacket` + `ProofTerm`.
- **`DynamicPrimeEvolutionEngine` (`evolution.py`, `prime_archive.py`):** Reads strictly stratified `L2–L3` `OpenDI` snapshots (`epoch <= t - 1`), verifies $\Delta_{\mathrm{JDC}} \ge 0.05$ and $\chi_{\mathrm{contra}} = 0.0$, escalates `P-19` conflicts to `OpenDC`, and appends versioned `PrimeConfigVersion` (`v_0 -> v_1 -> ...`) + `PrimeConfigEvolutionDelta`.

### 2.4 `opendi` (Tiers 2–3 — 11-Q Synthesis & Mass $m$)
- **`OpenDIEngine` (`engine.py`, `mass_store.py`, `synthesis_branches.py`):** Stores immutable verified `L2–L3` anchors (`MCEMassStore`) and mutable exploratory `L4SynthesisLedger` (`0/11 -> 11/11` operator progression). Handles `TwoSpeedConfirm` (`FAST_PATH_EXACT` when `epsilon == 0` and `schema_hash` matches), triggers `O(K)` `SuperPositionMCETrainer` on novel knowledge, and escalates generative HF steps strictly via `OpenDC` (`HFMaskRequest`). `propose_l4_promotion` requires `11/11` operators + `L4 CAKI > L3 CAKI` + `Reg` closure + `OpenDC` governor approval (including Human `Ê` Sign-Off when enabled).

### 2.5 `opendc` (Executive Governor, Air-Gap Firewall & Dual-Layer HF Mask)
- **`OpenDCGovernor` (`governor.py`, `consilience_judge.py`):** Central bus coordinator attaching `AirGapFirewall`, `BranchingGovernor`, `HumanSignOffAuthority`, `DualLayerHFMask`, and the `BackgroundConsilienceExecutor` (`ConsilienceLLMJudge`, `HuggingFaceConsilienceJudge`, `APIConsilienceJudge`, `DeterministicTestMockJudge`, `ConsilienceRouter`, `strict_live_judge=True` enforcement, separate `spawn` process pool, `flush_background()`).
- **Closed-Loop Promotion (`v2.1.0`):** `OpenCIClient.promote_observation(...)` routes `L4FrictionEvent(record_as_turn=True)` strictly to `OpenDC`; `OpenDC` quarantines `Theorem 7B` / `Corollary 4.1` defects and scores clean observations with the background Consilience Judge -> forwards `CuratedTurnPush` to `OpenDI` -> advances `L4` `0/11 -> 11/11` -> verifies candidates against `OpenGI` -> crystallizes immutable `L3` anchors while archiving superseded `L3` anchors -> pushes stratified `epoch <= t - 1` snapshots to `OpenGI` (`v_k -> v_{k+1}`) -> returns `ReadOnlyMemoryEntry` projections so `OpenCI.sync_promoted_entry(...)` achieves `< 1 ms` `FAST_PATH_EXACT` cache hits.
- **`AirGapFirewall` (`airgap_firewall.py`):** Blocks 100% of `AI_GENERATED` or synthetic-lineage recursive loops (`Theorem 7B`) and quarantines high-contradiction `Corollary 4.1` streams before any update touches `OpenDI`.
- **`DualLayerHFMask` (`hf_mask/`):**
  - `OuterHFMask`: redaction (`[REDACTED]`), prompt-injection guard, Curry–Howard sovereignty check (`is_phenomenal_qualia = False`), Human `Ê` Sign-Off check.
  - `InnerTokenMask`: `ClusteredLMHeadQCA` + cached `Direct Grammar Projection` (`|G| <= 256`) + `CurryHowardFDSAWrapper` + `PGSA` + `DIEPT` + `Actualizer`.
- **Adapters (`adapters/huggingface.py`, `partner_api.py`):** `HuggingFaceLogitAdapter` auto-detects `cache` vs `past_key_values` via `inspect.signature` (`0` `transformers 5.x` `FutureWarning`s), supports non-KV state-space models (`HyenaDNA`) with a scoped `torch.jit.script` compatibility wrapper, plus `OpenAICompatiblePartnerAdapter` and `GeminiPartnerAdapter`.
- **Human Sign-Off SSOT (`signoff.py`):** Default `human_signoff_required=False` (prototype mode, logged with `signoff_bypassed_prototype_mode=True`); switchable to `human_signoff_required=True` with `ExplicitTestSignOffProvider`, `InteractiveCLIProvider`, `AsyncQueueProvider`, or `WebhookApprovalProvider`.

### 2.6 `openci` (Tier 4 — Interface, Commercial Model, CLI & HTTP Gateway)
- **`OpenCIClient` (`client.py`):** Search-First execution against local read-only cache (`ReadOnlyMemoryEntry`) paired with `TwoSpeedConfirmRequest` (`0` HF calls on hit, escalating via `OpenDC` on miss) and `emit_friction` (`L4FrictionEvent` strictly to `OpenDC`).
- **`RequirementProfile` & `RequirementScopeEvaluator` (`profiles.py`):** Declares domain-required `Q_omega` subset and `coex_share_cap <= 0.8929` without weakening underlying Tiers 1–3 guarantees or introducing Tier 2/3 rigidity.
- **`WisdomMarketplace` (`marketplace.py`):** Pattern-as-a-Service registry ranking certified patterns by $P_{\mathrm{wisdom}}\text{ [bits/s]}$, crediting exogenous friction attribution, and enforcing Pillar-8 `CoEx` share cap (`max_tenant_share() <= 0.8929`).
- **FastAPI Gateway (`gateway.py`) & CLI (`cli.py`):** Exposes `GET /v2/health`, `POST /v2/query`, `POST /v2/friction`, `GET /v2/marketplace/patterns`, and CLI script `pbi-ci` (`query`, `friction`, `market list`).

### 2.7 `domains` (`OpenCI`-Only Domain Packs)
- **`domains/genomics.py`:** `DNACodonFrameTypeMachine`, `audit_dna_sequence`, `GRCh38` coding exon + `HBB` Intron 1 + 7-variant ClinVar/VEP fixture helpers (`load_grch38_fixture`, `build_genomics_requirement_profiles`).
- **`domains/economics.py`:** Deterministic evaluators `audit_coex_antimonopoly`, `audit_five_basket_kkt_hedge`, `audit_fiscal_dwl_and_zakat`, `audit_biophysical_finitude_abundance`, `audit_conspiracy_sir_damping`, `audit_wisdom_economy_coupling`, and `build_economics_requirement_profiles`.

---

## 3. Empirically Calibrated Configuration Constants

| Parameter | Scope / Default | Empirical Observation | Notes |
| :--- | :--- | :--- | :--- |
| `DEFAULT_V_INF_8` | `0.8928571428571428` (`1/1.12`) | Macro `P1–P8` CAKI `0.7931` | Invariant `8×11` `v1.4` constant (`N_eff=8, gamma_dom=0.015`) |
| `U_strict` | `0.9841` | Exact match | Verified in `ConsilienceStandard` |
| `epsilon_max` (Tier 1) | `0.05` | Observed `0.0` | Tight strict isomorphism (`Gate 1` / `Gate 5`) |
| `epsilon_max` (Tier 2) | `0.55` | Observed `0.0` | Permits graded VUS / counterfactual transport |
| `tau_cov` (Oracle) | `0.85` | Observed `1.0` | Prevents premature stopping |
| `k_D` contraction | `0.35–0.42` | `0.33–0.42` | `0.33–0.35` deductive; `0.42` macro economics |
| `max_active_tokens` | `64` | `52.4` mean (`V=100k, K=32`) | `99.948%` pruning with `100%` Top-1/Top-5 fidelity |
| `safety_c_inf_threshold` | `0.65` | `0.0%` unsafe accepted | Non-compensatory `PGSA` gate |
| `cuda_lm_head_speedup` (`K=64,m=2,L0=2048`) | `>= 12.0x` *(calibrated from `25.0x`)* | **`15.59x`** live T4 (`95.7%` of `16.29x` HBM ceiling) | Paired with **`>= 2.0x` E2E KV** (`2.30x` live T4) |
| `human_signoff_required` | `False` (prototype) / `True` (prod) | Both modes verified (`Gates 1,3,4,5`) | `False` logs `signoff_bypassed_prototype_mode=True` |
