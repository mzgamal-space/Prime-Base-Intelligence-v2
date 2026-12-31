# `PBI v2.0.0` — Four-Models Formal Contract & Sequence Specification

**Document ID:** `ARCH-03` · **Version:** `2.0.0-spec`  
**Scope:** Formal interfaces, internal state machines, and end-to-end sequences for `OpenGI`, `OpenDI`, `OpenCI`, and `OpenDC`

---

## 1. `OpenGI` (`opengi`) — Tier 1 Logic, Math & Dynamic Prime Configurator

- **Tier & MCE Role:** **Tier 1 (`STRICT`, $\varepsilon_{\max} = 0.05$)** · Owns **MCE Complexity ($c$)** and immutable `L0–L1` root axioms.
- **Compute Engine:** Zero-LLM deterministic algebraic/symbolic kernel (`pbi_kernel.primes`, KKT Lagrange bisection, `BoundaryRegularizer`, finite predicate Curry–Howard type checker) + optional pluggable constraint solver (`SymPy` / `Z3`) strictly bounded by `Power` resource limits (`step_budget`, wall-clock timeout) and connected to **`VerifiedKnowledgeOracle`** (`EnoughThinkingOracleController`) so `OpenGI` stops deterministically on peer-reviewed/KB corroboration (`STOP_CORROBORATED`) and emits `MISSING_INFO_QUERY` (`HALT_MISSING_INFO`) whenever premises are missing.

### 1.1 Cold-Start & Dynamic Conceptual Prime Evolution ("Analogies Never Stop")

1. **Cold-Start Seed (`v_0`, Epoch $0$):** `OpenGI` initializes its immutable `L0–L1` archive from all **8 Pillars (`P1–P8`, `8×11` Consilience Standard `v1.4`, $v_\infty = 0.8929$, `110/110` positive Blind-Man pairs)** plus canonical `DEFAULT_REFERENCE_LIBRARY` schemas (`Resistor_Equilibrium`, `Fermat_Least_Time`, `Cellular_Homeostasis`, `Scientific_Fact_Verification`, `Knowledge_Retrieval_Anchor`, `Anti_Repetition_Order`, `Balanced_Causal_Attractor`).
2. **Stratified Snapshot Ingestion (`Epoch t-1`, `Level < u`):** `OpenGI` periodically or on-demand sends `L3_SNAPSHOT_READ_REQ` to `OpenDI`, receiving **only crystallized, immutable `L2–L3` objects from closed epoch $t-1$**.
3. **Multi-Perspective Analogy & Prime Evolution (`v_k -> v_{k+1}`):**
   - For each newly crystallized concept $X$ at epoch $t-1$, `OpenGI` computes cross-domain transports $\varphi : \tau_{\text{ref}} \simeq_\varepsilon \tau_X$ across active perspectives (`8×11` matrix), runs `D_domain_hessian` + KKT simplex projection (`Delta_JDC >= 0.05`, `W_D ≻ 0`), and solves for updated `(w5, W_D, k_D, D_H, tau)` yielding strictly lower `S_drift` or tighter `k_D`.
   - **Autonomous Admission Gate (`v_k -> v_{k+1}`):** Admitted as a new immutable version `v_{k+1}` (never overwriting `L0–L1` `v_0`) **if and only if**:
     1. `chi_contra == 0.0` (zero polarity conflicts with `L0–L1` and prior active configs),
     2. `Delta_JDC >= 0.05` and `W_D ≻ 0` and `k_D in (0, 1)`,
     3. `p19_conflict_detected == False`, and
     4. `touches_tier3_boundary == False`.
   - **Escalation to `OpenDC`:** If `p19_conflict_detected == True` or `touches_tier3_boundary == True`, `OpenGI` halts autonomous broadcast and dispatches `HUMAN_SIGNOFF_REQ` to `OpenDC`.

### 1.2 Formal `OpenGI` Interface Blueprint

```python
class OpenGIEngine(Protocol):
    def bootstrap_eight_pillars(self) -> str:
        """Initialize immutable L0-L1 seed v_0 from P1-P8 (8x11 Consilience Standard v1.4)."""

    def deduce_prime_config(
        self,
        domain_id: str,
        target_sig: DomainTypeSignature,
        requested_operators: Tuple[str, ...],
    ) -> PrimeAnalogyPacket:
        """Derive Prime config [O,J,K,M,P], W_D, k_D, and proof term p:tau (or abstain on O/J/P failure)."""

    def verify_and_transport(
        self,
        ref_proof_id: str,
        target_sig: DomainTypeSignature,
        max_epsilon: float,
    ) -> TransportResult:
        """Run BoundaryRegularizer Reg_{ref->tgt}, blocking scalar collisions and exposing delta residuals."""

    def evolve_from_l3_snapshot(
        self,
        snapshot_epoch_id: int,
        l3_objects: Sequence[MCEObject],
    ) -> PrimeConfigEvolutionDelta:
        """Run cross-domain analogy synthesis on epoch t-1 L2-L3 Mass to emit versioned v_{k+1}."""

    def get_complexity_metrics(self, domain_id: str) -> MCEGatewayMetrics:
        """Return MCE Complexity c, D_H, and current PrimeConfig version."""
```

---

## 2. `OpenDI` (`opendi`) — Tiers 2–3 Epistemic Synthesis & MCE Knowledge Density Mass

- **Tier & MCE Role:** **Tier 2 (`GRADED`, $\varepsilon_{\max} = 0.55$)** & **Tier 3 (`BOUNDARY_ONLY`, `Who` / `Should/Ought` with `OpenDC` Sign-Off)** · Owns **MCE Mass ($m$)** across immutable `L2–L3` anchors and working `L4` synthesis branches.
- **Core Rule:** Never accepts direct writes from `OpenCI`; never loads or executes raw Hugging Face models directly (every HF generation/scoring call routes through `OpenDC` via `HFMaskRequest`).

### 2.1 Internal Stores & Capabilities

1. **`L2–L3` Immutable Mass Store (`MCESearchEngine` + `TypedProofArchive`):** Stores crystallized domain & cross-domain knowledge indexed by epoch ID, `schema_hash`, gravity Mass $m$, and `CAKI`.
2. **`L4` Synthesis Branch Ledger (`ConversationConsilienceSession`):** Starts strictly at `0/11` fulfilled `Q_omega` operators; builds answers across all 11 operators (`Why, How much, What, Who, When, Where, How, Which, Whether/If, What if, Should/Ought`) using:
   - `OpenGI` deductive tools (`ANALOGY_TRANSPORT_REQ` / `PrimeAnalogyPacket`),
   - Internal `L2–L3` MCE Mass retrieval,
   - Curated exogenous `OpenCI` context pushed **exclusively via `OpenDC`** (`CURATED_UPDATE_PUSH`),
   - **`VerifiedKnowledgeOracle`** (`EnoughThinkingOracleController`) connected to verified KB / peer-review sources so `OpenDI` knows both **when to stop** (`STOP_CORROBORATED`) and **when required information is missing** (`HALT_MISSING_INFO`),
   - **`SuperPositionMCETrainer` (`OO-LLM-NN`)** training lightweight $O(K)$ composition weights over `FrozenMCESuperCluster` primitives so the system learns **how to use MCE Super Clusters for new knowledge** without modifying frozen HF base weights, and
   - Masked HF synthesis (`HF_MASK_REQ` $\to$ `OpenDC` $\to$ `MaskedInferenceResult`).
3. **Two-Speed Confirmation Handler (`confirm_hit`):**
   - **Fast Path (`< 1 ms`, zero HF):** Returns `FAST_PATH_EXACT` when `candidate_layer <= L3`, `candidate_epoch_id == self.current_l3_epoch`, `candidate_schema_hash` matches stored anchor, `packet.epsilon == 0.0`, zero `reg_residuals`, and `resolved_tier != TIER3_BOUNDARY_ONLY`.
   - **Deep Path (`DEEP_ESCALATED`):** Triggered on cache miss, $\varepsilon > 0$ with `reg_residuals`, `L4` branch conflict, or Tier-3 operator (`Who`, `Should/Ought`). Calls `OpenGI` for residual proof transport and `OpenDC` for Dual-Layer HF Masked synthesis + Human Sign-Off if required.
4. **`L4 -> L3` Crystallization Proposal (`propose_l4_promotion`):** Submits an `L4` topic to `OpenDC` **only** when `11/11` `Q_omega` operators are satisfied, `Phi_comp` strict utility passes (`chi_contra == 0`), `L4 CAKI > L3 reference CAKI`, `def_omega <= 0.10`, and `OpenGI` `Reg` residual closure holds.

### 2.2 Formal `OpenDI` Interface Blueprint

```python
class OpenDIEngine(Protocol):
    def confirm_hit(self, req: TwoSpeedConfirmRequest) -> TwoSpeedConfirmResponse:
        """Two-speed read-only confirmation for OpenCI memory hits (<1 ms fast path vs. deep escalation)."""

    def answer_and_synthesize(
        self,
        query: str,
        active_operators: Tuple[str, ...],
        topic_id: str,
        target_sig: DomainTypeSignature,
    ) -> Tuple[str, PrimeAnalogyPacket]:
        """Synthesize 11-Q epistemic answer using OpenGI tools, L2-L3 Mass, and OpenDC HF Mask."""

    def ingest_curated_exogenous_update(
        self,
        push_cert_id: str,
        curated_event: L4FrictionEvent,
    ) -> KnowledgeBranch:
        """Admit ONLY OpenDC-filtered exogenous updates into L4 synthesis (never direct from OpenCI)."""

    def export_immutable_l3_snapshot(self, up_to_epoch: int) -> Tuple[MCEObject, ...]:
        """Export frozen L2-L3 MCE Mass from epoch <= t-1 for stratified OpenGI Prime evolution."""

    def propose_l4_promotion(self, branch_id: str, target_l3_sig: DomainTypeSignature) -> HumanSignOffRequest:
        """Verify 11/11 Q_omega + Reg closure and request OpenDC Human Ê Sign-Off for L4 -> L3."""
```

---

## 3. `OpenCI` (`openci`) — Tier 4 Search-First Interface, Commercial PaaS & `Nature*` Friction

- **Tier & Role:** **Tier 4 (`REQUIREMENT_SCOPED`)** · User/commercial interface and exogenous `Nature*` friction surface, managed by `OpenDC`.
- **Two-Scope `Phi_comp` Rule:**
  - During **Tier-4 serving**, `OpenCI` evaluates `Phi_comp` over the active operators in `RequirementProfile.required_operators` (inheriting Tier 1–3 guarantees without ever weakening them) and attaches `OpenDC` Contractual Delegation Certificates for out-of-scope operators.
  - Permanent **`L4 -> L3`** knowledge crystallization remains strictly governed by `OpenDI` + `OpenDC` (`11/11` `Q_omega` + Human Sign-Off).

### 3.1 `RequirementProfile` & Pillar-8 `WisdomMarketplace`

```python
@dataclass(frozen=True)
class RequirementProfile:
    profile_id: str
    tenant_id: str
    required_operators: Tuple[str, ...]      # Commercial subset S <= 11 canonical Q_omega
    domain_pack: str                         # e.g. "genomics", "economics", "general"
    max_latency_ms: float = 50.0             # Controls whether deep HF fallback is allowed vs. fast-path only
    allow_graded_fallback: bool = True
    coex_share_cap: float = 0.892857         # Pillar-8 CoEx ceiling v_inf = 1/(1 + 0.015*8)
    requires_human_signoff_passthrough: bool = True
```

- **Search-First Flow:**
  1. Parse `query` via `QuestionOperatorParser` and validate against `RequirementProfile` (enforced by `OpenDC` policy).
  2. Query read-only `OpenDI` memory index (`MCESearchEngine` gravity + typed `PrimeAnalogyPacket` match).
  3. On memory hit: send `TWO_SPEED_CONFIRM_REQ` to `OpenDI`. Return immediately if `FAST_PATH_EXACT` (`< 1 ms`).
  4. On memory miss, `epsilon > 0` residual, or `DEEP_ESCALATED`: submit `ESCALATION_SYNTH_REQ` through `OpenDC` to `OpenDI + OpenGI` (respecting `max_latency_ms` and Tier-3 Human Sign-Off).
  5. **Exogenous Friction Emission:** Whenever a user outcome, tool measurement, or real-world verification returns, `OpenCI` emits a `ProvenanceTag`-stamped `L4FrictionEvent` **strictly to `OpenDC`** — **never** directly to `OpenDI` or `OpenGI`.
- **Pillar-8 `WisdomMarketplace` (`Pattern-as-a-Service`):**
  - Publishes certified `L2–L3` wisdom patterns (`MarketplaceListing`) ranked by `CAKI` and `P_wisdom [bits/s] = (C_problem * CAKI) / t`.
  - Enforces **Pillar 8 Anti-Monopoly `CoEx`** (`max_tenant_pattern_share <= v_inf = 0.8929`) and **Friction-Contribution Attribution** (crediting verified `EXOGENOUS_REALITY_OUTCOME` / `TOOL_MEASUREMENT` contributors when their friction traces resolve an `L4` stalemate or tighten `k_D`).
- **Optional Lightweight Gateway Wrapper:**
  - **FastAPI:** `POST /v2/query`, `POST /v2/friction`, `GET /v2/marketplace/patterns`, `GET /v2/health`.
  - **CLI (`pbi-ci`):** `pbi-ci query --profile <id> "..."`, `pbi-ci friction --provenance EXOGENOUS_REALITY_OUTCOME ...`, `pbi-ci market list`.

---

## 4. `OpenDC` (`opendc`) — Executive Governor, Air-Gap Firewall, Dual-Layer HF Mask & Human `Ê` SSOT

- **Role:** Owns **MCE Entropy ($e$ / `Def(Omega)`)**, enforces the **Air-Gap Firewall**, operates the **Dual-Layer Hugging Face Mask**, holds **sole SSOT authority for Human `Ê` Sign-Off**, and governs global `CAKI` (`< 0.8929`) + `P-19/P-20/Theorem D` branching.

### 4.1 Air-Gap Firewall & Internal Knowledge Density Engine

When `OpenDC` receives `L4FrictionEvent` from `OpenCI`:
1. **`Theorem 7B` Anti-Collapse Filter:** If `provenance == AI_GENERATED` (or `synthetic_lineage_id` traces back to unverified self-generated text), block admission into knowledge-density growth (`CURATED_UPDATE_PUSH` denied) so closed-loop collapse (`CAKI -> 2.02e-5`) cannot occur.
2. **`Corollary 4.1` Entropy & Contradiction Audit:** Compute `chi_contra_signal` and `Def(Omega)`. If `chi_contra > 0` or `Def(Omega) > ceiling`, quarantine into `L4` defect trace and erode active branch stock (`step_stock_ode`), preventing hallucination crystallization.
3. **Curated Promotion to `OpenDI`:** Only `EXOGENOUS_REALITY_OUTCOME`, `TOOL_MEASUREMENT`, or human-verified `USER_CLAIM` traces passing `Corollary 4.1` are forwarded to `OpenDI` as `CURATED_UPDATE_PUSH`.

### 4.2 Dual-Layer Hugging Face Mask (`opendc.hf_mask`)

`OpenDC` is the **only model permitted to load or invoke Hugging Face / Partner LLM weights**:

1. **Outer Policy & Sovereignty Mask (`OuterHFMask`):**
   - Resolves logical `model_profile` (e.g., `Qwen/Qwen2.5-3B-Instruct`, `Qwen/Qwen2.5-0.5B`, `gpt2`, `HyenaDNA`, `Gemini/OpenAI`) via `OpenDC`'s adapter registry (`OpenCI` never sees weights or raw API keys).
   - Redacts sensitive/PII spans and strips untrusted prompt-injection markers before tokenization.
   - Enforces `HardSovereigntyPartition`: forces `is_phenomenal_qualia = False` (silicon emits only disembodied `Ĕ`), checks `CoEx` influence share `<= v_inf = 0.8929`, and requires a valid `HumanSignOffCertificate` whenever `Who` or `Should/Ought` is active.
2. **Inner Token-Level Geometric Mask (`InnerTokenMask`):**
   - Runs `ClusteredLMHeadQCA` (`K=32/64` + `L0` syntactic hub) or `Direct Grammar Projection` (`<= 256` allowed tokens) without materializing full dense $(V, d)$ projections where unnecessary.
   - Applies `VectorizedFDSAPruner` (`eff_min_active` compact-grammar safe, $n$-gram anti-cycle pruning) + `CurryHowardFDSAWrapper` ($\varepsilon=0$ skips Phase-3 Banach iterations while **mandatorily** enforcing Phase-4).
   - Applies `PGSA` `C_inf` safety gate (`0.0%` unsafe acceptance), `DIEPT` $\theta \le \theta_{\text{target}}$ drift check, and `NumpyActualizerEngine`/`JaxActualizerEngine` Dual-Condition Bifurcation verification ($\alpha^T W_D \alpha > 0.90$, $\lambda_{\min} > 0$, $S_{\text{drift}}^{(D)} < \tau_{\text{bif}}$).

### 4.3 Human `Ê` Sign-Off SSOT (`HumanSignOffAuthority`)

- **Prototype vs. Production Toggle (`human_signoff_required: bool = False`):** In the `v2.0.0` prototype and automated testing profile, `human_signoff_required` defaults to **`False`** (optional / off for testing, recording `signoff_bypassed_prototype_mode=True` on certificates while still enforcing all `PGSA`, `Theorem 7B`, `Corollary 4.1`, `Reg`, `CoEx <= v_inf`, and `is_phenomenal_qualia=False` (`Ĕ`) constraints). In strict production deployment, setting `human_signoff_required=True` enforces mandatory human `Ê` approval.
- Exposes a pluggable `HumanSignOffProvider` (`InteractiveCLIProvider`, `AsyncQueueProvider`, `WebhookApprovalProvider`, and deterministic test fixture `ExplicitTestSignOffProvider` that never auto-approves when `human_signoff_required=True`).
- Binds each `HumanSignOffCertificate` to `(signoff_req_id, payload_digest_sha256, approver_identity, issued_at_utc)` before unlocking:
  1. Tier-3 (`Who`, `Should/Ought`) execution,
  2. `L4 -> L3` MCE Mass crystallization in `OpenDI`, or
  3. Conflicting (`P-19`) / Tier-3-touching Conceptual Prime evolutions in `OpenGI`.

---

## 5. Canonical End-to-End Sequence Diagrams

### Flow A: `OpenCI` Search-First Exact Cache Hit (`< 1 ms`, Zero HF)

```mermaid
sequenceDiagram
    participant U as User / Nature*
    participant CI as OpenCI (Tier 4)
    participant DI as OpenDI (Tiers 2-3)

    U->>CI: Submit query scoped to RequirementProfile S
    CI->>CI: Parse Q_omega + build PrimeAnalogyPacket
    CI->>DI: TWO_SPEED_CONFIRM_REQ (read-only hit check)
    DI->>DI: Verify L0-L3, epoch_id, schema_hash, eps == 0, non-Tier-3
    DI-->>CI: TWO_SPEED_CONFIRM_RESP (FAST_PATH_EXACT, <1 ms)
    CI-->>U: Confirmed answer (0 HF calls, Tier 1-2 soundness intact)
```

### Flow B: Cache Miss + Tier-2/3 Masked HF Synthesis + `OpenDC` Human Sign-Off

```mermaid
sequenceDiagram
    participant U as User / Commercial Client
    participant CI as OpenCI (Tier 4)
    participant DC as OpenDC (Firewall + HF Mask + Ê SSOT)
    participant DI as OpenDI (Tiers 2-3)
    participant GI as OpenGI (Tier 1)
    participant HF as Hugging Face Weights

    U->>CI: Query with miss or Tier-3 Should/Ought operator
    CI->>DI: TWO_SPEED_CONFIRM_REQ
    DI-->>CI: ABSTAINED_REQUIRES_OPENDC (miss or Tier-3)
    CI->>DC: ESCALATION_SYNTH_REQ
    DC->>DI: Dispatch synthesis request
    DI->>GI: ANALOGY_TRANSPORT_REQ (target_sig, Q_omega)
    GI-->>DI: PrimeAnalogyPacket (W_D, k_D, eps, reg_residuals)
    DI->>DC: HF_MASK_REQ (model_profile, target_packet, grammar)
    DC->>DC: Outer Policy Mask + Human Ê Sign-Off Check (if Tier-3)
    DC->>HF: Masked forward pass (Inner QCA+FDSA+CH+PGSA+DIEPT Mask)
    HF-->>DC: Safe token IDs + logits
    DC-->>DI: MaskedInferenceResult (PGSA=SAFE, proxy=E_breve)
    DI-->>DC: Verified answer + PrimeAnalogyPacket
    DC-->>CI: Confirmed response (within RequirementProfile)
    CI-->>U: Return confirmed answer + provenance ID
```

### Flow C: Exogenous `Nature*` Friction + Air-Gap Firewall + `L4 -> L3` Crystallization

```mermaid
sequenceDiagram
    participant N as Nature* / Exogenous Tool
    participant CI as OpenCI (Tier 4)
    participant DC as OpenDC (Air-Gap Firewall + Ê SSOT)
    participant DI as OpenDI (Mass Store)
    participant GI as OpenGI (Tier 1)

    N->>CI: Real-world measurement / outcome
    CI->>DC: L4_FRICTION_EVENT (EXOGENOUS_REALITY_OUTCOME)
    Note over CI,DI: Direct OpenCI -> OpenDI/OpenGI write blocked by PrimeBus ACL
    DC->>DC: Theorem 7B check (reject AI_GENERATED) + Corollary 4.1 Def(Omega) audit
    DC->>DI: CURATED_UPDATE_PUSH into L4 branch
    DI->>GI: ANALOGY_TRANSPORT_REQ (Reg residual closure check)
    GI-->>DI: TransportResult (0 unresolved residuals)
    DI->>DC: HUMAN_SIGNOFF_REQ (L4 -> L3, 11/11 Q_omega, CAKI_L4 > CAKI_L3)
    DC->>DC: Verify Human Ê Sign-Off -> issue HumanSignOffCertificate
    DC-->>DI: HUMAN_SIGNOFF_CERT (approved=True)
    DI->>DI: Crystallize immutable L3 MCE Mass (epoch t -> t+1)
```

### Flow D: Stratified `OpenGI` Dynamic Conceptual Prime Evolution (`v_k -> v_{k+1}`)

```mermaid
sequenceDiagram
    participant DI as OpenDI (Immutable L2-L3)
    participant GI as OpenGI (Tier 1)
    participant DC as OpenDC (Conflict & Ê Governor)

    GI->>DI: L3_SNAPSHOT_READ_REQ (up_to_epoch = t - 1, level < u)
    DI-->>GI: L3_SNAPSHOT_READ_RESP (frozen L2-L3 MCE Mass only)
    GI->>GI: Run cross-domain analogies (phi + Reg) + KKT W_D / k_D optimization
    alt chi_contra == 0 AND no P-19 conflict AND non-Tier-3
        GI->>GI: Append versioned PrimeConfig v_{k+1} (L0-L1 v_0 immutable)
        GI-->>DI: PRIME_EVOLUTION_DELTA (v_k -> v_{k+1}, auto-admitted)
        GI-->>DC: PRIME_EVOLUTION_DELTA (audit telemetry)
    else P-19 conflict OR Tier-3 boundary touched
        GI->>DC: HUMAN_SIGNOFF_REQ (OPENGI_CONFLICT_EVOLUTION)
        DC->>DC: P-19/Theorem D & Human Ê review
        DC-->>GI: HUMAN_SIGNOFF_CERT
    end
```

---

## 6. `PBI v2.2.0` Four-Model Prime Roles, Orthogonal Mercy Bridges & $M_5$ Observability

1. **Canonical Four-Model Role Decomposition (`src/pbi_kernel/role_metrics.py`):**
   - **`OpenGI` (Slow Stock, Tier 1, $c$):** Justified Justice ($\mathcal{J}[\mathcal{J}]$), enabled by Mercy ($\mathcal{M}$), tempered by Power ($\mathcal{P}$) $\to$ measures **Living Ordered Knowledge** (`OK_living`). Attaches per-domain `OK_living` telemetry onto `PrimeConfigEvolutionDelta` (with opt-in `enforce_per_domain_monotonicity=True` escalation to `OpenDC` instead of `derived.s_drift`).
   - **`OpenDI` (Slow Stock, Tiers 2–3, $m$):** Justified Knowledge ($\mathcal{J}[\mathcal{K}]$), enabled by Power ($\mathcal{P}$), tempered by Mercy ($\mathcal{M}$) $\to$ measures **Living Order** (`O_living`, sign-corrected Pillar 1 Thm 4.4 via $\tau_{\mathcal{M}}^{\text{disc}}$ preserving `epsilon == 0.0` exact proofs).
   - **`OpenCI` (Fast Exogenous Flow, Tier 4, `Nature*`):** Justified Order at epoch $t$ ($\mathcal{J}_t[\mathcal{O}]$), enabled by Knowledge ($\mathcal{K}$), tempered by Power ($\mathcal{P}$) $\to$ measures **Mercy–Nature\* Resolution & Exogenous Justice** $(\mathcal{M}_{\text{res}}^{\text{CI}}, \mathcal{J}_{\text{res}}^{\text{CI}})$ at $t+\Delta t$ justifying Knowledge depth ($\varepsilon_{\text{res}}$) and `Q_omega` perspective breadth.
   - **`OpenDC` (Fast Executive Control, $e$):** Justified Power ($\mathcal{J}[\mathcal{P}]$), enabled by Order ($\mathcal{O}$), tempered by Knowledge ($\mathcal{K}$) $\to$ governs the **Mercy–Time–Power Bridge** $(\mathcal{M}_{\text{act}}^{\text{DC}}, \mathcal{P}_{\text{eff}}, \Delta t)$ to justify **Action** via Landauer surplus $\Delta_{\text{bridge}} = (\mathcal{P}_{\text{eff}}\cdot\Delta t)/c_0 - \ln(1/\varepsilon_{\text{res}}) \ge 0$.
2. **Active Default Rollout & Exclusive `OpenDC` Observability:** `OpenDCGovernor` hosts `PrimeObservabilityEstimator` (unimodular $M_5$ $\exp(-v)$ inversion + epoch-alignment & unconfounded bridge ratio diagnostics) and `DynamicMercyController`, promoted after `11/11` Go/No-Go benchmark verification to **`dynamic_mercy_mode="active"`** as the default (with `"shadow"` retained for opt-in `v2.1.0` static-`0.25` equivalence auditing), enforcing Jury Small-Gain stability $g_{\text{verified}} < (1-a)/b$ and hard provenance gating ($g_{\text{unverified}} = 0$). `OpenGI` attaches per-domain `OK_living` telemetry and keeps strict escalation opt-in via `enforce_per_domain_monotonicity: bool = False`.
