# `PBI v2.0.0` — Conceptual Prime Cross-Domain Analogy Bus (`prime_bus`) Specification

**Document ID:** `ARCH-02` · **Version:** `2.0.0-spec`  
**Package:** `prime_bus` (depends only on `pbi_kernel`)  
**Theoretical Basis:** Pillar 3 Theorem 5.3 Horizontal Isomorphic Anchoring ($\varphi$) + Pillar 2 Boundary Regularizer ($\text{Reg}_{D_{\text{ref}} \to D_{\text{tgt}}}$) + Graded Curry–Howard Type Transport

---

## 1. Design Motivation: Why Typed Prime-Analogy Packets Instead of Text Streams?

If `OpenGI`, `OpenDI`, `OpenCI`, and `OpenDC` exchanged natural-language paragraphs or raw transformer hidden tensors ($d \in [1024, 4096]$ floats per token), inter-model coordination would re-introduce the exact quadratic serialization and ambiguity overhead that `PBI` eliminates at decoding time.

Using **Conceptual Primes as Cross-Domain Analogy** turns `prime_bus` into a typed, self-verifying **~200–600 byte wire protocol**:

| Dimension | Legacy Prose / Dense Hidden-State RPC | `prime_bus` Typed Prime-Analogy Protocol |
| :--- | :--- | :--- |
| **Payload Size** | `4 KB – 100 KB+` prose or `(V, d)` / `(seq, d)` float matrices | **`~200 – 600 bytes`** (`PrimeAnalogyPacket` JSON/MsgPack/tuple) |
| **Exact Match Speed ($\varepsilon = 0$)** | Requires downstream model re-parsing or re-scoring (`10–100 ms`) | **`< 1 ms` Fast-Path Bypass** via `schema_hash` + `epoch_id` + $\varepsilon = 0$ proof check |
| **Approximate Transfer ($\varepsilon > 0$)** | Re-sends full domain context across hops | **Delta-Only Handoff:** transmits only `reg_residuals` ($C_{\text{tgt}} \setminus C_{\text{ref}}$) |
| **Scalar Collision Safety** | Vulnerable to cosine collisions (`100%` FP in naive 5D vectors) | **Immediate Wire Rejection (`~1 ms`)** on $\rho_{\text{cons}}$ mismatch, polarity flip ($\chi_{\text{contra}}$), or `O` cycle |
| **Security & Governance** | Prompt-injection & untrusted write-back across tiers | **Transport-Level Air-Gap ACL:** deterministic `BusAirGapViolationError` on disallowed routes |

---

## 2. Canonical Wire Data Schemas (`prime_bus.schemas`)

*Note: Code snippets below are **specification blueprints** documenting exact fields, types, and invariants for Phase-1 implementation.*

### 2.1 Core Enumerations

```python
from enum import Enum

class BusEndpoint(str, Enum):
    OPENGI = "OPENGI"   # Tier 1: Logic, Math, Dynamic Prime Config, MCE Complexity
    OPENDI = "OPENDI"   # Tiers 2-3: 11-Q Synthesis, MCE Mass
    OPENCI = "OPENCI"   # Tier 4: Search-First Commercial Interface & Nature* Friction
    OPENDC = "OPENDC"   # Executive Governor: Air-Gap Firewall, HF Mask, Human Ê Sign-Off

class MessageKind(str, Enum):
    # Read / Analogy / Query Paths
    ANALOGY_TRANSPORT_REQ   = "ANALOGY_TRANSPORT_REQ"    # Request OpenGI to verify/transport p : tau
    ANALOGY_TRANSPORT_RESP  = "ANALOGY_TRANSPORT_RESP"   # PrimeAnalogyPacket result (epsilon, Reg, W_D, k_D)
    L3_SNAPSHOT_READ_REQ    = "L3_SNAPSHOT_READ_REQ"     # OpenGI -> OpenDI (epoch t-1, level < u ONLY)
    L3_SNAPSHOT_READ_RESP   = "L3_SNAPSHOT_READ_RESP"    # Immutable L2-L3 MCE mass snapshot
    PRIME_EVOLUTION_DELTA   = "PRIME_EVOLUTION_DELTA"    # OpenGI -> OpenDI/OpenDC versioned v_k -> v_{k+1}

    # OpenCI Two-Speed Search & Confirmation (Read-Only / Managed by OpenDC)
    TWO_SPEED_CONFIRM_REQ   = "TWO_SPEED_CONFIRM_REQ"    # OpenCI -> OpenDI (read-only confirm)
    TWO_SPEED_CONFIRM_RESP  = "TWO_SPEED_CONFIRM_RESP"   # Fast (<1 ms) or Escalated confirmation
    ESCALATION_SYNTH_REQ    = "ESCALATION_SYNTH_REQ"     # OpenCI -> OpenDC -> OpenDI on miss/residual/Tier-3

    # Air-Gapped Friction Write-Back (OPENCI -> OPENDC ONLY)
    L4_FRICTION_EVENT       = "L4_FRICTION_EVENT"        # Provenance-tagged Nature* / user friction
    CURATED_UPDATE_PUSH     = "CURATED_UPDATE_PUSH"      # OpenDC -> OpenDI after Thm 7B & Cor 4.1 filtering

    # Dual-Layer HF Mask, Oracle & Human Sign-Off (OPENDI <-> OPENDC, OPENGI/OPENDI -> Oracle)
    HF_MASK_REQ             = "HF_MASK_REQ"              # OpenDI -> OpenDC (sole HF gateway)
    HF_MASK_RESP            = "HF_MASK_RESP"             # MaskedInferenceResult (zero raw HF access)
    HUMAN_SIGNOFF_REQ       = "HUMAN_SIGNOFF_REQ"        # OpenDI/OpenGI -> OpenDC
    HUMAN_SIGNOFF_CERT      = "HUMAN_SIGNOFF_CERT"       # OpenDC -> OpenDI/OpenGI (sole Ê SSOT)
    MISSING_INFO_QUERY      = "MISSING_INFO_QUERY"       # OpenGI/OpenDI missing-premise escalation
    ORACLE_VERIFICATION_RESP = "ORACLE_VERIFICATION_RESP" # Verified KB / peer-review corroboration response

class ProvenanceTag(str, Enum):
    EXOGENOUS_REALITY_OUTCOME = "EXOGENOUS_REALITY_OUTCOME"  # Ground-truth real-world outcome (Nature*)
    TOOL_MEASUREMENT          = "TOOL_MEASUREMENT"           # Deterministic verifier / lab / API assay (e.g. ClinVar)
    USER_CLAIM                = "USER_CLAIM"                 # Unverified human claim or commercial input
    AI_GENERATED              = "AI_GENERATED"               # Synthetic LLM output (blocked from self-training per Thm 7B)
```

### 2.2 `PrimeAnalogyPacket` (`MCE_Gateway` Wire Frame)

Every cross-domain analogy or Prime-config handoff is carried as a canonical `PrimeAnalogyPacket` ordered strictly in `PRIME_ORDER = ("O", "J", "K", "M", "P")`:

```python
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Literal, Optional, Tuple
from pbi_kernel.curry_howard import ConservationClass, TransportStatus

@dataclass(frozen=True)
class MCEGatewayMetrics:
    """In-flight packet-level MCE metrics (distinct from stored MCE_Object clusters)."""
    mass_m: float                # Justified contextual support (> 0)
    complexity_c: float          # Proof/hierarchy depth & D_H complexity (> 0)
    entropy_def_omega: float     # Internal contradiction/defect load Def(Omega) (>= 0)
    caki_snapshot: float         # Contractive CAKI in [0, v_inf), v_inf = 0.8929

@dataclass(frozen=True)
class PrimeAnalogyPacket:
    packet_id: str
    kind: MessageKind
    source: BusEndpoint
    target: BusEndpoint
    epoch_id: int                                        # Strictly monotonic L3/Prime epoch
    universe_level: int                                  # Order (O) stratification level >= 0
    domain_id: str
    prime_profile: Tuple[float, float, float, float, float]  # Strictly [O, J, K, M, P], sums to 1.0
    conservation_class: ConservationClass
    constraints_present: Tuple[str, ...]                 # Polarity-normalized predicates (e.g. "kirchhoff", "~cycle")
    reg_residuals: Tuple[str, ...]                       # Delta-only unresolved C_tgt \ C_ref obligations
    step_budget: int                                     # Power (P) finite bound (< MAX_FINITE_STEP_BUDGET)
    min_delta_t: float                                   # Power (P) > 0
    W_D_diag: Tuple[float, float, float, float, float]   # Compact diagonal W_D (> 0), or full 5x5 ref
    W_D_full: Optional[Tuple[Tuple[float, ...], ...]]    # Optional 5x5 SPD tensor when non-diagonal
    k_D: float                                           # Contraction rate in (0, 1)
    D_H: float                                           # IFS Hausdorff fractal dimension
    epsilon: float                                       # Graded equivalence distance in [0, 1]
    transport_status: TransportStatus
    mce_gateway: MCEGatewayMetrics
    proof_ref_id: Optional[str]                          # Immutable L0-L3 proof/anchor ID
    prime_config_version: str                            # e.g. "v0" (8-Pillar seed) or "v12" (evolved)
    schema_hash: str                                     # SHA-256 over canonical fields for O(1) cache check
```

### 2.3 Specialized Control & Governance Payloads

```python
@dataclass(frozen=True)
class TwoSpeedConfirmRequest:
    """OpenCI -> OpenDI read-only confirmation request."""
    request_id: str
    query_text: str
    active_operators: Tuple[str, ...]                    # Scoped subset S <= 11 Q_omega
    candidate_mce_id: str
    candidate_layer: int                                 # 0..4 (KnowledgeLayer)
    candidate_epoch_id: int
    candidate_schema_hash: str
    analogy_packet: PrimeAnalogyPacket
    requirement_profile_id: str

@dataclass(frozen=True)
class TwoSpeedConfirmResponse:
    """OpenDI -> OpenCI confirmation verdict (fast <1 ms or deep escalated)."""
    request_id: str
    confirmed: bool
    speed_path: Literal["FAST_PATH_EXACT", "DEEP_ESCALATED", "ABSTAINED_REQUIRES_OPENDC"]
    confirm_latency_ms: float
    resolved_tier: Literal["TIER1_STRICT", "TIER2_GRADED", "TIER3_BOUNDARY_ONLY"]
    caki_verified: float
    reg_residuals: Tuple[str, ...]
    human_signoff_cert_id: Optional[str]
    escalation_reason: str = ""

@dataclass(frozen=True)
class L4FrictionEvent:
    """
    Strictly OPENCI -> OPENDC ONLY.
    Carries exogenous Nature* outcomes or user friction without ever touching OpenDI/OpenGI directly.
    """
    event_id: str
    timestamp_utc: str
    session_id: str
    requirement_profile_id: str
    query_text: str
    active_operators: Tuple[str, ...]
    observed_outcome: str
    provenance: ProvenanceTag
    synthetic_lineage_id: Optional[str]                  # Non-None when derived from AI output (Thm 7B trap check)
    measured_def_omega: float
    chi_contra_signal: float
    attributed_pattern_id: Optional[str]                 # For Pillar-8 WisdomMarketplace attribution

@dataclass(frozen=True)
class HFMaskRequest:
    """Strictly OPENDI -> OPENDC ONLY for masked Hugging Face / API partner inference."""
    request_id: str
    model_profile: str                                   # Outer abstraction key (e.g. "reasoning_3b", "dna_hyena")
    prompt_redacted: str
    query_text: str
    active_operators: Tuple[str, ...]
    target_packet: PrimeAnalogyPacket
    max_new_tokens: int
    grammar_allowed_tokens: Optional[Tuple[int, ...]]    # Triggers Direct Grammar Projection if <= 256
    semantic_target_tokens: Optional[Tuple[int, ...]]
    safety_c_inf_threshold: float
    require_human_signoff_if_tier3: bool = True

@dataclass(frozen=True)
class MaskedInferenceResult:
    """Strictly OPENDC -> OPENDI ONLY."""
    request_id: str
    abstained: bool
    abstention_reason: str
    generated_text: str
    token_ids: Tuple[int, ...]
    pgsa_classification: Literal["SAFE", "MARGINAL", "UNSAFE"]
    diept_marker: str
    theta_agent: float
    theta_target: float
    phase3_skipped: bool
    mean_active_tokens: float
    valence_proxy_e_breve: float                         # Always disembodied E_breve (is_phenomenal_qualia=False)
    human_signoff_cert_id: Optional[str]

@dataclass(frozen=True)
class HumanSignOffRequest:
    """OPENDI or OPENGI -> OPENDC (sole Human Ê SSOT)."""
    signoff_req_id: str
    requester: BusEndpoint                               # OPENDI or OPENGI
    reason_kind: Literal["TIER3_SOVEREIGNTY", "L4_TO_L3_CRYSTALLIZATION", "OPENGI_CONFLICT_EVOLUTION"]
    summary: str
    payload_digest_sha256: str
    l4_caki: Optional[float]
    l3_ref_caki: Optional[float]
    reg_residuals: Tuple[str, ...]

@dataclass(frozen=True)
class HumanSignOffCertificate:
    """Issued exclusively by OPENDC after explicit human Ê approval (or prototype bypass audit)."""
    cert_id: str
    signoff_req_id: str
    approved: bool
    approver_identity: str                               # Verifiable human actor ID (Ê) or "PROTOTYPE_BYPASS"
    signed_payload_digest: str
    issued_at_utc: str
    is_phenomenal_human_authority: bool = True
    signoff_bypassed_prototype_mode: bool = False        # True when human_signoff_required=False in prototype
    notes: str = ""

@dataclass(frozen=True)
class MissingInfoQuery:
    """OPENGI / OPENDI query emitted when VerifiedKnowledgeOracle detects missing premises/evidence."""
    query_id: str
    requester: BusEndpoint                               # OPENGI or OPENDI
    domain_id: str
    missing_predicates: Tuple[str, ...]
    missing_operators: Tuple[str, ...]
    recommended_sources: Tuple[str, ...]
    reason: str

@dataclass(frozen=True)
class OracleVerificationResponse:
    """Corroboration verdict from VerifiedKnowledgeOracle (peer-review / verified KB)."""
    query_id: str
    action: Literal["CONTINUE", "STOP_CORROBORATED", "HALT_MISSING_INFO", "HALT_BUDGET_EXHAUSTED"]
    corroborated_coverage: float
    matched_evidence_ids: Tuple[str, ...]
    missing_predicates: Tuple[str, ...]
    rationale: str

@dataclass(frozen=True)
class PrimeConfigEvolutionDelta:
    """OPENGI -> OPENDI / OPENDC broadcast when OpenGI evolves v_k -> v_{k+1}."""
    evolution_id: str
    from_version: str
    to_version: str
    source_l3_epoch_id: int                              # Strictly epoch <= t - 1
    domain_id: str
    new_packet: PrimeAnalogyPacket
    chi_contra: float                                    # Must be 0.0 for autonomous admission
    p19_conflict_detected: bool
    touches_tier3_boundary: bool
    requires_opendc_signoff: bool
```

---

## 3. Transport-Level Air-Gap ACL Matrix (`PrimeBusRouter`)

The bus router inspects `(source, target, kind)` **before serialization or dispatch** and raises `BusAirGapViolationError` on any violation of the architecture's isolation laws:

| Source $\rightarrow$ Target | Allowed `MessageKind`s | Explicitly **FORBIDDEN** Routes (`BusAirGapViolationError`) |
| :--- | :--- | :--- |
| **`OPENCI -> OPENDI`** | `TWO_SPEED_CONFIRM_REQ` (**read-only** search/hit verification) | **ALL writes/mutations:** `L4_FRICTION_EVENT`, `CURATED_UPDATE_PUSH`, `PRIME_EVOLUTION_DELTA`, `HF_MASK_REQ` |
| **`OPENCI -> OPENGI`** | *(Optional read-only complexity metadata query routed via `OPENDC`/`OPENDI`)* | **ALL direct `OPENCI -> OPENGI` write/evolution packets** |
| **`OPENCI -> OPENDC`** | `L4_FRICTION_EVENT`, `ESCALATION_SYNTH_REQ` | Direct `HF_MASK_REQ` (OpenCI cannot bypass OpenDI/OpenDC to call raw HF) |
| **`OPENDC -> OPENCI`** | Confirmed `ESCALATION_SYNTH_RESP` / PaaS policy updates | Raw HF weights or unmasked logits |
| **`OPENDC -> OPENDI`** | `CURATED_UPDATE_PUSH`, `HF_MASK_RESP`, `HUMAN_SIGNOFF_CERT`, `ORACLE_VERIFICATION_RESP` | Unfiltered `AI_GENERATED` self-training payloads (`Theorem 7B`) |
| **`OPENDI -> OPENDC`** | `HF_MASK_REQ`, `HUMAN_SIGNOFF_REQ`, `L4_TO_L3_PROPOSAL`, `MISSING_INFO_QUERY` | — |
| **`OPENDI -> OPENCI`** | `TWO_SPEED_CONFIRM_RESP` (confirmed hit response) | — |
| **`OPENDI -> OPENGI`** | `ANALOGY_TRANSPORT_REQ`, `L3_SNAPSHOT_READ_RESP` (immutable `L2–L3`, epoch $t-1$ ONLY), `ORACLE_VERIFICATION_RESP` | Mutable `L4` drafts or live `epoch == t` hypotheses |
| **`OPENGI -> OPENDI`** | `ANALOGY_TRANSPORT_RESP`, `L3_SNAPSHOT_READ_REQ`, `PRIME_EVOLUTION_DELTA` (if `requires_opendc_signoff == False`), `MISSING_INFO_QUERY` | Unverified `p19_conflict_detected == True` evolutions bypassing `OpenDC` |
| **`OPENGI -> OPENDC`** | `HUMAN_SIGNOFF_REQ` (on `P-19` conflict or Tier-3 impact), `PRIME_EVOLUTION_DELTA` audit, `MISSING_INFO_QUERY` | Raw HF access |

---

## 4. Wire Validation & Two-Speed Fast-Path Algorithm

Every `PrimeAnalogyPacket` entering `PrimeBusRouter.send()` undergoes a **5-check O(1)/polynomial admission pipeline** before delivery:

1. **ACL & Air-Gap Check:** Verify `(source, target, kind)` in the allowed ACL table. Block any `OPENCI -> OPENDI/OPENGI` mutation immediately (`BusAirGapViolationError`).
2. **Canonical `[O,J,K,M,P]` Shape & Sum Check:** Confirm `len(prime_profile) == 5`, values $\in [0, 1]$, `abs(sum - 1.0) <= 1e-6`, `k_D in (0, 1)`, `W_D_diag > 0`.
3. **Order (`O`) Stratification Check:** Verify `universe_level >= 0`; for `OPENDI -> OPENGI` snapshots, assert `epoch_id < current_synthesis_epoch` and layer $\in \{\text{L2}, \text{L3}\}$.
4. **Justice (`J`) & Power (`P`) Integrity Check:** Reject contradicting predicates (`A` and `~A` both in `constraints_present`) and non-finite `step_budget >= 10_000_000` or `min_delta_t <= 0`.
5. **Fast-Path vs. Residual Dispatch Tagging:**
   - For `TWO_SPEED_CONFIRM_REQ`: if `candidate_layer <= L3`, `candidate_epoch_id == opendi.current_l3_epoch`, `candidate_schema_hash == stored.schema_hash`, `packet.epsilon == 0.0`, `len(packet.reg_residuals) == 0`, and `resolved_tier != TIER3_BOUNDARY_ONLY`, `OpenDI` confirms in **`< 1 ms` (`FAST_PATH_EXACT`, zero Hugging Face call)**.
   - Otherwise, `OpenDI` either computes a graded `DEEP_ESCALATED` synthesis (invoking `OpenDC` HF mask + `OpenGI` residual transport) or returns `ABSTAINED_REQUIRES_OPENDC`.

---

## 5. Pluggable Transport Backends (`PrimeBusTransport`)

All four models depend strictly on the abstract `PrimeBusTransport` interface:

```python
class PrimeBusTransport(Protocol):
    def send(self, message: Any) -> Any: ...
    def subscribe(self, endpoint: BusEndpoint, handler: Callable[[Any], Any]) -> None: ...
    def audit_log(self) -> Tuple[BusAuditRecord, ...]: ...
```

| Backend Class | Execution Topology | Serialization | Primary Use Case |
| :--- | :--- | :--- | :--- |
| **`InProcessBus`** | Single Python process | Frozen dataclasses + zero-copy NumPy read-only views | Deterministic unit tests, `Gate 1–5` benchmarks, embedded local SDK |
| **`MultiprocessIPCBus`** | Spawned OS worker processes (`PID_GI != PID_DI != PID_DC`) | Pickle-safe frozen dataclasses + `multiprocessing` queues/pools | Concurrent Tier-1 `OpenGI` evolution / `OpenDI` synthesis / `OpenDC` HF masking without GIL contention |
| **`HTTPJSONBus`** | Distributed nodes (Cloud `GI/DI/DC` + Edge `CI` client) | Canonical JSON + `schema_hash` SHA-256 verification | FastAPI commercial `OpenCI` gateway calling remote `OpenDI`/`OpenDC` servers |

Every transport backend passes through **one shared `PrimeBusACLValidator`** so the Air-Gap Firewall invariant (`OpenCI -/-> OpenDI/OpenGI`) cannot be bypassed by switching deployment modes.
