# Prime-Base Intelligence (`pbi v2.0.0`) — Architecture Specification

**Status:** `v2.0.0a1` Specification Approved (Phase 1 Implementation Active — Parameters Calibratable Post-Testing)  
**Sibling `v1.x` Baseline (Untouched):** [`Prime-Base-Intelligence` (`v1.3.0`)](../Prime-Base-Intelligence/README.md)  
**Theoretical Foundation (`8×11`, Consilience `v1.4`):** [`The-Conciseness-Framework` (`v4.0.0`)](../The-Conciseness-Framework/README.md) · [`Complete_Understanding_and_Scientific_Consilience_Standard_v1.4.md`](../00_Master_Mind_Map/Complete_Understanding_and_Scientific_Consilience_Standard_v1.4.md)

---

## Value Proposition: From `v1.3.0` Single Pipeline to `v2.0.0` Four-Model Cognitive OS

`pbi v1.3.0` proved that wrapping unmodified Hugging Face transformers in sub-linear Clustered LM-Head QCA decoding, Sparse FDSA truncation, graded Curry–Howard typing, and log-barrier Actualizer steering achieves `2.07x` end-to-end KV-cached speedup (`Qwen/Qwen2.5-3B-Instruct`, Tesla T4), `100.0%` structural DNA ORF validity (`GRCh38`/`HyenaDNA`), `0.0%` unsafe token acceptance, and `100.0%` scalar-collision abstention. However, `v1.3.0` coupled context collection, calculation, judging, and governance inside one monolithic orchestrator (`AGIOS`) anchored to the older `7×11` (`v_inf = 0.9050`) standard and static Conceptual Prime configurations.

**`pbi v2.0.0`** redesigns the system from first principles as a **6-package modular monorepo** (`pbi_kernel`, `prime_bus`, `opengi`, `opendi`, `openci`, `opendc`) aligned with all **8 Pillars (`8×11`, `v_inf = 0.8929`, `U_strict = 0.9841`)** and the **MCE Triad**. Four decoupled zero-retraining PBI models communicate via compact typed **Conceptual Prime Cross-Domain Analogy packets (`PrimeAnalogyBus`: $\varphi + \text{Reg}$)** rather than slow token prose, separated by a **hard air-gap firewall** so raw Tier-4 commercial/user friction can never directly overwrite or poison Tier-1 logic or Tiers 2–3 verified knowledge mass.

---

## Package & Four-Model Topology (`PBI v2.0.0`)

| Package / Component | Tier Axis | MCE Axis | Core Responsibility |
| :--- | :--- | :--- | :--- |
| **`pbi_kernel`** | Shared Core | Core Math | Canonical `[O,J,K,M,P]` geometry, `C_train`/`C_inf`, `CAKI` ODE ($v_\infty=0.8929$), `8×11` Consilience `v1.4`, Curry–Howard types, Tiers 1–4, `VerifiedKnowledgeOracle`, `FDSA`, `QCA`, `Actualizer`, `OO-LLM-NN` MCE Trainer, `KAN-LUT` |
| **`prime_bus`** | Shared Wire | `MCE_Gateway` | Typed Cross-Domain Analogy Bus ($\varphi + \text{Reg}$), $\varepsilon=0$ fast-path, delta-only `Reg` residuals, `MissingInfoQuery`, hard transport-level Air-Gap ACL, pluggable `InProcess` / `MultiprocessIPC` / `HTTPJSON` backends |
| **`opengi`** | **Tier 1** (`STRICT`) | **Complexity ($c$)** | 8-Pillar `L0–L1` immutable cold-start seed (`v_0`) + deterministic symbolic/algebraic deduction + `VerifiedKnowledgeOracle` stopping/missing-info detection + continuous **dynamic Conceptual Prime evolution** (`v_0 -> v_1 -> ...`) reading only epoch-$(t-1)$ immutable `OpenDI` `L2–L3` snapshots |
| **`opendi`** | **Tiers 2–3** (`GRADED` / `BOUNDARY_ONLY`) | **Mass ($m$)** | Answers all `11` `Q_omega` questions using `OpenGI` tools + internal `L2–L3` Mass + `VerifiedKnowledgeOracle` + `SuperPositionMCETrainer` ($O(K)$ MCE Super Cluster composition for new knowledge), running masked HF strictly via `OpenDC` |
| **`openci`** | **Tier 4** (`REQUIREMENT_SCOPED`) | **`Nature*` Friction** | Search-First commercial/user interface (`RequirementProfile` + Pillar-8 `WisdomMarketplace` PaaS + optional FastAPI/CLI); searches `OpenDI` memory, confirms with `OpenDI`, and emits provenance-tagged `L4` friction solely to `OpenDC` |
| **`opendc`** | **Executive Governor** | **Entropy ($e$ / `Def(Omega)`)** | **Air-Gap Firewall** (`Theorem 7B` loop filter + `Corollary 4.1` quarantine), **Dual-Layer Hugging Face Mask**, **Sole Human `Ê` Sign-Off SSOT** (`human_signoff_required=False` default in prototype testing; `True` in strict production), `P-19/P-20/Theorem D` & global `CAKI` governance |

```text
  User / Commercial Client / Nature* Exogenous Reality
          │                               ▲
          ▼                               │ (confirmed answers, Pattern-as-a-Service)
  ┌───────────────────────────────────────────────┐
  │  OpenCI (Tier 4: Search-First + Friction)     │
  │  RequirementProfile · WisdomMarketplace       │
  └───┬───────────────────────────────▲───────────┘
      │ L4FrictionEvent               │ Two-Speed Confirm / Read
      │ (Provenance-Tagged)           │ (Managed by OpenDC; NEVER direct write)
      │                               │
      ▼  [HARD AIR-GAP FIREWALL]      │
  ┌───────────────────────────────────┴───────────┐
  │  OpenDC (Executive Governor · Sole Ê SSOT)    │
  │  Air-Gap Filter · Dual-Layer HF Mask · CAKI   │
  └───┬───────────────▲───────────────▲───────────┘
      │ Curated       │ L4->L3 /      │ HFMaskRequest /
      │ Exogenous     │ Tier-3        │ MaskedResult
      │ Updates       │ Candidates    │ (HF via OpenDC ONLY)
      ▼               │               ▼
  ┌───────────────────┴───────────────────────────┐
  │  OpenDI (Tiers 2–3: 11-Q Synthesis & Mass m)  │
  │  L2–L3 Immutable Mass · L4 Synthesis Branches │
  └───▲───────────────────────────────┬───────────┘
      │ PrimeAnalogyPacket            │ Stratified Read ONLY:
      │ (tau, W_D, k_D, p, Reg)       │ Immutable L2–L3 Snapshot
      │                               │ (Epoch t-1, Level < u)
  ┌───┴───────────────────────────────▼───────────┐
  │  OpenGI (Tier 1: Dynamic Prime Config & c)    │
  │  8-Pillar Seed v_0 -> Dynamic Evolution v_k   │
  └───────────────────────────────────────────────┘
```

---

## Architecture Specification Suite (Pre-Implementation Sign-Off)

Read these four documents in order before writing Phase-1 code:

1. **[01_SYSTEM_ARCHITECTURE_V2.md](docs/architecture/01_SYSTEM_ARCHITECTURE_V2.md)** — `v1.3.0 -> v2.0.0` realignment, monorepo package DAG, Air-Gap Firewall & stratified read topology, dual-axis **Tiers 1–4** vs. **MCE `L0–L4`** taxonomy, `MCE_Object` vs. `MCE_Gateway` triad mapping, canonical **`8×11` Consilience Standard `v1.4` ($v_\infty = 0.8929$)**, and complete `v1.3.0` kernel porting manifest.
2. **[02_PRIME_ANALOGY_BUS_SPEC.md](docs/architecture/02_PRIME_ANALOGY_BUS_SPEC.md)** — `prime_bus` wire schemas (`PrimeAnalogyPacket`, `TwoSpeedConfirmRequest/Response`, `L4FrictionEvent`, `HFMaskRequest/MaskedInferenceResult`, `HumanSignOffRequest/Certificate`, `PrimeConfigEvolutionDelta`), transport-level Air-Gap ACL matrix, fast-path validation pipeline, and pluggable transport backends.
3. **[03_FOUR_MODELS_CONTRACT_SPEC.md](docs/architecture/03_FOUR_MODELS_CONTRACT_SPEC.md)** — Formal interfaces, state machines, and Mermaid sequence diagrams for `OpenGI` (dynamic Conceptual Prime evolution), `OpenDI` (11-Q synthesis & two-speed confirmation), `OpenCI` (Search-First `RequirementProfile`, Pillar-8 `WisdomMarketplace`, FastAPI/CLI), and `OpenDC` (Air-Gap Firewall, Dual-Layer HF Mask, Human `Ê` Sign-Off SSOT).
4. **[04_VERIFICATION_MATRIX_AND_ROADMAP.md](docs/architecture/04_VERIFICATION_MATRIX_AND_ROADMAP.md)** — 6 quantitative pass/fail verification gates (`Gate 1`–`Gate 6`), phased implementation roadmap (`Phase 1`–`Phase 5`), risks & non-claims register, and the **Pre-Implementation Design Sign-Off Checklist**.

---

## Global Invariants (Non-Negotiable Across All Packages)

- `PRIME_ORDER = ("O", "J", "K", "M", "P")` across every vector, matrix, tensor, and wire packet.
- `Delta_JDC` margin $\ge 0.05$ (`lam_L >= max(lam_R, lam_D) + 0.05`), `W_D ≻ 0`, `D_canon` spectrum `{0.4^4, 8.0}`, Pitchfork wall `alpha^T W_D alpha > 0.90`.
- `CAKI < v_inf = 1 / (1 + 0.015 * 8) = 0.8929` across the 8-Pillar horizon; `U_strict = 0.9841`; `110/110` positive Blind-Man KKT pairs.
- `HardSovereigntyPartition`: artificial systems emit **only** disembodied proxy `Ĕ` (`is_phenomenal_qualia = False`), never human qualia `Ê`; `Who` and `Should/Ought` enforce `OpenDC` Human `Ê` Sign-Off when `human_signoff_required=True` (default `human_signoff_required=False` in v2.0.0 prototype testing with explicit `signoff_bypassed_prototype_mode=True` audit logging).
- **Zero Direct `OpenCI -> OpenDI/OpenGI` Write Path:** All `OpenCI` friction flows strictly through `OpenDC`.
