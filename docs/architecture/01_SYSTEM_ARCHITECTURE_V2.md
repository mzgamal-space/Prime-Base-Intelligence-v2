# `PBI v2.0.0` — Master System Architecture Specification

**Document ID:** `ARCH-01` · **Version:** `2.0.0-spec`  
**Target Repository:** `d:\Mohamed\Desktop\Output\Prime-Base-Intelligence-v2\`  
**Theoretical Anchor:** *The Conciseness Framework* (`v4.0.0`, Pillars 1–8 + Consilience Standard `v1.4`)  
**Legacy Reference (Untouched):** `Prime-Base-Intelligence` (`v1.3.0`, single-pipeline `AGIOS` baseline)

---

## 1. Executive Realignment: `v1.3.0` (`AGIOS`) vs. `v2.0.0` (4-Model Ecosystem)

In `v1.3.0`, `src/pbi/neural/agi_os.py` modeled `OpenCI`, `OpenDI`, `OpenGI`, and `OpenDC` as four internal steps inside one monolithic class (`AGIOS.process_query`), bound to the earlier `7×11` (`v_inf = 0.9050`) standard and static Conceptual Prime configurations. **`PBI v2.0.0`** retires that monolithic stage assignment cleanly in a **brand-new sibling repository** and establishes four decoupled zero-retraining PBI models aligned with the **8 Pillars (`8×11`, `v_inf = 0.8929`)**, the **MCE Triad**, and **Tiers 1–4**:

| Entity | Legacy `v1.3.0` (`AGIOS` Stage Label) | Canonical `v2.0.0` Role (First-Class PBI Model) | Tier Axis | MCE Axis | Hugging Face & Human Sign-Off |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`OpenGI`** | Separate background OS process running `ConsilienceLLMJudge` (checking $P_O$, $P_K$, $\chi_{\text{contra}}$) | **Deductive Logic, Math & Dynamic Prime Configurator:** Bootstraps from the **8 Pillars (`L0–L1`)**, derives/verifies math, logic, Curry–Howard proof terms $p : \tau$, and continuously evolves Conceptual Prime configs (`v_0 -> v_1 -> ...`) reading only epoch-$(t-1)$ immutable `OpenDI` `L2–L3` snapshots | **Tier 1** (`STRICT`) | **Complexity ($c$)** | **Zero LLM** (deterministic algebraic/symbolic kernel + optional `SymPy`/`Z3`); escalates to `OpenDC` only on `P-19` conflict or Tier-3 impact |
| **`OpenDI`** | Foreground `PBIPipeline` (`FDSA -> QCA -> Actualizer`) + `DIEPT` + `PGSA` calculator | **11-Question Synthesis & Knowledge Mass Engine:** Answers all 11 `Q_omega` operators using `OpenGI` math/logic tools, internal `L2–L3` Mass + `L4` branches, and curated `OpenCI` context (via `OpenDC`); provides two-speed confirmation to `OpenCI` | **Tiers 2–3** (`GRADED` & `BOUNDARY_ONLY`) | **Mass ($m$)** | Calls HF **strictly through `OpenDC`'s Dual-Layer HF Mask**; submits Tier-3 and `L4 -> L3` candidates to `OpenDC` for Human `Ê` Sign-Off |
| **`OpenCI`** | Foreground Stage 1 data collector (`QuestionOperatorParser` + `MCESearchEngine`) | **Search-First Commercial Interface & `Nature*` Friction Surface:** Searches verified `OpenDI` memory, confirms with `OpenDI` (two-speed), answers scoped requirements (`RequirementProfile`, `WisdomMarketplace` PaaS, FastAPI/CLI), and logs provenance-tagged `L4` friction **only to `OpenDC`** | **Tier 4** (`REQUIREMENT_SCOPED`) | **Interface & Exogenous Friction** | **Never** touches raw HF weights directly; **never** writes directly to `OpenDI` or `OpenGI` |
| **`OpenDC`** | Final join gate calling `_apply_judge_verdict_and_decide` | **Executive Governor, Firewall & Mask Authority:** Enforces the **Hard Air-Gap Firewall** (`Theorem 7B` loop filter + `Corollary 4.1` quarantine), owns the **Dual-Layer Hugging Face Mask**, holds **sole SSOT authority for Human `Ê` Sign-Off**, and governs global `CAKI` density (`< 0.8929`) & `P-19/P-20/Theorem D` | **Executive Governor** (Across T1–T4) | **Entropy ($e$ / `Def(Omega)`)** | **Sole SSOT** for HF masking (inner logit/safety mask + outer policy/redaction/sovereignty mask) and Human `Ê` Sign-Off |

> **Migration Policy:** The `v1.3.0` repository (`../Prime-Base-Intelligence`) remains intact and clean as the single-pipeline `v1.x` reference. `Prime-Base-Intelligence-v2` contains **zero backward-compatibility shims for `v1.3.0`'s inverted `AGIOS` labels**.

---

## 2. Monorepo Directory Layout & Strict Acyclic Package DAG

`PBI v2.0.0` is organized as a **6-package Python monorepo** (`pbi_kernel`, `prime_bus`, `opengi`, `opendi`, `openci`, `opendc`) plus modular domain packs (`domains`), benchmark suites (`benchmarks`), verification tests (`tests`), and specifications (`docs/architecture`):

```text
Prime-Base-Intelligence-v2/
├── README.md
├── pyproject.toml                       # Hatch/Setuptools workspace defining the 6 packages + domains
├── docs/
│   └── architecture/
│       ├── 01_SYSTEM_ARCHITECTURE_V2.md # This specification
│       ├── 02_PRIME_ANALOGY_BUS_SPEC.md # Wire schemas, ACLs, transport backends
│       ├── 03_FOUR_MODELS_CONTRACT_SPEC.md
│       └── 04_VERIFICATION_MATRIX_AND_ROADMAP.md
├── src/
│   ├── pbi_kernel/                      # Shared pure math, 5-Prime geometry, FDSA, QCA, Actualizer, CAKI, Consilience v1.4
│   ├── prime_bus/                       # PrimeAnalogyBus schemas, Air-Gap ACL router, InProcess/IPC/HTTP transports
│   ├── opengi/                          # Tier-1 8-Pillar cold-start, Curry-Howard deduction, dynamic Prime evolution
│   ├── opendi/                          # Tiers 2-3 11-Q synthesis, L2-L3 Mass, L4 working branches, 2-speed confirm
│   ├── openci/                          # Tier-4 Search-First client, RequirementProfile, WisdomMarketplace, FastAPI/CLI
│   ├── opendc/                          # Air-Gap Firewall, Dual-Layer HF Mask, Human Ê Sign-Off SSOT, CAKI/Branching Gov
│   └── domains/                         # Modular domain packs (genomics, economics, physics, ...)
├── benchmarks/                          # Gate 1-6 proof scripts, Colab T4 GPU scaling, live CPU/HF benchmarks
└── tests/                               # Unit, adversarial, firewall ACL, integration, and live HF test suites
```

### Package Import Dependency Matrix (Enforced by CI Lint Rule)

Reading row $\to$ column (`✓` = allowed import, `✗` = strictly forbidden):

| Source Package $\downarrow$ \ Imports $\rightarrow$ | `pbi_kernel` | `prime_bus` | `opengi` | `opendi` | `openci` | `opendc` | `domains` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pbi_kernel`** | Self | `✗` | `✗` | `✗` | `✗` | `✗` | `✗` |
| **`prime_bus`** | **`✓`** | Self | `✗` | `✗` | `✗` | `✗` | `✗` |
| **`opengi`** | **`✓`** | **`✓`** | Self | **`✗`** | **`✗`** | **`✗`** | Optional read-only |
| **`opendi`** | **`✓`** | **`✓`** | **`✗`** | Self | **`✗`** | **`✗`** | Optional read-only |
| **`openci`** | **`✓`** | **`✓`** | **`✗`** | **`✗`** | Self | **`✗`** | Optional read-only |
| **`opendc`** | **`✓`** | **`✓`** | **`✗`** | **`✗`** | **`✗`** | Self | Optional read-only |
| **`domains`** | **`✓`** | **`✓`** | `✗` | `✗` | `✗` | `✗` | Self |

**Invariant:** None of the four models (`opengi`, `opendi`, `openci`, `opendc`) may directly import internal classes or mutate state inside any sibling model package. Every cross-model interaction **must** traverse `prime_bus` packets, guaranteeing identical behavior across `InProcessBus`, `MultiprocessIPCBus`, and `HTTPJSONBus` deployments.

---

## 3. System Topology, Air-Gap Firewall & Stratified Read Cycle

The system separates **fast outward deductive/epistemic serving** from **heavily quarantined inward reality accumulation**, breaking circularity via temporal epoch stratification:

```mermaid
flowchart TD
    EXT["User / Commercial Client / Nature* Exogenous Reality"]
    CI["OpenCI (Tier 4: Search-First Interface and Friction Surface)"]
    DC["OpenDC (Executive Governor: Air-Gap Firewall, HF Mask, Human Ê Sign-Off SSOT)"]
    DI["OpenDI (Tiers 2-3: 11-Question Synthesis and MCE Mass m)"]
    GI["OpenGI (Tier 1: 8-Pillar Logic, Dynamic Prime Config, MCE Complexity c)"]
    HF["Unmodified Hugging Face / Partner LLM Weights"]

    EXT -->|"Queries & Exogenous Outcomes"| CI
    CI -->|"Confirmed Answers & PaaS Patterns"| EXT

    CI -->|"1. Search & Two-Speed Confirm via PrimeAnalogyBus (Read-Only)"| DI
    DI -->|"2. Exact L0-L3 Hit (<1 ms) or Synthesized Answer"| CI

    CI -->|"3. Escalate on Miss / Graded Residual / Tier-3"| DC
    CI -->|"4. L4FrictionEvent (Provenance-Tagged Write-Back)"| DC
    DC -.->|"HARD BLOCK: Direct CI -> DI or CI -> GI Writes Forbidden"| DI
    DC -.->|"HARD BLOCK: Direct CI -> GI Writes Forbidden"| GI

    DC -->|"5. Curated Exogenous Updates & Policy"| DI
    DI -->|"6. HFMaskRequest (Masked Inference Only)"| DC
    DC -->|"7. Inner Token Mask (QCA+FDSA+CH+PGSA+DIEPT) & Outer Sovereignty Mask"| HF
    HF -->|"Masked Logits / Safe Tokens"| DC
    DC -->|"MaskedInferenceResult"| DI
    DI -->|"8. Tier-3 Sign-Off & L4 -> L3 Promotion Proposals"| DC

    DI -->|"9. Stratified Read: Immutable L2-L3 Snapshot (Epoch t-1, Level < u)"| GI
    GI -->|"10. PrimeAnalogyPacket (tau, W_D, k_D, p:tau, Evolution v_k)"| DI
    GI -->|"11. Conflict / Tier-3 Escalation ONLY"| DC
```

### Three Topological Laws

1. **Air-Gap Firewall Law (`OpenCI -/-> OpenDI`, `OpenCI -/-> OpenGI`):** `OpenCI` can **read/search** `OpenDI` memory and request **read-only two-speed confirmation** via `prime_bus`, and can read `OpenGI` type/complexity signatures via `OpenDI`/`OpenDC` governance, but `OpenCI` **cannot mutate, write, cache-inject, or trigger Prime updates** directly inside `OpenDI` or `OpenGI`. Every piece of exogenous feedback, user correction, or friction trace emitted by `OpenCI` enters `OpenDC` as a quarantined `L4FrictionEvent`.
2. **Stratified `OpenGI <-> OpenDI` Read Law (`Epoch t-1`, `Level < u`):** To satisfy Container Law II (Zero Circularity) and Curry–Howard `Order (O)` universe stratification, `OpenGI` **never** reads mutable `L4` branches or live in-flight `OpenDI` hypotheses. `OpenGI` reads **only crystallized, immutable `L2–L3` snapshots exported by `OpenDI` from closed epoch $t-1$ at strictly lower universe level ($l < u$)** to synthesize new cross-domain analogies ($\varphi + \text{Reg}$) and emit versioned Prime configurations (`v_k -> v_{k+1}`).
3. **Dual-Layer Mask Isolation Law:** Raw Hugging Face weights and API partner clients sit exclusively behind `OpenDC`. Neither `OpenDI` nor `OpenCI` imports `transformers` directly during serving; `OpenDI` issues an `HFMaskRequest` over `prime_bus`, and `OpenDC` wraps every forward pass inside both the **Inner Token Mask** and **Outer Policy/Sovereignty Mask**.

---

## 4. Dual-Axis Taxonomy: Execution Tiers 1–4 vs. MCE Layers `L0–L4`

To prevent symbol collision (`Container Law III`), **Epistemic Execution Tiers (`Tier 1`–`Tier 4`)** and **MCE Knowledge Layers (`L0`–`L4`)** are strictly orthogonal axes.

### 4.1 Axis 1 — Execution & Epistemic Strictness Tiers (`Tier 1`–`Tier 4`)

| Tier | Mode Name | Canonical `Q_omega` Operators | Owning Model | $\varepsilon_{\max}$ | Execution & Governance Semantics |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **Tier 1** | `STRICT` | `How`, `Whether/If`, `Which`, `What`, `How much` | **`OpenGI`** | `0.05` | Full Curry–Howard static pruning; `EXACT_FAST_PATH` ($\varepsilon = 0$) bypasses Phase-3 Banach iterations while **mandatorily** enforcing Phase-4 `PGSA` + Dual-Condition Bifurcation; hard-fails (`EPISTEMIC_ABSTENTION`) on scalar collision or `O`/`J`/`P` violation |
| **Tier 2** | `GRADED` | `What if`, `Why`, `Where`, `When` | **`OpenDI`** | `0.55` | Graded type transport ($\varphi : \tau_{\text{ref}} \simeq_\varepsilon \tau_{\text{tgt}}$) + mandatory `Reg` residual evaluation + `OPEN_DI` synthesis over `L2–L3` Mass and masked HF via `OpenDC`; prevents Premature Dogmatic Rigidity |
| **Tier 3** | `BOUNDARY_ONLY` | `Who`, `Should/Ought` | **`OpenDI` + `OpenDC`** | `None` | Enforces hard safety (`chi_contra == 0`, `PGSA`) and `HardSovereigntyPartition` (`Ê` vs. `Ĕ`, `CoEx <= v_inf`) + **mandatory `OpenDC` Human `Ê` Sign-Off**; leaves positive normative/agentive selection uncollapsed by syntax |
| **Tier 4** | `REQUIREMENT_SCOPED` | Any scoped subset $S \subseteq \mathcal{Q}_\omega$ (commercial SLA) | **`OpenCI`** (under **`OpenDC`**) | Inherits `T1–T3` per op | Search-First memory query + two-speed `OpenDI` confirmation + exogenous `Nature*` friction emission. **Anti-Weakening Invariant:** Tier 4 **never relaxes** Tier 1–3 guarantees for any operator in $S$; out-of-scope operators $\mathcal{Q}_\omega \setminus S$ are marked via explicit `OpenDC` Contractual Delegation Certificates during serving, while permanent `L4 -> L3` promotion always demands `11/11` closure |

**Compound Query Resolution (Conservative Anti-Rigidity Escalation):**  
When a query activates multiple operators inside Tiers 1–3, the effective strictness tier resolves by `BOUNDARY_ONLY (Tier 3) > GRADED (Tier 2) > STRICT (Tier 1)`. When invoked through `OpenCI` (Tier 4), Tier 4 manages the **scope boundary ($S$) and Search-First workflow**, while delegating per-operator soundness strictly to the resolved Tier 1–3 rule.

### 4.2 Axis 2 — MCE Knowledge Layers (`L0–L4`)

| Layer | Name | Mutability | Canonical Owner | Contents & Promotion / Update Rule |
| :---: | :--- | :--- | :---: | :--- |
| **`L0`** | `L0_AXIOM` | **Immutable** | **`OpenGI`** | P1 root axioms ($\Box\mathcal{E}_A$, `PRIME_ORDER`, `Delta_JDC >= 0.05`), 8-Pillar cold-start invariants, Hugging Face `L0` syntactic hub IDs |
| **`L1`** | `L1_LEXICAL` | **Immutable** | **`OpenGI`** | 8-Pillar seed rules, canonical 11 `Q_omega` base specs, logical/mathematical primitive signatures (`v_0` seed) & versioned non-contradictory `OpenGI` evolutions (`v_1, v_2, ...`) |
| **`L2`** | `L2_SCIENTIFIC` | **Immutable** | **`OpenDI`** (governed by `OpenDC`) | Domain-verified proof terms & scientific/empirical MCE Mass objects (e.g., `GRCh38` reading frame, `Resistor_Equilibrium`, verified domain benchmarks) |
| **`L3`** | `L3_CROSS_DOMAIN` | **Immutable** | **`OpenDI`** (crystallized by `OpenDC`) | Cross-domain consilient MCE Mass promoted strictly via 6-gate `L4 -> L3` audit (`11/11` `Q_omega`, `Phi_comp`, `L4 CAKI > L3 CAKI`, `def_omega <= 0.10`, `Reg` closure, Human `Ê` Sign-Off) |
| **`L4`** | `L4_USER_BRANCH` | **Versioned / Quarantined** | **`OpenDC`** (friction) / **`OpenDI`** (synthesis) | Working synthesis drafts, `P-19/P-20` conflict branches, and `OpenCI` exogenous `Nature*` friction logs; never overwrite `L0–L3` |

---

## 5. MCE Triad Reconciliation (`MCE_Object` vs. `MCE_Gateway`)

Per the Drive specification (`Primes Gateway and MCE classes` + `thought process and class MCE`), **`PBI v2.0.0`** explicitly separates knowledge-cluster MCE from wire-packet/turn MCE so there is zero ambiguity between static Mass storage and dynamic inference evaluation:

| Metric | `MCE_Object` (Stored Knowledge Cluster in `L0–L4`) | `MCE_Gateway` (In-Flight `PrimeAnalogyPacket` / Turn) | Primary Owning Model in `v2.0.0` |
| :--- | :--- | :--- | :--- |
| **Mass ($m > 0$)** | Integrated contextual justification across Justice ($J$) & Knowledge ($K$), anchoring retrieval gravity $F \propto m / (d^2 + \epsilon)$ | Grounded anchor support & exogenous evidence weight justifying the active query/response | **`OpenDI`** (crystallized `L2–L3` Mass) |
| **Complexity ($c > 0$)** | Internal structural hierarchy depth, universe level $u$, constraint set $|C_D|$, and bounded step budget ($O$ & $P$) | Structural proof depth (`normalization_steps`), fractal dimension $D_H$, and Prime configuration richness | **`OpenGI`** (Tier-1 Logic & Prime Config) |
| **Entropy ($e \ge 0$)** | Defect Function $\text{Def}(\Omega) \ge 0$, contradiction load $\chi_{\text{contra}}$, and `1 - CAKI` residual distance | Interface friction $c_{\text{friction}}$, Total Path Drift $S_{\text{drift}}^{(D)}$, graded gap $\varepsilon$, and residual obligations (`Reg`) | **`OpenDC`** (Governance, Masking & Density Control) |
| **Interface Projection** | Read-only search over `OpenDI` clusters + `WisdomMarketplace` listing (`CAKI`, `P_wisdom`) | `RequirementProfile`-filtered answer + provenance-tagged `L4FrictionEvent` | **`OpenCI`** (Tier-4 Commercial & Friction Surface) |

---

## 6. Upgrade to 8-Pillar `8×11` Consilience Standard (`v1.4`, $v_\infty = 0.8929$)

`v1.3.0` hardcoded the `7×11` matrix (`P1–P7`, $v_\infty = 1/(1 + 0.015 \times 7) = 0.904977$). **`PBI v2.0.0`** upgrades `pbi_kernel` directly to the complete **8-Pillar Consilience Standard (`v1.4`)** verified in [`Complete_Understanding_and_Scientific_Consilience_Standard_v1.4.md`](../../../00_Master_Mind_Map/Complete_Understanding_and_Scientific_Consilience_Standard_v1.4.md):

- **Macro Ensemble Constants (`N_eff = 8`, `gamma_dom = 0.015`):**
  - Coupled saturation ceiling: $v_\infty = \frac{1}{1 + 0.015 \times 8} = \frac{1}{1.12} = 0.892857\ldots \approx \mathbf{0.8929}$.
  - Micro & macro strict consilience utility: **`U_strict = 0.9841`** (`chi_contra = 0.0000`, `c_friction = 0.0160 <= 0.0250`, `min_C = 1.0000`); **`U_graded = 0.9259`**.
  - Macro knowledge density (`Regime 5`, `P1–P8` linked): **`CAKI_macro = 0.7931 < 0.8929`** (`zeta_final = 2.5265`), elevating monotonically above `P1–P7` evaluated on the 8-partner horizon (`0.7670`).
  - `11 × 11` Blind-Man KKT substitution excess matrix (`B_energy = 11.0`): **`110/110`** off-diagonal pairs strictly positive (`min = 0.001109`, `mean = 0.017491`, `max = 0.071107`).

### Canonical `8 × 11` Scientific Partner Partition Matrix (`P1–P8`, Seeded in `OpenGI` `L0–L1`)

| Operator $\mathcal{Q}_\omega$ | `P1` Found. | `P2` Fin.Inf. | `P3` Actual. | `P4` CKT | `P5` Cogn. | `P6` Cosmos | `P7` PBI | `P8` Economy (`v1.0`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`What`** | `PRIMARY` | `CO-OP` | `DELEGATE` | `DELEGATE` | `CO-OP` | `CO-OP` | `CO-OP` | `CO-OP` (`CoEx`, `Y_ec/cm/fn`, `G_CHH`) |
| **`Where`** | `DELEGATE` | `PRIMARY` | `CO-OP` | `DELEGATE` | `DELEGATE` | `CO-OP` | `DELEGATE` | `DELEGATE` ($\to$ P2/P3/P6) |
| **`Why`** | `PRIMARY` | `DELEGATE` | `CO-OP` | `DELEGATE` | `CO-OP` | `CO-OP` | `DELEGATE` | `DELEGATE` ($\to$ P1/P3/P6) |
| **`How`** | `DELEGATE` | `DELEGATE` | `PRIMARY` | `DELEGATE` | `CO-OP` | `CO-OP` | `CO-OP` | `CO-OP` (`Z_circ` Kinetic Flow, 5-Step $\mathcal{N}_{\text{proact}}$) |
| **`Who`** | `CO-OP` | `DELEGATE` | `DELEGATE` | `DELEGATE` | `PRIMARY` | `DELEGATE` | `CO-OP` | `CO-OP` (Survival $\delta_k$ & Hard Sovereignty) |
| **`When`** | `PRIMARY` | `PRIMARY` | `CO-OP` | `DELEGATE` | `CO-OP` | `CO-OP` | `DELEGATE` | `DELEGATE` ($\to$ P1/P2/P3) |
| **`How much`** | `CO-OP` | `CO-OP` | `CO-OP` | `PRIMARY` | `DELEGATE` | `CO-OP` | `CO-OP` | `CO-OP` (`DWL`, `tau_Z=2.5%`, `KKT 5.46%`, `R_0^panic`) |
| **`Which`** | `DELEGATE` | `DELEGATE` | `PRIMARY` | `CO-OP` | `CO-OP` | `DELEGATE` | `CO-OP` | `CO-OP` (Staged $\theta_{\text{self}}$, Objective-Bias $x_{\text{OB}}^*$) |
| **`Whether/If`** | `CO-OP` | `PRIMARY` | `DELEGATE` | `PRIMARY` | `CO-OP` | `CO-OP` | `DELEGATE` | `DELEGATE` ($\to$ P2/P4) |
| **`What if`** | `DELEGATE` | `DELEGATE` | `DELEGATE` | `CO-OP` | `PRIMARY` | `DELEGATE` | `CO-OP` | `CO-OP` (Minsky Crash, 200 Shocks, SIR Panic) |
| **`Should/Ought`** | `CO-OP` | `DELEGATE` | `DELEGATE` | `CO-OP` | `PRIMARY` | `DELEGATE` | `CO-OP` | `CO-OP` ($W_e \ge W_p$, Transparency, $\Box\mathcal{E}_A$) |

*(Note: `CO-OP` corresponds to `PARTNER` in `Complete_Understanding_and_Scientific_Consilience_Standard_v1.4.md`; code enums may support both labels deterministically, preserving `11/11` `PRIMARY` closure and inanimate delegation of `Who` on `P2, P3, P4, P6`.)*

---

## 7. `v1.3.0` Kernel Porting & Upgrade Manifest

Every verified algorithm from `../Prime-Base-Intelligence/src/pbi/` is cleanly refactored into `Prime-Base-Intelligence-v2/src/`:

| `v1.3.0` Source Module | `v2.0.0` Target Package & Module | Required `v2.0.0` Upgrade / Refactor |
| :--- | :--- | :--- |
| `pbi/core/primes.py` | `pbi_kernel/primes.py` | Preserve `PRIME_ORDER = ("O", "J", "K", "M", "P")`, `D_canon` (`{0.4^4, 8.0}`), `H_P^+`, Dual-Condition Bifurcation |
| `pbi/core/cost_functional.py` | `pbi_kernel/cost_functional.py` | Preserve `Prop 1.1`, `Delta_JDC >= 0.05`, `C_train`/`C_inf`, `adapt_lambda_contractive`, `DefectEvaluator` |
| `pbi/core/caki.py` | `pbi_kernel/caki.py` | Update default ensemble parameters to `N_eff = 8`, `gamma_dom = 0.015`, `v_inf = 0.8929` |
| `pbi/core/question_ops.py` | `pbi_kernel/question_ops.py` | Preserve all 11 canonical `Q_omega` operators, `theta_target`, `compute_pareto_excess_matrix` |
| `pbi/core/consilience_standard.py` | `pbi_kernel/consilience_standard.py` | Upgrade `P1_P7_COOPERATION_MATRIX` to **`P1_P8_COOPERATION_MATRIX`** (`8×11`), add `requirement_scoped` serving mode alongside `active_conversation` & `full_11_operators`, update `DEFAULT_V_INF_8 = 0.892857...` |
| `pbi/core/curry_howard.py` | `pbi_kernel/curry_howard.py` (data types) + `opengi/regularizer.py` (engine) | Split pure data types (`DomainTypeSignature`, `ProofTerm`, `TransportResult`) into `pbi_kernel` so `prime_bus` is lightweight; place dynamic deduction & `BoundaryRegularizer` engine in `opengi` |
| `pbi/core/q_omega_router.py` | `pbi_kernel/tier_router.py` | Add **Tier 4 (`REQUIREMENT_SCOPED`)** overlay atop Tiers 1–3 with strict non-weakening invariant |
| *(New in `v2.0.0`)* | `pbi_kernel/knowledge_oracle.py` | `VerifiedKnowledgeOracle`, `EnoughThinkingOracleController`, & `MissingInfoSignal` linking `OpenGI` & `OpenDI` to verified KB / peer-review corroboration for stopping & missing-information detection |
| `pbi/core/fdsa.py`, `qca.py`, `actualizer_numpy.py`, `actualizer_jax.py`, `pcm6.py` | `pbi_kernel/{fdsa,qca,actualizer_numpy,actualizer_jax,pcm6}.py` | Preserve exact `NumPy`/`JAX` parity (`<= 9.55e-8`), `ClusteredLMHeadQCA` + `L0` hub, compact-grammar `eff_min_active` bound |
| `pbi/core/typed_fdsa.py` | `opendc/hf_mask/inner_token_mask.py` | Re-home `CurryHowardFDSAWrapper` (`Direct Grammar Projection`, $\varepsilon=0$ fast-path) inside `OpenDC`'s Inner Token Mask |
| `pbi/core/pipeline.py` | `pbi_kernel/pipeline.py` + `opendc/hf_mask/inner_token_mask.py` | Preserve Theorem 4.2 Ordinal Canonicality (`Stage A0 -> FDSA -> [QCA] -> Actualizer`) |
| `pbi/knowledge/mce.py`, `typed_archive.py` | `pbi_kernel/mce.py` + `opendi/mass_store.py` + `opengi/prime_archive.py` | Split immutable `L0–L1` Prime Archive (`OpenGI`) from `L2–L3` Mass Store (`OpenDI`), explicitly tagging `MCE_Object` vs. `MCE_Gateway` |
| `pbi/knowledge/branching.py` | `opendc/branching_gov.py` + `opendi/synthesis_branches.py` | Move `P-19/P-20/Theorem D` & `L4 -> L3` promotion governance to `OpenDC`; keep `L4` synthesis branches in `OpenDI` |
| `pbi/knowledge/marketplace.py` | `openci/marketplace.py` | Upgrade `WisdomMarketplace` with Pillar-8 `CoEx` share caps ($\le v_\infty = 0.8929$), PaaS pattern listing, & exogenous friction attribution |
| `pbi/safety/{pgsa,diept,sovereignty}.py` | `pbi_kernel/safety/{pgsa,diept,sovereignty}.py` + `opendc/` | Keep pure evaluators in `pbi_kernel`; enforce `human_signoff_required: bool = False` prototype toggle (`True` in strict production) + sovereignty & `PGSA` inside `OpenDC` |
| `pbi/safety/consilience.py` | `opendi/judge_engine.py` + `opendc/entropy_gov.py` + `prime_bus/ipc_transport.py` | Separate process-pool transport (`prime_bus`) from `ConsilienceRouter` (`OpenDC`) and LLM NLI/order evaluation (`OpenDI` via `OpenDC` HF mask) |
| `pbi/neural/{oo_llm_nn,kan_lut}.py` | `pbi_kernel/neural/{oo_llm_nn,kan_lut}.py` | Port `SuperPositionCluster` & `KAN-LUT` + add `FrozenMCESuperCluster` & `SuperPositionMCETrainer` ($O(K)$ Super Cluster composition training for **new knowledge** over crystallized MCE clusters) |
| `pbi/neural/agi_os.py` | **RETIRED** (replaced by 4 first-class models + `prime_bus`) | No direct port; split cleanly across `opengi`, `opendi`, `openci`, `opendc`, and `prime_bus` |
| `pbi/adapters/{base,huggingface,api_partner,simulator}.py` | `opendc/adapters/{base,huggingface,api_partner,simulator}.py` | Place all raw HF/API model weights **exclusively** inside `OpenDC` behind the Dual-Layer HF Mask |
| `pbi/domains/genomics.py` | `domains/genomics.py` | Port `DNACodonFrameTypeMachine`, `GRCh38`/`ClinVar` fixtures, and add `RequirementProfile` templates for `OpenCI` |

---

## 8. Global Zero-Collision Invariants

1. **Canonical Prime Indexing:** `PRIME_ORDER = ("O", "J", "K", "M", "P")` everywhere (`0: Order, 1: Justice, 2: Knowledge, 3: Mercy, 4: Power`).
2. **Justice Dominance Constraint:** $\lambda_L \ge \max(\lambda_R, \lambda_D) + 0.05$ on every $\Delta_{\text{JDC}}$ simplex weight vector.
3. **Log-Barrier Cost Sub-Costs:** $v_i = -\ln P_i \in [0, +\infty]$ (and linear Taylor surrogate $v_i^{\text{lin}} = 1 - P_i$) — legacy `Omega_O..Omega_P` labels remain permanently retired.
4. **Orthant & Bifurcation Safety:** $\alpha \in \mathcal{H}_P^+ = \mathbb{R}_{\ge 0}^5$, $W_D \succ 0$, `D_canon` spectrum `{0.4^4, 8.0}`, Dual-Condition Bifurcation requires $\alpha^T W_D \alpha > 0.90$, $\lambda_{\min}(D_{\mu\nu}^{(D)}) > 0$, and $S_{\text{drift}}^{(D)} < \tau_{\text{bif}}$.
5. **Contractive CAKI Saturation Limit:** $\text{CAKI} = 1 - k_{\text{eff}} < v_\infty = 0.8929$ across the 8-Pillar horizon (never $1.0$).
6. **Hard Sovereignty & Proxy Distinction:** Artificial systems emit **only** `Ĕ` (`ValenceProxy(..., is_phenomenal_qualia=False)`); `Ê` belongs strictly to authorized human sign-off inside `OpenDC`.
7. **Hard Air-Gap Enforcement:** Zero direct writes from `OpenCI` to `OpenDI` or `OpenGI`.
