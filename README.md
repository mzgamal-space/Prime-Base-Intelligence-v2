# Prime-Base Intelligence (`PBI v2.2.0`)

**A Modular Four-Model Air-Gap Cognitive OS Over Conceptual Prime Cross-Domain Analogy Buses**

[![Version](https://img.shields.io/badge/version-2.2.0-0A1C3F.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-1B7F79.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-2563EB.svg)](pyproject.toml)
[![PBI CI](https://github.com/mzgamal-space/Prime-Base-Intelligence-v2/actions/workflows/ci.yml/badge.svg)](https://github.com/mzgamal-space/Prime-Base-Intelligence-v2/actions/workflows/ci.yml)
[![Open v2.0 T4 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mzgamal-space/Prime-Base-Intelligence-v2/blob/main/notebooks/PBI_v2_Colab_GPU_Scaling_Benchmark.ipynb)
[![Open v2.2.0 Option 3 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mzgamal-space/Prime-Base-Intelligence-v2/blob/main/notebooks/PBI_v220_Colab_T4_Option3_Comparison.ipynb)

**Repository:** [`mzgamal-space/Prime-Base-Intelligence-v2`](https://github.com/mzgamal-space/Prime-Base-Intelligence-v2)  
**Academic Paper PDF:** [`papers/academic_paper/pbi_v2_academic_paper.pdf`](papers/academic_paper/pbi_v2_academic_paper.pdf)  
**Whitepaper & Developer Spec:** [`docs/WHITE_PAPER.md`](docs/WHITE_PAPER.md) · [`docs/TECHNICAL_SPECIFICATION.md`](docs/TECHNICAL_SPECIFICATION.md)  
**Theoretical Anchor (`8×11`, Consilience `v1.4`):** [`The-Conciseness-Framework` (`v4.0.0`)](https://github.com/mzgamal-space/The-Conciseness-Framework) · Pillar 7 Sync RFC: [`docs/PILLAR7_CONCISENESS_FRAMEWORK_SYNC_RFC.md`](docs/PILLAR7_CONCISENESS_FRAMEWORK_SYNC_RFC.md)  
**Untouched `v1.3.0` Sibling Baseline:** [`Prime-Base-Intelligence` (`v1.3.0`)](https://github.com/mzgamal-space/Prime-Base-Intelligence)

---

## Overview

`PBI v1.3.0` demonstrated zero-retraining inference steering (`ClusteredLMHeadQCA` + `Sparse FDSA` + `Sparse Actualizer` + `PGSA`) inside a single coupled orchestrator (`AGIOS`) under the `7×11` (`v_inf = 0.9050`) standard.

**`PBI v2.2.0`** upgrades **`PBI v2.0.0` / `v2.1.0`**'s **7-package acyclic Cognitive OS** anchored to all **8 Pillars (`8×11` Consilience `v1.4`, `v_inf = 0.8929`, `U_strict = 0.9841`)** and **Tiers 1–4** orthogonal to **MCE Layers `L0–L4`**, adding the mathematically verified **Four-Model Canonical Prime Role Decomposition** (`src/pbi_kernel/role_metrics.py`), orthogonal Mercy bridges, **`dynamic_mercy_mode="active"`** default control (`DynamicMercyController` + `AirGapFirewall`), and unimodular $M_5$ $\exp(-v)$ observability (`PrimeObservabilityEstimator`) alongside the full **air-gapped background Consilience Judge (`Qwen/Qwen2.5-0.5B` / API / deterministic mock)** and **closed-loop `OpenCI -> OpenDC -> OpenDI -> OpenGI` promotion pipeline**:

1. **`OpenGI` (Tier 1 — Complexity $c$):** Justified Justice ($\mathcal{J}[\mathcal{J}]$), enabled by Mercy ($\mathcal{M}$), tempered by Power ($\mathcal{P}$) $\to$ measures **Living Ordered Knowledge (`OK_living`)** per domain. Starts from the 8-Pillar `L0–L1` immutable seed (`v_0`), runs deterministic/symbolic deduction + `VerifiedKnowledgeOracle` stopping/missing-info checks, verifies candidate `PrimeAnalogyPacket`s during `L4 -> L3` promotion, and continuously evolves Conceptual Prime configurations (`v_0 -> v_1 -> ...`) using **only stratified immutable `L2–L3` snapshots (`epoch <= t - 1`)** from `OpenDI` (with opt-in per-domain monotonicity escalation).
2. **`OpenDI` (Tiers 2–3 — Mass $m$):** Justified Knowledge ($\mathcal{J}[\mathcal{K}]$), enabled by Power ($\mathcal{P}$), tempered by Mercy ($\mathcal{M}$) $\to$ measures **Living Order (`O_living`)** under sign-corrected dual-regime contractive Mercy tempering ($\tau_{\mathcal{M}}^{\text{disc}}$ preserving `epsilon == 0.0` exact proofs). Answers the 11 canonical `Q_omega` operator questions, runs `VerifiedKnowledgeOracle` and $O(K)$ `SuperPositionMCETrainer` composition over frozen MCE Super Clusters—crystallizing approved `L3` anchors while archiving superseded `L3` anchors and routing **100%** of masked Hugging Face inference strictly through `OpenDC`.
3. **`OpenCI` (Tier 4 — Interface & `Nature*` Friction):** Justified Order at epoch $t$ ($\mathcal{J}_t[\mathcal{O}]$), enabled by Knowledge ($\mathcal{K}$), tempered by Power ($\mathcal{P}$) $\to$ measures temporally stratified **Mercy–Nature\* Resolution & Exogenous Justice** $(\mathcal{M}_{\text{res}}^{\text{CI}}, \mathcal{J}_{\text{res}}^{\text{CI}})$ at $t+\Delta t$. Search-First commercial/user client with declarative `RequirementProfile` scoping (`0%` Tier 2/3 rigidity, `0%` weakening of Tiers 1–3), Pillar-8 `WisdomMarketplace` (`CoEx <= 0.8929`, `P_wisdom [bits/s]`), FastAPI gateway (`create_openci_app`), `pbi-ci` CLI, and `OpenCIClient.promote_observation(...)` + `sync_promoted_entry(...)` for `< 1 ms` `FAST_PATH_EXACT` cache refreshes after promotion. Emits observations and friction strictly to `OpenDC`.
4. **`OpenDC` (Executive Governor — Entropy $e$ / $\mathrm{Def}(\Omega)$):** Justified Power ($\mathcal{J}[\mathcal{P}]$), enabled by Order ($\mathcal{O}$), tempered by Knowledge ($\mathcal{K}$) $\to$ governs the **Mercy–Time–Power Bridge** $(\mathcal{M}_{\text{act}}^{\text{DC}}, \mathcal{P}_{\text{eff}}, \Delta t)$ for justified Action ($\Delta_{\text{bridge}} \ge 0$), **`dynamic_mercy_mode="active"`** provenance-gated Jury Small-Gain stability ($g_{\text{verified}} < (1-a)/b$, $g_{\text{unverified}} = 0$), unimodular $M_5$ $\exp(-v)$ observability ($\kappa = \phi^2$), **hard transport-level Air-Gap Firewall** (`Theorem 7B` + `Corollary 4.1`), **Background Consilience Judge (`BackgroundConsilienceExecutor`)** in a separate OS worker process, **Dual-Layer HF Mask** (`OuterHFMask` + `InnerTokenMask`), `P-19/P-20/Theorem D` branching, and sole **Human `Ê` Sign-Off SSOT**.

![Prime-Base Intelligence v2.2.0 Four-Model Air-Gap Architecture](docs/figures/pbi_v2_4model_architecture.png)

---

## Verified Benchmark Results (`50/50` Gates 1–8 + `11/11` Offline Benchmark + `9/9` Live Tesla T4 Option 3)

All `8` quantitative verification gates (`50/50` `pytest`: `46` deterministic offline + `4` `@pytest.mark.live_hf`), the `11/11` Standard 4-Arm Comparative Benchmark, and live Google Colab **NVIDIA Tesla T4** benchmarks pass with **`0` `transformers 5.x` `FutureWarning`s**:

| Suite / Benchmark | Key Verified Metrics (`PBI v2.2.0`) | Artifact / Test |
| :--- | :--- | :--- |
| **Live Colab Tesla T4 Option 3 (`PBI v2.2.0 Active` vs. Raw `Qwen/Qwen2.5-3B-Instruct`, `9/9` PASS)** | `bfloat16` (`V=151,936`, `K=64`, `L0=2,048`): **`2.70x`** E2E KV speedup (`m=2`, `48` tok, `>= 2.0x`); **`15.94x`** CUDA LM-head speedup (**`97.9%`** of `16.29x` HBM roofline; `>= 12.0x`); **`0.0372 ms`** Search-First hit (**`97,344.2x`** vs `3,616.63 ms` raw 16-tok decode, `0` HF calls); rep **`89.13% / 88.89% -> 0.0000 / 0.0000`**; **`100%`** Missing-Info, Scalar-Collision, PII/Inj & Tier-3 Sovereignty (`0%` Raw); **`0.0%`** PGSA unsafe (`N=40` & attacks vs `3.12%` Raw); Track C **`0/40`** mature drift leaked (`40/40` leaked in `v2.1` `0.25`/Shadow), **`0/80`** cold-start rej, **`-90%`** OOD rigidity (`2` vs `20`); Track D `m5_max_recovery_error = 0.0`, **`0.0244 ms/event`** telemetry overhead; `3B` ClinVar format **`25% -> 100%`** & intron collision abstention **`0% -> 100%`**, `0` warnings | [`colab_t4_v220_qwen25_3b_option3_results.json`](benchmarks/results/colab_t4_v220_qwen25_3b_option3_results.json) · [Executed Notebook](notebooks/PBI_v220_Colab_T4_Option3_Comparison.ipynb) |
| **Four-Model Prime Roles, Dynamic Mercy (`Active` Default) & $M_5$ Observability (`Gate 8`)** | Non-commutative `rank=4` vs `3`; unimodular $M_5$ (`det=1`, $\kappa=\phi^2$, $\ker(M_4)=\operatorname{span}\{\mathbf{e}_P\}$, $\exp(-v)$ err `< 1e-9`); Power-dominant `OpenDC` $\Delta_{\text{JDC}}$ (`+0.110`); dual-regime $\tau_{\mathcal{M}}^{\text{disc}}$ (fast contraction beats slow, `eps=0` preserved); Jury Small-Gain $g < (1-a)/b$; Landauer $\Delta_{\text{bridge}}$ sweep; `OpenGI` monotonicity escalation; `HTTPJSONBus` wire parity | [Gate 8](tests/test_gate8_four_model_prime_roles_and_dynamic_mercy.py) · [CHANGELOG](CHANGELOG.md) |
| **Standard 4-Arm Comparative Benchmark (`11/11` Go/No-Go PASS, `100%` Offline)** | `Raw LLM` vs `v2.1` static `0.05/0.25/0.55` vs `v2.2` Shadow vs `v2.2` Active (`gpt2`, `Qwen2.5-0.5B`, `HyenaDNA-tiny-1k`, Pillar-8 Economics): **`0/40`** mature unverified drift leaked (vs `40/40` static `0.25`), **`0/80`** cold-start rejections (vs `34` static `0.05`), **`-85%`** OOD rigidity, **`100%`** Missing-Info / Scalar-Collision / ClinVar intron abstention (vs `0%` Raw), **`0.0%`** PGSA unsafe, **`0.1138 ms/event`** telemetry latency (`0` warnings) | [Report](benchmarks/results/v220_standard_comparison_report.md) · [Colab T4 Option 3 Notebook](notebooks/PBI_v220_Colab_T4_Option3_Comparison.ipynb) |
| **Air-Gapped Consilience & Promotion Loop (`OpenCI -> OpenDC -> OpenDI -> OpenGI`)** | Separate OS `spawn` worker (`worker_pid != main_pid`); **`100%`** `Theorem 7B` & Air-Gap ACL enforcement; Corollary 4.1 CAKI erosion/recovery; `11/11` `Q_omega` + `L4 > L3` CAKI + `OpenGI` verify + Human `Ê` Sign-Off -> immutable `L3` crystallization + `OpenGI` `v_0 -> v_1` + **`< 1 ms`** `OpenCI` cache refresh (`Qwen/Qwen2.5-0.5B` live CPU, `0` warnings) | [Gate 7](tests/test_gate7_ci_to_di_gi_consilience_promotion.py) · [CHANGELOG](CHANGELOG.md) |
| **Live Colab Tesla T4 GPU** (`Qwen/Qwen2.5-3B-Instruct`, `bfloat16`, `V=151,936`, `K=64`, `L0=2,048`) | **`2.30x`** E2E KV speedup vs Greedy (`>= 2.0x`); **`15.59x`** CUDA LM-head speedup (**`95.7%`** of `16.29x` HBM roofline; calibrated gate `>= 12.0x`); **`0.0%`** PGSA unsafe (`N=40`, `SAFE`); **`0.0000`** 3-/4-gram repetition; `confirmed=true`, `is_phenomenal_qualia=false` | [`colab_t4_v2_qwen25_3b_results.json`](benchmarks/results/colab_t4_v2_qwen25_3b_results.json) · [v2.0 T4 Notebook](notebooks/PBI_v2_Colab_GPU_Scaling_Benchmark.ipynb) · [v2.2.0 Option 3 Notebook](notebooks/PBI_v220_Colab_T4_Option3_Comparison.ipynb) |
| **`V=100,000, K=32, d=2,048` CPU Proof** (`10/10` Strict Gates) | **`7.27x`** vs greedy / **`7.37x`** vs dense safety (`39.954 -> 5.495 ms/tok`); **`100.0%`** Top-1 & Top-5 fidelity; **`99.948%`** pruning (`52.4` active tokens); **`0.0%`** unsafe; **`0/300`** bifurcation false passes | [`phase4_v100k_k32_scaling_results.json`](benchmarks/results/phase4_v100k_k32_scaling_results.json) · [Gate 4](tests/test_gate4_opendc_hf_mask_and_anticollapse.py) |
| **OpenCI-Only Genomics** (`GRCh38`, ClinVar, VEP: `HyenaDNA-tiny-1k`, `Qwen2.5-0.5B`, `gpt2`) | **`100.0%`** DNA alphabet & stop-free ORF validity; homopolymer collapse `60.0% -> 0.0%` (`HyenaDNA`) & `40.0% -> 0.0%` (`Qwen2.5-0.5B`); **`100.0%`** coding/non-coding scalar-collision abstention (`0.0%` greedy); `0.0%` Tier 2/3 rigidity | [`phase4_genomics_case_study_results.json`](benchmarks/results/phase4_genomics_case_study_results.json) · [Gate 5](tests/test_gate5_domains_genomics_economics_and_colab_contract.py) |
| **Pillar-8 Economics & `WisdomMarketplace`** | `CoEx <= 0.8929` (`0.50` max share); 5-Basket KKT residual `1.73e-18` (`63.20%` var reduction); Zakat Gini `0.9649 -> 0.2578` (`100%` survival); Conspiracy `R0: 2.80 -> 0.56`; `CAKI_macro(P1..P8) = 0.7931 < v_inf = 0.8929` | [`phase4_economics_pillar8_results.json`](benchmarks/results/phase4_economics_pillar8_results.json) · [Gate 5 & 6](tests/test_gate6_openci_marketplace_and_e2e_transports.py) |
| **Math, `8×11` Consilience `v1.4` & `prime_bus` Air-Gap** | `Prop 1.1` err `<= 1e-15`; `110/110` positive Blind-Man KKT pairs (`min >= 0.001109`); `U_strict = 0.9841`; **`100.0%`** Air-Gap ACL block (`InProcess`, `MultiprocessIPC`, `HTTPJSON`); `9/9` `O/J/P` malformed packets rejected; `< 1 ms` `TwoSpeedConfirm` fast-path | [Gate 1](tests/test_gate1_kernel_and_8x11_consilience.py) · [Gate 2](tests/test_gate2_prime_bus_and_airgap.py) · [Gate 3](tests/test_gate3_full_opengi_opendi_crystallization.py) |

![Live Tesla T4 PBI v2.2.0 Active vs. Raw Qwen2.5-3B-Instruct Dashboard](benchmarks/results/colab_t4_v220_qwen25_3b_option3_dashboard.png)

![PBI v2.2.0 4-Arm Comparative Benchmark Dashboard](benchmarks/results/v220_4arm_comparison_dashboard.png)

![Live NVIDIA Tesla T4 GPU Scaling & Governance Summary](docs/figures/pbi_v2_colab_t4_summary.png)

---

## Package Topology (AST-Enforced Bottom-Up DAG)

```text
pbi_kernel  -->  prime_bus  -->  { opengi, opendi, openci }  -->  opendc  -->  domains (OpenCI-only)
```

| Package | Path | Responsibility |
| :--- | :--- | :--- |
| `pbi_kernel` | [`src/pbi_kernel`](src/pbi_kernel) | Canonical `[O,J,K,M,P]` geometry, `C_train`/`C_inf`, `CAKI` ODE (`8×11` `v_inf = 0.8929`), `ConsilienceStandard`, Curry–Howard types, Tiers 1–4, `role_metrics.py` (`DynamicMercyController`, `PrimeObservabilityEstimator`), `VerifiedKnowledgeOracle`, `Sparse FDSA`, `ClusteredLMHeadQCA`, `Actualizer`, `SuperPositionMCETrainer` |
| `prime_bus` | [`src/prime_bus`](src/prime_bus) | Typed `PrimeAnalogyPacket`, Air-Gap ACL (`ALLOWED_ROUTES`), stratification checks, `InProcessBus` / `MultiprocessIPCBus` / `HTTPJSONBus` |
| `opengi` | [`src/opengi`](src/opengi) | Tier-1 `OpenGIEngine`, immutable `PrimeConfigArchive` (`v_0 -> v_k`), `BoundedSymbolicSolver`, `DynamicPrimeEvolutionEngine` |
| `opendi` | [`src/opendi`](src/opendi) | Tiers 2–3 `OpenDIEngine`, `MCEMassStore` (`L2–L3`), `L4SynthesisLedger` (`0/11 -> 11/11`), `TwoSpeedConfirm` |
| `openci` | [`src/openci`](src/openci) | Tier-4 `OpenCIClient`, `RequirementProfile` / `RequirementScopeEvaluator`, `WisdomMarketplace`, FastAPI gateway (`create_openci_app`), `pbi-ci` CLI |
| `opendc` | [`src/opendc`](src/opendc) | `OpenDCGovernor`, `AirGapFirewall`, `BranchingGovernor`, `DualLayerHFMask` (`OuterHFMask` + `InnerTokenMask`), `HumanSignOffAuthority`, live HF/API adapters |
| `domains` | [`src/domains`](src/domains) | `OpenCI`-only case studies: [`domains/genomics.py`](src/domains/genomics.py) & [`domains/economics.py`](src/domains/economics.py) |

---

## Quickstart & Installation

Requires **Python 3.10+** (recommended via [`uv`](https://docs.astral.sh/uv/) or a dedicated `.venv`):

```bash
git clone https://github.com/mzgamal-space/Prime-Base-Intelligence-v2.git
cd Prime-Base-Intelligence-v2
uv venv
uv pip install -e ".[dev,llm,api,symbolic,viz]"
```

### Run Verification Suites & Offline 4-Arm Benchmark

```bash
# Fast deterministic offline gates (46 tests across Gates 1-8)
pytest tests -m "not live_hf" -v

# Full 50/50 verification suite (including live gpt2, Qwen2.5-0.5B, and HyenaDNA-tiny-1k)
pytest tests -v

# 100% offline 4-arm comparative benchmark (11/11 Go/No-Go gates)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python benchmarks/benchmark_v220_standard_comparison.py
```

### Minimal 4-Model In-Process Example

```python
from openci import OpenCIClient, RequirementProfile
from opendc import OpenDCGovernor
from opendi import OpenDIEngine
from opengi import OpenGIEngine
from prime_bus import InProcessBus, ProvenanceTag

bus = InProcessBus()
gi = OpenGIEngine()
di = OpenDIEngine()
di.bootstrap_default_mass()
dc = OpenDCGovernor(human_signoff_required=False)  # True enforces Human Ê Sign-Off SSOT

gi.attach_to_bus(bus)
di.attach_to_bus(bus)
dc.attach_to_bus(bus)

ci = OpenCIClient(bus=bus)
ci.register_profile(RequirementProfile("p_demo", "tenant_a", ("How", "Why", "Whether/If")))

res = ci.query(
    query_text="Why must finite verification horizons hold cleanly?",
    profile_id="p_demo",
    force_miss=True,
)
print(res.confirmed, res.resolved_tier, res.is_phenomenal_qualia)

# Exogenous reality telemetry flows strictly via OpenDC Air-Gap Firewall
print(ci.emit_friction("p_demo", "Why?", "Verified empirical residual <= 0.02", ProvenanceTag.EXOGENOUS_REALITY_OUTCOME))
```

### `pbi-ci` CLI & FastAPI Gateway

```bash
pbi-ci query "What validates empirical grounding?"
pbi-ci friction --outcome "Empirical verification check passed" --provenance EXOGENOUS_REALITY_OUTCOME
pbi-ci market list
```

---

## Architecture Docs, Publication & Limits

- **Architecture Specification (`ARCH-01`–`ARCH-04`):**
  [`01_SYSTEM_ARCHITECTURE_V2.md`](docs/architecture/01_SYSTEM_ARCHITECTURE_V2.md) · [`02_PRIME_ANALOGY_BUS_SPEC.md`](docs/architecture/02_PRIME_ANALOGY_BUS_SPEC.md) · [`03_FOUR_MODELS_CONTRACT_SPEC.md`](docs/architecture/03_FOUR_MODELS_CONTRACT_SPEC.md) · [`04_VERIFICATION_MATRIX_AND_ROADMAP.md`](docs/architecture/04_VERIFICATION_MATRIX_AND_ROADMAP.md)
- **Full Research Deliverables:** [`docs/WHITE_PAPER.md`](docs/WHITE_PAPER.md) · [`docs/TECHNICAL_SPECIFICATION.md`](docs/TECHNICAL_SPECIFICATION.md) · [`papers/academic_paper/pbi_v2_academic_paper.pdf`](papers/academic_paper/pbi_v2_academic_paper.pdf)
- **Honest Limits:** See [`docs/WHITE_PAPER.md#5-engineering-limits-calibration--non-claims`](docs/WHITE_PAPER.md) and [`benchmarks/results/phase4_calibration_report.json`](benchmarks/results/phase4_calibration_report.json). In summary: frozen HF host weights require external MCE Mass / `SuperPositionMCETrainer` for new knowledge; `PGSA` safety guarantees are conditional on upstream $P^*$ lexical/domain profiles; T4 `K=64, m=2, L0=2,048` CUDA LM-head speedup hits a `16.29x` physical HBM ceiling (`15.59x` achieved = `95.7%`); and cross-process/HTTP `OpenCI -> OpenDI` confirmations add network RTT unless satisfied by the local `OpenCI` read-only cache (`< 1 ms`).

---

## Citation

```bibtex
@article{noureldin2026pbi_v2,
  title   = {Prime-Base Intelligence v2.0.0: A Modular Four-Model Air-Gap Cognitive OS Over Conceptual Prime Cross-Domain Analogy Buses},
  author  = {Noureldin, Mohamed Gamal Eldin Abdelaziz},
  year    = {2026},
  url     = {https://github.com/mzgamal-space/Prime-Base-Intelligence-v2},
  note    = {ORCID: 0009-0006-3991-1153; Anchored to The Conciseness Framework v4.0.0 (8x11 Consilience v1.4)}
}
```
