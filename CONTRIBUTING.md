# Contributing to Prime-Base Intelligence (`pbi v2.0.0`)

Thank you for contributing to **Prime-Base Intelligence (`PBI v2.0.0`)**. Please follow the architectural invariants, environment workflow, and verification gates below before opening a pull request.

---

## 1. Non-Negotiable Architecture Rules

1. **Strict 7-Package Acyclic Import DAG:**
   ```text
   pbi_kernel -> prime_bus -> {opengi, opendi, openci} -> opendc -> domains (OpenCI-only)
   ```
   - `pbi_kernel` and `prime_bus` must never import model packages (`opengi`, `opendi`, `openci`, `opendc`, `domains`) or heavy ML frameworks (`torch`, `transformers`).
   - Core model packages (`opengi`, `opendi`, `openci`, `opendc`) never import each other directly; all inter-model messages travel over `prime_bus` (`BusEnvelope`).
   - `domains` contains `OpenCI`-facing schemas/fixtures/evaluators and must never be imported by `pbi_kernel`, `prime_bus`, `opengi`, `opendi`, or `opendc`.
   - `test_gate5_7_package_import_dag_and_colab_notebook_contract` parses AST imports across every file under `src/` to fail automatically on any circular or forbidden import.

2. **Canonical Five-Prime Ordering:**
   `PRIME_ORDER = ("O", "J", "K", "M", "P")` across every vector, tensor, KKT check, and `PrimeAnalogyPacket`.

3. **Hard Air-Gap & Sovereignty Invariants:**
   - Never add a direct write route from `OpenCI` to `OpenDI` or `OpenGI`.
   - `OpenGI` reads `OpenDI` only via immutable `L2–L3` snapshots from `epoch <= t - 1` (`level < u`).
   - Artificial systems (`OpenCI`/`OpenDI`/`OpenGI`/`OpenDC`) must emit `is_phenomenal_qualia = False` (`Ĕ`, never `Ê`).

4. **Sibling Isolation:**
   Do not modify sibling repositories (`Prime-Base-Intelligence` `v1.3.0` or `The-Conciseness-Framework` `v4.0.0`) inside `Prime-Base-Intelligence-v2` pull requests; document companion Pillar 7 updates in [`docs/PILLAR7_CONCISENESS_FRAMEWORK_SYNC_RFC.md`](docs/PILLAR7_CONCISENESS_FRAMEWORK_SYNC_RFC.md).

---

## 2. Local Development Setup

Use a virtual environment (`uv` or `.venv`), never global system `pip`:

```bash
uv venv
uv pip install -e ".[dev,llm,api,symbolic,viz]"
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -m "not live_hf" -v   # 35 fast offline gates
.\.venv\Scripts\python.exe -m pytest tests -v                    # Full 38/38 suite (includes live Hugging Face models)
```

## 3. Code Quality & Verification Checklist

- Zero `FutureWarning`s under `transformers 5.x` (use `cache` / `out.cache` introspection in `opendc.adapters.huggingface`).
- All PRs must pass all `35` offline tests (`pytest tests -m "not live_hf" -v`) cleanly on Python 3.10–3.12 with zero skipped or relaxed assertions.
- Re-run `docs/generate_v2_publication_figures.py` if any verified benchmark artifact changes.
