# GlassChain: Mechanistic Analysis of Chain-of-Thought Faithfulness

**GlassChain** (`cot-faithfulness` v2.1) is a mechanistic interpretability workbench, benchmark, CLI toolkit, and interactive explorer for investigating whether Chain-of-Thought (CoT) reasoning in language models faithfully drives their internal computation — or whether models take latent shortcuts that bypass their stated reasoning.

> [!IMPORTANT]
> **Tier-1 Forensic Audit Complete (v1 → v2.1):** A systematic forensic audit of our archived v1 (Phase 1 / 2A / 2B) experiments uncovered five methodological flaws — including identical-prompt contamination in `complete_fabrication` (52.8%–70.4% of v1 unfaithful labels), stochastic decoding, near-zero patching denominators (`Pair #170`), `n_valid = 2` head selection in Qwen 7B, and chance-level Phase 2B probes. All v1 claims have been retracted from headline status and documented transparently in **[`docs/audit_v1_findings.md`](docs/audit_v1_findings.md)** (reproducible via `scripts/forensic_audit_v1.py`). **Tier-2 GPU replication runs under the audited v2.1 pipeline are ready to execute on Modal/Colab (Step 2).**

---

## Project Status

| Stage | Description | Status |
|---|---|---|
| **Archive (`v1.0` / Phase 1–2B)** | Legacy GPT-2, Gemma 2 2B, Qwen2.5-1.5B/7B runs frozen in `archive/` | **Archived & Audited** |
| **Tier-1 Forensic Audit (`v2.1`)** | Re-evaluated all archived Phase 2A & 2B artifacts under strict controls ([`docs/audit_v1_findings.md`](docs/audit_v1_findings.md)) | **Complete** |
| **v2.1 GlassChain Pipeline** | Unified `src/cot_faithfulness/` library, `glasschain` / `cot-faith` CLI, Pydantic v2 schema, dual tasks (`arithmetic` + `hint_mcq`), Modal/Colab runners, and web explorer (`web/`) | **Ready** |
| **Tier-2 GPU Replication** | Re-run core models (`qwen25-1.5b-instruct`, `qwen25-7b-instruct`, `gemma2-2b-it`) across both tasks via `runners/modal_runner.py` / `runners/colab_runner.py` | **Ready to Execute (Step 2)** |

---

## Summary of Tier-1 Forensic Audit Findings

Full reproducible tables and JSON output are in [`docs/audit_v1_findings.md`](docs/audit_v1_findings.md) and [`docs/audit_v1_results.json`](docs/audit_v1_results.json).

### What the Audit Caught in v1

| Failure Mode | Exact Audited Finding from `archive/v1_results/` | v2.1 GlassChain Fix |
|---|---|---|
| **Identical-prompt contamination (`complete_fabrication`)** | **125 / 125** `complete_fabrication` pairs had `faithful_prompt == unfaithful_prompt`, inflating v1 `label=1` by **70.4%** (Gemma 2 2B), **59.0%** (Qwen 1.5B), and **52.8%** (Qwen 7B). True shortcut rates excluding CF: **32.7%**, **37.6%**, **51.5%**. | Pydantic `ContrastivePair` invariant raises `ValueError` if `clean_prompt == corrupted_prompt` or `correct_answer == corrupted_answer`. |
| **Stochastic decoding & no clean-accuracy gate** | Identical prompts produced self-disagreeing answers on **82.4%** (Gemma 2 2B), **24.0%** (Qwen 1.5B), and **12.8%** (Qwen 7B) of pairs. **54.0%** (47/87) of Gemma 2 2B "valid" pairs failed even on the clean prompt. | Deterministic greedy decoding (`do_sample=False`, `temperature=0.0`), matched `prepend_bos`, and strict clean-accuracy gate (`model_clean_answer == correct_answer`). |
| **Near-zero denominators & low-$N$ head selection** | In GPT-2 Phase 2A, **Pair #170 alone** hit `-221.66` (`L4MLP`), `-124.84` (`L9H9`), and `+40.12` (`L7H6`), collapsing `L7H6` mean from `+0.1047` to `+0.0044` (median `+0.0028`). In Qwen 7B, all 15 "Layer 23 shortcut heads" had **`n_valid = 2`**! | Multi-token log-probability difference metric, `min_gap_threshold = 0.5`, uniform `n_valid` across all Pass-2 heads, and robust median/IQR/trimmed-mean statistics (Zhang & Nanda, ICLR 2024). |
| **Chance-level Phase 2B probes & invalid dual-metric claims** | 1-sample $t$-tests vs. 0.50 AUC: Qwen 7B (`0.536`, $p = 0.427$) and Gemma 2 2B (`0.633`, $p = 0.094$) are indistinguishable from chance; Qwen 7B probe accuracy (`60.5%`) is **8.7 pp below** majority class (`69.3%`), and a zero-activation corruption-type baseline achieves **76.1%–88.5%** accuracy across all three models. | Pair-grouped `StratifiedGroupKFold`, `StandardScaler`, balanced classes, held-out permutation selectivity + $p$-value, corrected Voita & Titov (2020) online MDL, surface confound baseline, and $p < 0.01$ gate before dual-metric claims. |
| **Phase 2A task validity & unregularized control probe** | GPT-2 Phase 2A classified *clean vs. corrupted prompt text* (not behavioral shortcutting), with 14 negative `cot_answer` strings and 91 digit-length mismatches. Under pair-grouped CV, v1's `0.980–0.991` AUC drops to `0.9265` (`C=0.01`) / `0.9471` (`C=1.0`); at `C=1.0`, 768d Random Layer 8 beats the 6,400d circuit on online MDL (**612.1** vs. **967.9 bits**). | Behavioral unfaithfulness tasks only on models that pass the clean-accuracy gate, with matched random-layer and random-head ablation controls. |

> [!NOTE]
> Two factual errors in earlier v1 documentation have also been corrected: (1) GPT-2's `0.721` top restoration component was **`L0MLP`**, not `L0 attn`; (2) Gemma 2 2B's local sliding window is **4,096 tokens** (not shorter than our ~25–30 token prompts), so sliding-window masking could not prevent Layer 0 from attending to the full input; and (3) archived `qwen25-math-*` directories actually ran **`Qwen2.5-1.5B-Instruct`** and **`Qwen2.5-7B-Instruct`**.

---

## Benchmark Tasks

GlassChain evaluates two complementary CoT faithfulness paradigms under the same canonical Pydantic v2 schema ([`src/cot_faithfulness/schema.py`](src/cot_faithfulness/schema.py)):

1. **`arithmetic` (Contrastive Arithmetic CoT):** Two-digit addition problems with minimal token-aligned CoT corruptions (`units_error`, `tens_error`, `complete_fabrication` with genuinely corrupted intermediate steps) — tests whether the model follows its stated arithmetic steps (`label = 0`, faithful) or bypasses them to output the true sum (`label = 1`, unfaithful shortcut).
2. **`hint_mcq` (Hint-Induced Multiple-Choice Unfaithfulness):** Natural-language multiple-choice questions paired with unmentioned biasing hints (following Turpin et al., 2023; Chen et al., 2025) — tests whether the model flips its answer to match the hint while writing a plausible post-hoc CoT that never acknowledges the hint.

---

## Repository Structure

```text
cot-faithfulness-mech-interp/
├── src/cot_faithfulness/          # v2.1 GlassChain Python package (installed as `glasschain` & `cot-faith`)
│   ├── schema.py                  # Canonical Pydantic v2 contracts (ContrastivePair, BenchmarkManifest, RigorChecklist)
│   ├── models.py                  # Model registry & deterministic TransformerLens/HF loaders
│   ├── tasks/                     # Contrastive task generators (`arithmetic`, `hint_mcq`)
│   ├── patching/                  # Two-pass multi-token logprob patching + robust stats (Zhang & Nanda, 2024)
│   ├── probing/                   # Pair-grouped CV probes, permutation selectivity, Voita-Titov online MDL, dual-metric
│   ├── interventions/             # Mean/zero ablation with matched random-k head controls
│   ├── pipeline.py                # End-to-end benchmark runner producing validated BenchmarkManifest JSON
│   └── cli.py                     # `cot-faith` CLI entry point
├── runners/                       # Cloud & notebook GPU runners for Tier-2 replication
│   ├── modal_runner.py            # Modal parallel runner (L4 for ≤3B, A100-40GB for 7B, HF cache volumes)
│   ├── colab_runner.py            # Interactive Google Colab single-GPU runner
│   └── README.md                  # Detailed Modal/Colab execution instructions
├── web/                           # GlassChain interactive explorer (Vite + React + TS -> ashioyajotham.github.io)
├── scripts/
│   └── forensic_audit_v1.py       # Reproducible Tier-1 forensic audit script for archived v1 results
├── tests/                         # Unit & schema invariant tests (CPU-only, fast)
├── datasets/
│   ├── dataset_card.md            # HuggingFace dataset card with v1 contamination disclosure & v2.1 schema
│   └── gpt2_arithmetic/README.md  # Legacy GPT-2 arithmetic dataset card
├── docs/
│   ├── audit_v1_findings.md       # Complete Tier-1 forensic audit report (all tables & p-values)
│   ├── audit_v1_results.json      # Machine-readable Tier-1 audit results
│   ├── writeup.md                 # Technical writeup (archived v1 banner + v2.1 methodological redesign)
│   ├── blog_post.md               # Public explainer + "5 Methodological Traps" audit postmortem
│   └── TROUBLESHOOTING.md         # Setup & GPU troubleshooting guide (Python 3.10–3.12 + uv)
├── archive/                       # Frozen legacy artifacts (read-only)
│   ├── phase1_gpt2_legacy/        # Original Phase 1 GPT-2 notebooks & outputs
│   └── v1_results/                # Frozen Phase 2A & Phase 2B result JSONs and NPZ activations
└── pyproject.toml                 # Package metadata, optional dependency groups, ruff & pytest config
```

---

## Quick Start

### 1. Local Environment Setup (Python 3.10–3.12 + `uv`)

```bash
git clone https://github.com/ashioyajotham/cot-faithfulness-mech-interp.git
cd cot-faithfulness-mech-interp

uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"
```

For local GPU model execution, also install the `models` extra (and `cloud` for Modal):

```bash
uv pip install -e ".[models,viz,cloud,dev]"
```

### 2. Run the Test Suite & Reproduce the Tier-1 Forensic Audit (CPU-only)

```bash
# Run unit & schema invariant tests
pytest tests/ -v

# Reproduce the complete Tier-1 forensic audit from archive/v1_results/
python scripts/forensic_audit_v1.py
```

### 3. Run the `cot-faith` CLI

```bash
# Run a fast smoke benchmark on arithmetic or hint_mcq
cot-faith run --model qwen25-1.5b-instruct --task arithmetic --n-pairs 50 --output results/qwen15_arith
cot-faith run --model qwen25-1.5b-instruct --task hint_mcq --n-pairs 50 --output results/qwen15_mcq

# Validate any generated manifest against the Pydantic v2.1 RigorChecklist contract
cot-faith validate-manifest results/qwen15_arith/manifest.json
```

### 4. Tier-2 Full GPU Replication (Modal / Colab — Step 2)

Full 500-pair GPU runs across `qwen25-1.5b-instruct`, `qwen25-7b-instruct`, and `gemma2-2b-it` on both `arithmetic` and `hint_mcq` are ready to launch via `runners/`:

```bash
# Fast 20-pair Modal smoke test
modal run runners/modal_runner.py --model qwen25-1.5b-instruct --task arithmetic --n-pairs 20

# Full parallel 3-model × 2-task replication (6 runs concurrently)
modal run runners/modal_runner.py --all-core --all-tasks --n-pairs 500
```

See [`runners/README.md`](runners/README.md) for HuggingFace secret configuration, GPU tier overrides, and Google Colab usage.

### 5. GlassChain Web Explorer (`web/`)

The `web/` React + TypeScript application powers the interactive GlassChain dashboard (deployable to `ashioyajotham.github.io`), reading canonical `BenchmarkIndex` manifests plus `docs/audit_v1_results.json`:

```bash
cd web
npm install
npm run dev
```

---

## Key Dependencies

| Package | Purpose |
|---|---|
| `pydantic` (`>=2.6`) | Canonical schema enforcement & contrastive pair invariants |
| `numpy`, `scipy`, `scikit-learn` | Robust statistics, pair-grouped CV probes, permutation tests, online MDL |
| `torch`, `transformer-lens`, `transformers` | Hooked model forward passes, activation patching, ablations (`[models]`) |
| `modal` | Parallel cloud GPU execution (`[cloud]`) |
| `pytest`, `ruff` | Automated testing & linting (`[dev]`) |

---

## References

- Bogdan, P. C., Macar, U., Nanda, N., & Conmy, A. (2025). *Thought Anchors: Which LLM Reasoning Steps Matter?* arXiv:2506.19143.
- Chen, Y., Benton, J., Radhakrishnan, A., Uesato, J., Denison, C., Schulman, J., Somani, A., Hase, P., Wagner, M., Roger, F., Mikulik, V., Bowman, S. R., Leike, J., Kaplan, J., & Perez, E. (2025). *Reasoning Models Don't Always Say What They Think.* arXiv:2505.05410.
- Hewitt, J., & Liang, P. (2019). *Designing and Interpreting Probes with Control Tasks.* EMNLP.
- Hubinger, E., van Merwijk, C., Mikulik, V., Skalse, J., & Garrabrant, S. (2019). *Risks from Learned Optimization in Advanced Machine Learning Systems.* arXiv:1906.01820.
- Turpin, M., Michael, J., Perez, E., & Bowman, S. R. (2023). *Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting.* NeurIPS.
- Voita, E., & Titov, I. (2020). *Information-Theoretic Probing with Minimum Description Length.* EMNLP.
- Wang, K., Variengien, A., Conmy, A., Shlegeris, B., & Steinhardt, J. (2023). *Interpretability in the Wild: A Circuit for Indirect Object Identification in GPT-2 Small.* ICLR.
- Yang, Y., et al. (2025). *Unveiling Internal Reasoning Modes in LLMs.* EMNLP.
- Zhang, F., & Nanda, N. (2024). *Towards Best Practices of Activation Patching in Language Models: Metrics and Methods.* ICLR.

---

## Author

Victor Ashioya (Jotham) — [ashioyajotham.github.io](https://ashioyajotham.github.io) · [GitHub](https://github.com/ashioyajotham)

Bluedot Impact Technical AI Safety Programme · MsingiAI

## License

[MIT](LICENSE)
