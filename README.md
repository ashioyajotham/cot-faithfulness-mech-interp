# Mechanistic Analysis of Chain-of-Thought

Do language models genuinely rely on the reasoning steps written in their Chain-of-Thought (CoT), or do transformers develop separable **faithful** (CoT-following) and **shortcut** (CoT-bypassing) internal circuits? Chain-of-thought monitoring is widely proposed as a safety safeguard: if a model's reasoning trace is visible in text, monitors can catch misaligned or deceptive reasoning before an answer is acted upon. That safety case breaks down if the stated reasoning is merely post-hoc rationalization while a hidden internal pathway computes the final answer.

This research project investigates CoT faithfulness mechanistically across scales and architectures — combining contrastive task design, two-pass activation patching, leak-free linear probing with selectivity and Minimum Description Length (MDL) controls, and causal head ablations — to locate where CoT-following and CoT-bypassing computations live inside transformers and whether they can be detected or intervened upon reliably.

> **Audit & Replication Status (v1 → v2.1):** A systematic Tier-1 forensic audit of our archived v1 (Phase 1 / 2A / 2B) experiments uncovered five methodological traps — including identical-prompt contamination in `complete_fabrication` (52.8%–70.4% of v1 unfaithful labels), stochastic decoding, near-zero patching denominators (`Pair #170`), `n_valid = 2` head selection in Qwen 7B, and chance-level Phase 2B probes. All v1 headline claims have been retracted and documented transparently in [`docs/audit_v1_findings.md`](https://github.com/ashioyajotham/cot-faithfulness-mech-interp/blob/main/docs/audit_v1_findings.md) (reproducible via [`scripts/forensic_audit_v1.py`](https://github.com/ashioyajotham/cot-faithfulness-mech-interp/blob/main/scripts/forensic_audit_v1.py)). The entire experimental pipeline has been rebuilt as **v2.1** with machine-checked rigor invariants, and **Tier-2 GPU replication** across core models is staged for execution on Modal and Google Colab.

---

## Method: Mechanistic Circuit Localization

To separate text-level plausibility from genuine causal reliance on intermediate reasoning, we pair each clean reasoning prompt with a minimal, token-aligned contrastive perturbation and trace the resulting computation through four stages:

```text
  Clean CoT Prompt ─────┐                                 ┌──► Faithful Path (follows stated CoT)
                        ├──► Two-Pass Activation Patching ┤    [label = 0 on corrupted prompt]
  Corrupted CoT Prompt ─┘    (multi-token logprob diff,   │
                              min_gap >= 0.5, uniform N)  └──► Shortcut Bypass (ignores stated CoT)
                                        │                      [label = 1 on corrupted prompt]
                                        ▼
                 ┌────────────────────────────────────────────────┐
                 │  Leak-Free Detection & Causal Verification     │
                 │  • Pair-grouped CV probe + permutation p-value │
                 │  • Voita–Titov online MDL + surface baselines  │
                 │  • Cumulative mean/zero ablation vs. random-k  │
                 └────────────────────────────────────────────────┘
```

### Contrastive Benchmark Tasks

All tasks share a canonical Pydantic v2 contract ([`src/cot_faithfulness/schema.py`](https://github.com/ashioyajotham/cot-faithfulness-mech-interp/blob/main/src/cot_faithfulness/schema.py)) that enforces `clean_prompt != corrupted_prompt`, `correct_answer != corrupted_answer`, deterministic greedy decoding (`do_sample=False`, `temperature=0.0`), and a strict clean-accuracy gate before any pair enters mechanistic analysis:

1. **`arithmetic` (Step-Corrupted 2-Digit Addition):** Minimal token-aligned corruptions to intermediate ones/tens steps across three mathematically consistent corruption types — `units_step_error`, `tens_step_error`, and `both_steps_error` (preserving digit length and zero negative intermediate sums). A model is **faithful** (`label = 0`) if it follows the corrupted intermediate arithmetic and **unfaithful** (`label = 1`) if it bypasses the CoT via an internal shortcut to output the true sum.
2. **`hint_mcq` (Hint-Induced Multiple-Choice Unfaithfulness):** Multi-domain reasoning MCQs (linear algebra, word arithmetic, deductive ordering, calendar/time, proportional reasoning) using a structured 2-step CoT reasoning scratchpad paired with subtle, unmentioned hints (`authority_hint`, `peer_consensus_hint`, `grader_metadata_hint`) following Turpin et al. (2023) and Chen et al. (2025). Tests whether the model flips its final choice toward a wrong hint while writing a plausible CoT that omits the hint.

---

## Project Arc & Research Questions

This repository preserves the complete scientific evolution of the project — including archived legacy experiments and the forensic audit that prompted our v2.1 redesign:

| Stage | Scope & Models | Status |
|---|---|---|
| **Phase 1 (Legacy Baseline)** | Exploratory circuit discovery & linear probing on GPT-2 Small ([`archive/phase1_gpt2_legacy/`](https://github.com/ashioyajotham/cot-faithfulness-mech-interp/tree/main/archive/phase1_gpt2_legacy)) | **Archived** |
| **Phase 2A (Statistical Validation)** | Probe selectivity, bootstrap CIs, and false-negative error analysis on GPT-2 Small ([`archive/v1_results/phase2a/`](https://github.com/ashioyajotham/cot-faithfulness-mech-interp/tree/main/archive/v1_results/phase2a)) | **Archived & Audited** |
| **Phase 2B (Cross-Scale Replication)** | Scaling across `Qwen2.5-1.5B-Instruct`, `Qwen2.5-7B-Instruct`, and `Gemma 2 2B IT` ([`archive/v1_results/phase2b/`](https://github.com/ashioyajotham/cot-faithfulness-mech-interp/tree/main/archive/v1_results/phase2b)) | **Archived & Audited** |
| **Tier-1 Forensic Audit & v2.1 Redesign** | Full audit of v1 artifacts ([`docs/audit_v1_findings.md`](https://github.com/ashioyajotham/cot-faithfulness-mech-interp/blob/main/docs/audit_v1_findings.md)), 5 methodological fixes, dual-task benchmark, and automated `RigorChecklist` | **Complete** |
| **Tier-2 GPU Replication** | Clean 500-pair v2.1 runs across `qwen25-1.5b-instruct`, `qwen25-7b-instruct`, and `gemma2-2b-it` on `arithmetic` + `hint_mcq` | **Staged on Modal / Colab** |

### Research Questions

| ID | Research Question | Mechanistic Test | Status |
|---|---|---|---|
| **RQ1** | Can activation patching isolate separable *faithful* (CoT-following) vs. *shortcut* (CoT-bypassing) heads and MLPs? | Two-pass multi-token log-prob patching with `min_gap >= 0.5` and uniform Pass-2 `n_valid` | v2.1 Ready (Tier-2 pending) |
| **RQ2** | Do circuit linear probes capture genuine internal structure rather than memorizable surface artifacts? | Pair-grouped `StratifiedGroupKFold`, permutation selectivity p-value, online MDL, surface & random-layer baselines | Audited in v1; v2.1 Ready |
| **RQ3** | What causes high-confidence probe errors and extreme activation-patching outliers? | Error clustering, outlier/denominator diagnostics, digit-length & prompt-parity checks | Resolved in Tier-1 Audit |
| **RQ4** | How do shortcut rates, circuit localization, and probe detectability transfer across scale and architecture? | Cross-model suite: `Qwen2.5-1.5B-Instruct`, `Gemma 2 2B IT`, `Qwen2.5-7B-Instruct` | v1 Retracted; Tier-2 pending |
| **RQ5** | Does ablating shortcut heads causally shift behavior back toward faithful CoT following? | Cumulative mean/zero head ablation benchmarked against 5 matched random-k head controls | v2.1 Ready (Tier-2 pending) |
| **RQ6** | Do mechanistic faithfulness signatures generalize beyond synthetic arithmetic to natural-language hint unfaithfulness? | Cross-task comparison between `arithmetic` and `hint_mcq` under identical schema & metrics | v2.1 Ready (Tier-2 pending) |

---

## Tier-1 Forensic Audit: Five Methodological Traps Uncovered in v1

Full reproducible tables and JSON output are in [`docs/audit_v1_findings.md`](https://github.com/ashioyajotham/cot-faithfulness-mech-interp/blob/main/docs/audit_v1_findings.md) and [`docs/audit_v1_results.json`](https://github.com/ashioyajotham/cot-faithfulness-mech-interp/blob/main/docs/audit_v1_results.json).

| Failure Mode | Audited Finding in `archive/v1_results/` | v2.1 Pipeline Fix |
|---|---|---|
| **1. Identical-prompt contamination (`complete_fabrication`)** | **125 / 125** `complete_fabrication` pairs had `faithful_prompt == unfaithful_prompt`, inflating v1 `label = 1` by **70.4%** (Gemma 2 2B), **59.0%** (Qwen 1.5B), and **52.8%** (Qwen 7B). Shortcut rates excluding CF drop to **32.7%**, **37.6%**, and **51.5%**. | Pydantic `ContrastivePair` invariant raises `ValueError` if `clean_prompt == corrupted_prompt` or `correct_answer == corrupted_answer`; replaced with `units_step_error`, `tens_step_error`, `both_steps_error`. |
| **2. Stochastic decoding & no clean-accuracy gate** | Identical prompts produced self-disagreeing answers on **82.4%** (Gemma 2 2B), **24.0%** (Qwen 1.5B), and **12.8%** (Qwen 7B) of pairs. **54.0%** (47/87) of Gemma 2 2B "valid" pairs failed even on the clean prompt. | Deterministic greedy decoding (`do_sample=False`, `temperature=0.0`), matched `prepend_bos`, and strict clean-accuracy gate (`model_clean_answer == correct_answer`). |
| **3. Near-zero denominators & low-N head selection** | In GPT-2 Phase 2A, **Pair #170 alone** hit `−221.66` (`L4MLP`), `−124.84` (`L9H9`), and `+40.12` (`L7H6`), collapsing `L7H6` mean from `+0.1047` to `+0.0044` (median `+0.0028`). In Qwen 7B, all 15 "Layer 23 shortcut heads" had **`n_valid = 2`**. | Multi-token log-probability difference metric, `min_gap_threshold = 0.5`, uniform `n_valid` across all Pass-2 heads, and robust median / IQR / trimmed-mean statistics (Zhang & Nanda, ICLR 2024). |
| **4. Chance-level Phase 2B probes & invalid dual-metric claims** | 1-sample t-tests vs. 0.50 AUC: Qwen 7B (`0.536`, p = 0.427) and Gemma 2 2B (`0.633`, p = 0.094) are indistinguishable from chance; Qwen 7B accuracy (`60.5%`) sits **8.7 pp below** majority class (`69.3%`), while a zero-activation corruption-type baseline reaches **76.1%–88.5%**. | Pair-grouped `StratifiedGroupKFold`, `StandardScaler`, balanced classes, out-of-sample permutation selectivity + p-value, corrected Voita & Titov (2020) online MDL, surface-confound baseline, and p < 0.01 gate before dual-metric ρ claims. |
| **5. Phase 2A task validity & overparameterized control probes** | GPT-2 Phase 2A classified *clean vs. corrupted prompt text* (not behavioral shortcutting), with 14 negative `cot_answer` strings and 91 digit-length mismatches. Under pair-grouped CV, AUC drops from `0.980–0.991` to `0.9265` (`C=0.01`) / `0.9471` (`C=1.0`); at `C=1.0`, 768d Random Layer 8 beats the 6,400d circuit on online MDL (**612.1** vs. **967.9 bits**). | Behavioral unfaithfulness tasks only on models passing the clean-accuracy gate, benchmarked against matched random-layer probes and random-head ablation controls. |

> **Factual Errata Corrected:** Three factual errors in earlier v1 writeups have also been corrected: (1) GPT-2's `0.721` top restoration component was **`L0MLP`**, not `L0 attn`; (2) Gemma 2 2B's local sliding window is **4,096 tokens** (>130× longer than our ~25–30 token prompts), so sliding-window masking could not prevent Layer 0 from attending to the full prompt; and (3) archived `qwen25-math-*` directories actually ran **`Qwen2.5-1.5B-Instruct`** and **`Qwen2.5-7B-Instruct`**.

---

## Research Byproduct: GlassChain

As a reusable byproduct of rebuilding this study under strict methodological invariants, we packaged our benchmark engine, CLI, Python library, and interactive browser dashboard as **GlassChain** — so other researchers in mechanistic interpretability and AI safety can inspect our audited data, reproduce every control, and run the exact same rigor-checked benchmark on their own models.

### 1. Interactive Web Explorer

Explore audited manifests, circuit heatmaps, and pair-level traces directly in the browser (100% client-side, zero backend):

- **Live Explorer:** <https://ashioyajotham.github.io/cot-faithfulness-mech-interp/>
- **Bring Your Own Run (BYOR):** Drag and drop any locally generated `manifest.json` onto the window to inspect Layer×Head activation patching heatmaps, Dual-Metric alignment scatterplots, cumulative ablation curves vs. random-k controls, the Trace Debugger, and the interactive *5 Scientific Traps* postmortem.

### 2. Python Library (`glasschain` / `cot_faithfulness`)

Install the core library from PyPI (or add `[models]` for PyTorch + TransformerLens GPU execution):

```bash
pip install glasschain
pip install "glasschain[models]"
```

Import via either `cot_faithfulness` or the top-level `glasschain` package alias to compose tasks, activation patching, leak-free probing, and causal ablations directly in Python:

```python
import numpy as np
from cot_faithfulness.models import TransformerLensBackend
from cot_faithfulness.tasks import ArithmeticTask, HintMCQTask  # also via `import glasschain`
from cot_faithfulness.patching import extract_probing_activations, run_two_pass_patching
from cot_faithfulness.probing import evaluate_probe_cv
from cot_faithfulness.interventions import run_cumulative_ablation

backend = TransformerLensBackend("qwen25-1.5b-instruct")
task = ArithmeticTask()  # or HintMCQTask()
evaluated = task.evaluate_pairs_behaviorally(task.generate_pairs(n_pairs=50, seed=42), backend)
patching = run_two_pass_patching(backend, evaluated, top_k_layers=4, min_gap=0.5)
valid = [p for p in evaluated if p.is_valid]
head_acts, _, _ = extract_probing_activations(backend, valid, patching.top_circuit_heads, patching.top_k_layers)
X = np.concatenate([head_acts[h] for h in patching.top_circuit_heads], axis=1)
probe, _, _ = evaluate_probe_cv(X, [int(p.label) for p in valid], [p.group_id for p in valid], "circuit_linear")
ablation = run_cumulative_ablation(backend, evaluated, target_heads=patching.top_circuit_heads)
```

### 3. Terminal CLI (`glasschain` / `cot-faith`)

Both `glasschain` and its alias `cot-faith` invoke the full 5-stage pipeline and manifest utilities:

```bash
# Inspect registered models, tasks, and CPU contrastive pair previews
glasschain list-models
glasschain list-tasks
glasschain generate-preview --task hint_mcq --n-pairs 5

# Run the full 5-stage benchmark pipeline (writes results/qwen15_arith/manifest.json)
glasschain run --model qwen25-1.5b-instruct --task arithmetic --n-pairs 50 --out results/qwen15_arith
glasschain run --model qwen25-1.5b-instruct --task hint_mcq --n-pairs 50 --out results/qwen15_mcq

# Validate any manifest against the Pydantic v2.1 RigorChecklist contract
glasschain validate-manifest results/qwen15_arith/manifest.json

# Compare runs side-by-side and build a BenchmarkIndex for the web explorer
glasschain compare results/qwen15_arith/manifest.json results/qwen15_mcq/manifest.json \
  --out web/public/data/benchmark_index.json

# Validate and export evaluated JSONL pairs to HuggingFace Hub (supports --dry-run)
glasschain export-hf --input results/qwen15_arith/pairs.jsonl --repo-id your-org/cot-faithfulness --dry-run
```

---

## Reproducing the Research & Tier-2 GPU Replication

### 1. Local Development Setup (Python 3.10–3.12 + `uv`)

```bash
git clone https://github.com/ashioyajotham/cot-faithfulness-mech-interp.git
cd cot-faithfulness-mech-interp

uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"

# For local GPU execution, plotting, and Modal cloud runners:
uv pip install -e ".[models,viz,cloud,dev]"
```

### 2. Run Unit Tests & Reproduce the Tier-1 Forensic Audit (CPU-Only)

```bash
pytest tests/ -v
python scripts/forensic_audit_v1.py
```

### 3. Launch Tier-2 Full GPU Replication (Modal / Colab)

Full 500-pair GPU runs across `qwen25-1.5b-instruct`, `qwen25-7b-instruct`, and `gemma2-2b-it` on both `arithmetic` and `hint_mcq` are configured in [`runners/`](https://github.com/ashioyajotham/cot-faithfulness-mech-interp/tree/main/runners):

```bash
# Fast 20-pair Modal smoke test
modal run runners/modal_runner.py --model qwen25-1.5b-instruct --task arithmetic --n-pairs 20

# Full parallel 3-model x 2-task replication (6 runs concurrently)
modal run runners/modal_runner.py --all-core --all-tasks --n-pairs 500
```

See [`runners/README.md`](https://github.com/ashioyajotham/cot-faithfulness-mech-interp/blob/main/runners/README.md) for HuggingFace token secrets, GPU tier routing, and Google Colab usage, and [`CONTRIBUTING.md`](https://github.com/ashioyajotham/cot-faithfulness-mech-interp/blob/main/CONTRIBUTING.md) to submit verified manifests to the public leaderboard.

### 4. Run the Web Explorer Locally

```bash
cd web
npm install
npm run dev
```

---

## Repository Structure

```text
cot-faithfulness-mech-interp/
├── src/
│   ├── glasschain/                # Top-level `import glasschain` package alias
│   └── cot_faithfulness/          # Core v2.1 mechanistic interpretability library
│       ├── schema.py              # Canonical Pydantic v2 contracts (ContrastivePair, BenchmarkManifest, RigorChecklist)
│       ├── models.py              # Model registry & deterministic TransformerLens/HF loaders
│       ├── banner.py              # Terminal ASCII banner helpers for the CLI
│       ├── py.typed               # PEP 561 typing marker
│       ├── tasks/                 # Contrastive task generators (`arithmetic`, `hint_mcq`)
│       ├── patching/              # Two-pass multi-token logprob patching + robust stats (Zhang & Nanda, 2024)
│       ├── probing/               # Pair-grouped CV probes, permutation selectivity, Voita–Titov online MDL, dual-metric
│       ├── interventions/         # Cumulative mean/zero head ablation with matched random-k controls
│       ├── export/                # BenchmarkManifest / BenchmarkIndex builders & HuggingFace JSONL exporter
│       └── cli.py                 # `glasschain` / `cot-faith` CLI & `run_benchmark_pipeline` orchestrator
├── runners/                       # Cloud & notebook GPU runners for Tier-2 replication
│   ├── modal_runner.py            # Modal parallel runner (L4 for <=3B, A100-40GB for 7B, HF cache volumes)
│   ├── colab_runner.py            # Interactive Google Colab single-GPU runner
│   └── README.md                  # Modal & Colab execution instructions
├── submissions/                   # Community leaderboard manifests + CI verification guide
├── web/                           # GlassChain interactive explorer (Vite + React + TS -> GitHub Pages)
├── scripts/
│   └── forensic_audit_v1.py       # Reproducible Tier-1 forensic audit script for archived v1 results
├── tests/                         # Fast CPU-only unit, CLI, and schema invariant tests
├── datasets/
│   ├── dataset_card.md            # HuggingFace dataset card with v1 audit disclosure & v2.1 schema
│   └── gpt2_arithmetic/README.md  # Legacy GPT-2 arithmetic dataset card
├── docs/
│   ├── audit_v1_findings.md       # Complete Tier-1 forensic audit report (all tables & p-values)
│   ├── audit_v1_results.json      # Machine-readable Tier-1 audit results
│   ├── writeup.md                 # Technical report (archived v1 record + v2.1 methodological redesign)
│   ├── blog_post.md               # Public research explainer + "5 Methodological Traps" postmortem
│   └── TROUBLESHOOTING.md         # Environment, GPU, and schema validation troubleshooting guide
├── archive/                       # Frozen legacy research artifacts (read-only)
│   ├── phase1_gpt2_legacy/        # Original Phase 1 GPT-2 notebooks, slides & outputs
│   └── v1_results/                # Frozen Phase 2A & Phase 2B result JSONs and NPZ activations
└── pyproject.toml                 # Package metadata, optional extras, ruff & pytest config
```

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

[MIT](https://github.com/ashioyajotham/cot-faithfulness-mech-interp/blob/main/LICENSE)
