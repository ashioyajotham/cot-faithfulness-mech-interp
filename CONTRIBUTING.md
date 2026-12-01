# Contributing to GlassChain

Thank you for helping expand **GlassChain** — the open mechanistic interpretability workbench, Python library, CLI, and interactive explorer built for the **Mechanistic Analysis of Chain-of-Thought** research project!

We welcome two main kinds of contributions:
1. **Community Benchmark Submissions**: running `glasschain run` (or `cot-faith run`) on new models, checkpoints, or tasks and submitting verified `manifest.json` bundles to the public leaderboard.
2. **Code, Task & Explorer Contributions**: adding new reasoning tasks/corruptions, improving mechanistic analyses, or enhancing the GlassChain web explorer.

---

## 1. Running GlassChain on Any HuggingFace / TransformerLens Model

### Local GPU Setup

Install directly from PyPI, or from a local clone for development:

```bash
# Option A: Install from PyPI with GPU/model dependencies
pip install "glasschain[models]"

# Option B: Editable install from source
git clone https://github.com/ashioyajotham/cot-faithfulness-mech-interp.git
cd cot-faithfulness-mech-interp
uv pip install -e ".[models]"
```

Run the full 5-stage pipeline (`dataset` -> `activation patching` -> `probing` -> `causal ablation` -> `manifest`). Both `glasschain` and `cot-faith` are registered CLI entry points, and `--out` accepts either an output directory (automatically writing `<dir>/manifest.json`) or an explicit `.json` path:

```bash
glasschain run \
  --model qwen25-1.5b-instruct \
  --task arithmetic \
  --n-pairs 500 \
  --out results/qwen25-1.5b-instruct_arithmetic
```

You can pass either a built-in model key (`qwen25-1.5b-instruct`, `qwen25-7b-instruct`, `qwen25-math-7b-instruct`, `gemma2-2b-it`, `llama32-3b-instruct`) or any TransformerLens-compatible HuggingFace model ID.

### Cloud GPU Execution (No Local GPU Needed)

- **Modal (L4 / A10G / A100 with parallel `.starmap()`)**: see [`runners/README.md`](runners/README.md) and [`runners/modal_runner.py`](runners/modal_runner.py).
- **Google Colab (single GPU)**: run `python runners/colab_runner.py --model gemma2-2b-it --task arithmetic --n-pairs 500`.

### Validate Your Manifest Locally

Every run emits `manifest.json` conforming to the canonical Pydantic v2 `BenchmarkManifest` schema (`src/cot_faithfulness/schema.py`). Verify it locally before opening a PR:

```bash
glasschain validate-manifest results/qwen25-1.5b-instruct_arithmetic/manifest.json
```

---

## 2. Inspecting Results Locally via Drag-and-Drop

You do **not** need to open a PR just to explore your model's mechanistic circuits:

1. Visit the live GlassChain Explorer: <https://ashioyajotham.github.io/cot-faithfulness-mech-interp/>
2. **Drag and drop** your `manifest.json` anywhere onto the explorer window.
3. Inspect activation patching heatmaps, linear probe ROC/AUC/MDL cards, dual-metric alignment scatterplots, cumulative causal ablation curves vs. random-head controls, and pair-level CoT traces — all 100% client-side in your browser.

To compare multiple local runs side-by-side in a local dev build:

```bash
glasschain compare path/to/run1/manifest.json path/to/run2/manifest.json \
  --out web/public/data/benchmark_index.json
npm --prefix web run dev
```

---

## 3. Submitting a Verified Run to the Public Leaderboard

To add your benchmark run to the public GlassChain leaderboard:

1. **Place your manifest** in `submissions/<model_key>/<task>_<run_id>.json` (see [`submissions/README.md`](submissions/README.md) for naming conventions).
2. **Check methodological rigor**: Leaderboard submissions must satisfy all 10 flags in `RigorChecklist`:
   - `no_identical_prompts`: every clean/corrupted prompt pair differs strictly
   - `deterministic_greedy_decoding`: `do_sample=false`, `temperature=0.0`
   - `clean_accuracy_gated`: only clean-correct pairs enter behavioral/mechanistic metrics
   - `matched_bos_baseline_and_ablation`: identical BOS handling across baseline and ablation hooks
   - `multi_token_logprob_metric`: full multi-token answer log-probability difference
   - `uniform_pass2_n_valid`: identical valid pair count across all Pass-2 head patching evaluations
   - `pair_grouped_cv`: `StratifiedGroupKFold` grouped by `group_id` to prevent twin leakage
   - `scaled_balanced_probe`: standardized features with class-balanced regularization
   - `permutation_p_value_reported`: out-of-sample permutation selectivity test included
   - `random_head_ablation_control`: causal ablation compared against random-k head controls
3. **Open a Pull Request** modifying only your new file(s) under `submissions/`.
4. **Automated PR Verification**: GitHub Actions (`.github/workflows/validate-submission.yml`) automatically runs `glasschain validate-manifest` (also aliased as `cot-faith validate-manifest`), verifies every `rigor` flag, checks all embedded `sample_traces` for identical clean/corrupted prompts or answers, and posts a metric summary table on the workflow run.
5. Once merged to `main`, `.github/workflows/deploy-pages.yml` automatically rebuilds and publishes the updated GlassChain Explorer.

---

## 4. Code & Explorer Contributions

### Development Setup

```bash
uv pip install -e ".[dev]"
npm --prefix web ci
```

### Verification Commands (Must Pass Before Opening a PR)

```bash
# Python lint + unit tests (CPU, fast)
ruff check src/ tests/ scripts/ runners/
pytest tests/ -v

# TypeScript + Vite production build
npm --prefix web run build
```

### Pull Request Guidelines

- Keep PRs focused and well-scoped.
- Add unit tests under `tests/` for any new metric, corruption type, or schema field.
- Never modify `src/cot_faithfulness/schema.py` in a backward-incompatible way without bumping `SCHEMA_VERSION` and updating both CLI validators and the web explorer types.
