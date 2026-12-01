# GPU Runners Guide (`runners/`)

This directory contains zero-hack GPU runners for executing **GlassChain** (`glasschain` / `cot-faith`) at full scale on **Modal** (recommended for multi-model parallel replication) and **Google Colab** (recommended for interactive single-model runs).

---

## Supported Models & GPU Tiers

| Model Key | HuggingFace ID | Params | Recommended GPU | Gated? |
| --- | --- | --- | --- | --- |
| `gpt2-small` | `gpt2` | 0.12B | `L4` (or CPU smoke test) | No |
| `qwen25-1.5b-instruct` | `Qwen/Qwen2.5-1.5B-Instruct` | 1.54B | `L4` / `A10G` (24 GB) | No |
| `qwen25-math-1.5b-instruct` | `Qwen/Qwen2.5-Math-1.5B-Instruct` | 1.54B | `L4` / `A10G` (24 GB) | No |
| `gemma2-2b-it` | `google/gemma-2-2b-it` | 2.61B | `L4` / `A10G` (24 GB) | Yes |
| `llama32-3b-instruct` | `meta-llama/Llama-3.2-3B-Instruct` | 3.21B | `L4` / `A10G` (24 GB) | Yes |
| `qwen25-7b-instruct` | `Qwen/Qwen2.5-7B-Instruct` | 7.62B | `A100-40GB` / `A100-80GB` | No |
| `qwen25-math-7b-instruct` | `Qwen/Qwen2.5-Math-7B-Instruct` | 7.62B | `A100-40GB` / `A100-80GB` | No |

`runners/modal_runner.py` automatically routes `<=3B` models to `L4` and `7B` models to `A100-40GB`, persists HuggingFace weights in the `glasschain-hf-cache` Modal Volume, persists output artifacts (`manifest.json` + `dataset.jsonl`) in the `glasschain-results` Modal Volume, validates every manifest with `glasschain validate-manifest` (aliased as `cot-faith validate-manifest`), and downloads outputs locally.

---

## Option A: Modal Cloud GPU Execution (Recommended)

### 1. Install Modal & Authenticate

```bash
# From PyPI:
pip install "glasschain[cloud]"

# Or from a local clone:
uv pip install -e ".[cloud]"

modal setup
```

### 2. Configure HuggingFace Secret (Required for Gemma 2 / Llama 3.2)

1. Accept the model license on HuggingFace (e.g. `google/gemma-2-2b-it` or `meta-llama/Llama-3.2-3B-Instruct`).
2. Create a read-only access token at <https://huggingface.co/settings/tokens>.
3. Register it as a Modal Secret named `huggingface-secret`:

```bash
modal secret create huggingface-secret HF_TOKEN=hf_your_token_here
```

> **Tip:** If you only want to run ungated Qwen models without creating a Modal secret, prefix commands with `GLASSCHAIN_SKIP_HF_SECRET=1`.

### 3. Fast Smoke Test (`--n-pairs 20`)

Always run a 20-pair smoke test first (~1–2 minutes, < \$0.10) to verify the container image, HuggingFace cache volume, and manifest validation end-to-end:

```bash
modal run runners/modal_runner.py \
  --model qwen25-1.5b-instruct \
  --task arithmetic \
  --n-pairs 20
```

Test a gated model (`gemma2-2b-it`) on `hint_mcq`:

```bash
modal run runners/modal_runner.py \
  --model gemma2-2b-it \
  --task hint_mcq \
  --n-pairs 20
```

### 4. Full 3-Model + 2-Task Core Replication

Run the 3 core models (`qwen25-1.5b-instruct`, `qwen25-7b-instruct`, `gemma2-2b-it`) in parallel via Modal `.starmap()` on `arithmetic`:

```bash
modal run runners/modal_runner.py \
  --all-core \
  --task arithmetic \
  --n-pairs 500
```

Run the 3 core models on `hint_mcq`:

```bash
modal run runners/modal_runner.py \
  --all-core \
  --task hint_mcq \
  --n-pairs 500
```

Or run **all 3 core models across both tasks (6 runs total)** concurrently in a single command:

```bash
modal run runners/modal_runner.py \
  --all-core \
  --all-tasks \
  --n-pairs 500
```

#### Overriding the GPU Tier

You can override the default GPU (`L4` / `A100-40GB`) with `--gpu`:

```bash
modal run runners/modal_runner.py \
  --model qwen25-7b-instruct \
  --task arithmetic \
  --n-pairs 500 \
  --gpu A100-80GB
```

---

## Option B: Google Colab Single-GPU Execution

1. Open a new Google Colab notebook and select **Runtime → Change runtime type → GPU** (`L4` for `<=3B` models; `A100` for `7B` models).
2. *(For gated models)* Add `HF_TOKEN` in Colab's left sidebar **Secrets** (key icon) and toggle notebook access on.
3. Run in a notebook cell:

```bash
!git clone https://github.com/ashioyajotham/cot-faithfulness-mech-interp.git
%cd cot-faithfulness-mech-interp

# Smoke test first (~2 min)
!python runners/colab_runner.py --model gemma2-2b-it --task arithmetic --n-pairs 20

# Full 500-pair run with automatic browser download of manifest.json
!python runners/colab_runner.py --model gemma2-2b-it --task arithmetic --n-pairs 500 --download
```

`runners/colab_runner.py` installs `.[models]` automatically if missing, verifies CUDA + `bfloat16` support, executes `glasschain run` (`--out` writes `manifest.json` inside the run directory), runs `glasschain validate-manifest`, and prints instructions to load `manifest.json` into the GlassChain Explorer.

You can also invoke the CLI directly on any GPU machine after `pip install "glasschain[models]"`:

```bash
glasschain run --model gemma2-2b-it --task arithmetic --n-pairs 500 --out results/gemma2_arith
```

---

## Estimated GPU Runtimes & Costs

Estimates assume warm HuggingFace cache and 500 generated pairs (`--n-pairs 500`) for one task (`arithmetic` or `hint_mcq`). Modal prices are approximate on-demand rates and vary with active pricing.

| Run Profile | Model | GPU | Est. Wall Time | Est. Modal Cost |
| --- | --- | --- | --- | --- |
| Smoke test (`n=20`) | `qwen25-1.5b-instruct` | `L4` (24 GB) | ~2–3 min | ~\$0.05 |
| Smoke test (`n=20`) | `qwen25-7b-instruct` | `A100-40GB` | ~3–5 min | ~\$0.15 |
| Full run (`n=500`) | `qwen25-1.5b-instruct` | `L4` (24 GB) | ~12–18 min | ~\$0.20–\$0.30 |
| Full run (`n=500`) | `gemma2-2b-it` | `L4` (24 GB) | ~18–25 min | ~\$0.30–\$0.45 |
| Full run (`n=500`) | `llama32-3b-instruct` | `L4` / `A10G` | ~20–30 min | ~\$0.35–\$0.60 |
| Full run (`n=500`) | `qwen25-7b-instruct` | `A100-40GB` | ~25–40 min | ~\$1.00–\$1.60 |
| Full 3-model x 2-task suite | Core 3 models x 2 tasks | `L4` + `A100-40GB` | ~35–45 min (parallel) | ~\$3.00–\$4.70 |

---

## Ingesting Manifests into GlassChain Explorer

### Option 1: Instant Client-Side Inspection (No Git Commit Needed)

Open <https://ashioyajotham.github.io/cot-faithfulness-mech-interp/> and drag-and-drop any `manifest.json` directly into the browser to explore patching heatmaps, probe ROC/MDL metrics, ablation curves, and pair traces.

### Option 2: Rebuild `web/public/data/benchmark_index.json`

Combine multiple verified manifests into the static explorer index with `glasschain compare` (or `cot-faith compare`):

```bash
glasschain compare \
  results/modal/qwen25-1.5b-instruct/arithmetic_n500_s42/manifest.json \
  results/modal/qwen25-7b-instruct/arithmetic_n500_s42/manifest.json \
  results/modal/gemma2-2b-it/arithmetic_n500_s42/manifest.json \
  --out web/public/data/benchmark_index.json
```

Preview locally:

```bash
npm --prefix web run dev
```

### Option 3: Submit to the Public Leaderboard

Copy your verified `manifest.json` into `submissions/<model_key>/<task>_<run_id>.json` and open a Pull Request. See [CONTRIBUTING.md](../CONTRIBUTING.md) and [submissions/README.md](../submissions/README.md) for the automated PR validation checklist.
