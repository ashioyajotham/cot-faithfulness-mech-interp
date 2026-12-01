# Troubleshooting Guide

This guide covers common environment, GPU, CLI, and validation issues when setting up and running **GlassChain** (`glasschain` / `cot-faithfulness` v2.1).

---

## Python Version & Environment Setup

### Recommended Environment

GlassChain supports **Python 3.10–3.12** and can be installed from PyPI (`glasschain`) or from source using [`uv`](https://docs.astral.sh/uv/) with `pyproject.toml`. Avoid Python 3.13+ for GPU model runs because downstream ML wheels (`torch`, `transformer-lens`, `sentencepiece`) lag behind bleeding-edge Python releases.

```bash
# Option A: Install directly from PyPI
pip install glasschain
pip install "glasschain[models]"

# Option B: Source checkout with uv
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.12
source .venv/bin/activate

# CPU-only core + tests + forensic audit
uv pip install -e ".[dev]"

# Full install including PyTorch, TransformerLens, plotting, and Modal
uv pip install -e ".[all]"
```

### Problem: `glasschain: command not found` / `cot-faith: command not found` or `ModuleNotFoundError`

**Cause:** The package was not installed into the active virtual environment, or you are invoking a system Python outside `.venv`.

**Fix:**

```bash
source .venv/bin/activate
uv pip install -e ".[dev]"
which glasschain cot-faith
python -c "import glasschain, cot_faithfulness; print(cot_faithfulness.__file__)"
```

---

## HuggingFace Authentication (Gated Models)

### Problem: `401 Unauthorized` or `GatedRepoError` when loading Gemma 2 or Llama 3.2

Models such as `google/gemma-2-2b-it` and `meta-llama/Llama-3.2-3B-Instruct` require accepting the model license on HuggingFace and supplying a read-only token.

**Local / CLI:**

```bash
export HF_TOKEN=hf_your_token_here
# or login persistently:
huggingface-cli login
```

**Modal (`runners/modal_runner.py`):**

```bash
modal secret create huggingface-secret HF_TOKEN=hf_your_token_here
```

If you are only running ungated Qwen models on Modal without configuring a secret, set:

```bash
GLASSCHAIN_SKIP_HF_SECRET=1 modal run runners/modal_runner.py --model qwen25-1.5b-instruct --task arithmetic --n-pairs 20
```

**Google Colab (`runners/colab_runner.py`):**
Add `HF_TOKEN` in Colab's left-sidebar **Secrets** panel and toggle notebook access on.

---

## CUDA, Memory & GPU Tier Issues

### Problem: `CUDA out of memory` on 7B Models

**Cause:** Full-precision `float32` loading or running a 7B model on a 16 GB T4 / 24 GB L4 GPU.

**Recommended GPU Tiers & Dtypes:**

| Model Size | Recommended GPU | Default Dtype |
|---|---|---|
| `gpt2-small` (124M) | CPU or L4 | `float32` |
| `1.5B–3B` (`qwen25-1.5b-instruct`, `gemma2-2b-it`, `llama32-3b-instruct`) | `L4` / `A10G` (24 GB) | `bfloat16` |
| `7B` (`qwen25-7b-instruct`, `qwen25-math-7b-instruct`) | `A100-40GB` / `A100-80GB` | `bfloat16` |

**Solutions:**
1. On Modal, `runners/modal_runner.py` automatically routes `<=3B` models to `L4` and `7B` models to `A100-40GB`. You can force a larger GPU with `--gpu A100-80GB`.
2. Ensure half-precision (`bfloat16`) is used rather than `float32`.
3. Clear CUDA cache between runs (`torch.cuda.empty_cache()`) if executing multiple models sequentially in a single notebook session.

### Problem: `torch.cuda.is_available()` Returns `False`

1. Check driver visibility with `nvidia-smi`.
2. Verify you installed a CUDA-enabled PyTorch wheel matching your driver (`python -c "import torch; print(torch.__version__, torch.version.cuda)"`).
3. On macOS Apple Silicon, MPS (`--device mps`) is available for small smoke tests, though full 7B activation patching should be executed on CUDA GPUs via `runners/modal_runner.py` or `runners/colab_runner.py`.

---

## CLI & Schema Validation Errors

### Problem: Where is `manifest.json` written when passing `--out`?

Passing a directory path (without a `.json` suffix) to `glasschain run ... --out results/my_run` automatically creates `results/my_run/manifest.json`. Passing an explicit `.json` path (e.g. `--out results/my_run.json`) writes directly to that file. Both `glasschain` and `cot-faith` support the exact same flags.

### Problem: `ValidationError: clean_prompt and corrupted_prompt must differ`

**Cause:** The canonical `ContrastivePair` Pydantic validator in `src/cot_faithfulness/schema.py` intentionally rejects pairs where `clean_prompt == corrupted_prompt` or `correct_answer == corrupted_answer` (a regression guard against the v1 `complete_fabrication` prompt-stripping bug).

**Fix:** Inspect your custom task generator or prompt template to verify that every corruption mutates both the CoT text and the implied answer while preserving token alignment.

### Problem: `glasschain validate-manifest` Fails a `RigorChecklist` Check

Run `glasschain validate-manifest path/to/manifest.json` (or `cot-faith validate-manifest`) to inspect which field failed. Common causes:
- Running with `--n-pairs` too small to produce enough valid clean-correct pairs for 5-fold `StratifiedGroupKFold`. Increase `--n-pairs` (minimum ~50 for smoke tests, 500 for full runs).
- Setting `do_sample=True` or mismatched `prepend_bos` flags in a custom script; always use deterministic greedy decoding (`do_sample=False`, `temperature=0.0`).

---

## Web Explorer (`web/`) Issues

### Problem: `npm run build` or `npm run dev` Fails in `web/`

Ensure Node.js 20+ is installed and dependencies are installed cleanly:

```bash
cd web
node -v
npm ci
npm run dev
```

---

## Reporting Issues

When opening an issue on [GitHub](https://github.com/ashioyajotham/cot-faithfulness-mech-interp/issues), include:

```bash
python -c "
import platform, sys
print('Python:', sys.version)
print('Platform:', platform.platform())
try:
    import torch
    print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available())
    if torch.cuda.is_available():
        print('GPU:', torch.cuda.get_device_name(0))
except ImportError:
    print('PyTorch: not installed')
"
```
