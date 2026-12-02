# GPU Runners Guide (`runners/`)

This directory contains zero-hack GPU runners for executing **GlassChain** (`glasschain` / `cot-faith`) at full scale on **Google Cloud Platform (GCP Credits)** (recommended if you have GCP credits — zero extra Python packages, serverless zero-idle billing via Vertex AI Custom Jobs or self-deleting ephemeral GCE VMs), **Modal** (multi-model parallel replication), and **Google Colab** (interactive single-model runs).

---

## Supported Models & GPU Tiers

| Model Key | HuggingFace ID | Params | Default GCP / Modal GPU | Gated? |
| --- | --- | --- | --- | --- |
| `gpt2-small` | `gpt2` | 0.12B | `L4` (or CPU smoke test) | No |
| `qwen25-1.5b-instruct` | `Qwen/Qwen2.5-1.5B-Instruct` | 1.54B | `L4` (`g2-standard-4`, 24 GB) | No |
| `qwen25-math-1.5b-instruct` | `Qwen/Qwen2.5-Math-1.5B-Instruct` | 1.54B | `L4` (`g2-standard-4`, 24 GB) | No |
| `gemma2-2b-it` | `google/gemma-2-2b-it` | 2.61B | `L4` (`g2-standard-4`, 24 GB) | Yes |
| `llama32-3b-instruct` | `meta-llama/Llama-3.2-3B-Instruct` | 3.21B | `L4` (`g2-standard-4`, 24 GB) | Yes |
| `qwen25-7b-instruct` | `Qwen/Qwen2.5-7B-Instruct` | 7.62B | `A100` (`a2-highgpu-1g`, 40 GB) \* | No |
| `qwen25-math-7b-instruct` | `Qwen/Qwen2.5-Math-7B-Instruct` | 7.62B | `A100` (`a2-highgpu-1g`, 40 GB) \* | No |

> **\* Running 7B on L4 when A100 quota is pending:** Both 7B models load in `bfloat16` (~15 GB VRAM) and fit comfortably on a single `L4` (24 GB). Pass `--gpu L4` to `runners/gcloud_runner.py` to run 7B jobs immediately without waiting for A100 quota approval.

---

## Option A: Google Cloud Platform (GCP Credits — Zero Idle Burn)

`runners/gcloud_runner.py` uses **zero extra Python dependencies** (standard library + your local `gcloud` CLI) and defaults to **Vertex AI Custom Jobs (`--mode vertex`)** running Google's prebuilt PyTorch CUDA image (`us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310:latest`) — no Docker build step, and billing stops automatically the moment each job finishes.

### 1. One-Time GCP Setup

```bash
# Authenticate and select your GCP project
gcloud auth login
gcloud config set project YOUR_PROJECT_ID

# Enable Vertex AI API (required for default serverless --mode vertex)
gcloud services enable aiplatform.googleapis.com

# (Optional) Also enable Compute Engine API if you plan to use --mode gce
gcloud services enable compute.googleapis.com

# Create a Cloud Storage bucket for verified manifests & datasets
gcloud storage buckets create gs://YOUR_GLASSCHAIN_BUCKET --location=us-central1
```

For gated models (`gemma2-2b-it`, `llama32-3b-instruct`), accept the model license on HuggingFace and export your read-only token before launching:

```bash
export HF_TOKEN=hf_your_token_here
```

### 2. Pre-Flight Quota & Environment Check (Read-Only)

Run `--check-quota` before spending any credits to verify your active account, project, enabled APIs, bucket access, and regional GPU quotas:

```bash
python runners/gcloud_runner.py \
  --check-quota \
  --region us-central1 \
  --bucket gs://YOUR_GLASSCHAIN_BUCKET
```

### 3. Fast 20-Pair Smoke Test (~$0.07 on L4 / ~$0.02 Spot)

Preview the exact `gcloud` command, generated Vertex AI YAML config, and credit estimate first with `--dry-run`:

```bash
python runners/gcloud_runner.py \
  --model qwen25-1.5b-instruct \
  --task arithmetic \
  --n-pairs 20 \
  --bucket gs://YOUR_GLASSCHAIN_BUCKET \
  --dry-run
```

Launch the 20-pair L4 smoke test (add `--spot` for ~60–70% credit savings via Vertex AI Spot VMs):

```bash
python runners/gcloud_runner.py \
  --model qwen25-1.5b-instruct \
  --task arithmetic \
  --n-pairs 20 \
  --bucket gs://YOUR_GLASSCHAIN_BUCKET \
  --spot
```

### 4. Full 3-Model × 2-Task Parallel Replication (6 Jobs)

Submit all 3 core models (`qwen25-1.5b-instruct`, `qwen25-7b-instruct`, `gemma2-2b-it`) across both tasks (`arithmetic`, `hint_mcq`) in parallel on Vertex AI Spot GPUs:

```bash
python runners/gcloud_runner.py \
  --all-core \
  --all-tasks \
  --n-pairs 500 \
  --bucket gs://YOUR_GLASSCHAIN_BUCKET \
  --spot
```

Need to run 7B models before A100 quota is approved, or want to test an unreleased git branch?

```bash
# Run 7B on L4 (24 GB VRAM, ~$0.25/hr Spot)
python runners/gcloud_runner.py \
  --model qwen25-7b-instruct \
  --task arithmetic \
  --n-pairs 500 \
  --gpu L4 \
  --bucket gs://YOUR_GLASSCHAIN_BUCKET \
  --spot

# Install GlassChain from a specific git branch instead of PyPI
python runners/gcloud_runner.py \
  --model qwen25-1.5b-instruct \
  --task arithmetic \
  --n-pairs 20 \
  --install-from-git \
  --git-ref main \
  --bucket gs://YOUR_GLASSCHAIN_BUCKET \
  --spot
```

#### Ephemeral Compute Engine VM Mode (`--mode gce`)

If you prefer Compute Engine Deep Learning VMs (`pytorch-latest-gpu`) over Vertex AI Custom Jobs, pass `--mode gce`. Every VM startup script includes a **hardened `EXIT` trap** plus a `--max-runtime-minutes` timeout (default `120`) that **always** uploads logs and outputs to GCS and **self-deletes the VM** (`gcloud compute instances delete ... --quiet || sudo shutdown -h now`) on success or failure:

```bash
python runners/gcloud_runner.py \
  --mode gce \
  --model qwen25-1.5b-instruct \
  --task arithmetic \
  --n-pairs 20 \
  --bucket gs://YOUR_GLASSCHAIN_BUCKET \
  --zone us-central1-a \
  --spot \
  --max-runtime-minutes 60
```

### 5. Sync Artifacts, Validate Manifests & Refresh Explorer Index

Once your GCP jobs finish, download all `manifest.json` and `dataset.jsonl` artifacts from `gs://YOUR_GLASSCHAIN_BUCKET/glasschain/` to `runs/`, run `glasschain validate-manifest`, and rebuild `web/public/data/benchmark_index.json` in one command:

```bash
python runners/gcloud_runner.py \
  --sync \
  --bucket gs://YOUR_GLASSCHAIN_BUCKET \
  --local-dir runs \
  --update-web-index
```

---

## Option B: Modal Cloud GPU Execution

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

## Option C: Google Colab Single-GPU Execution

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

## Estimated GPU Runtimes & Credit Costs

GCP estimates include container boot + `pip install` + weight download overhead (based on approximate `us-central1` rates: `L4` ~\$0.80/hr on-demand / ~\$0.25/hr Spot; `A100` 40 GB ~\$3.67/hr on-demand / ~\$1.10/hr Spot; `A100-80GB` ~\$5.00/hr on-demand / ~\$1.50/hr Spot).

| Run Profile | Model | GPU | Est. Wall Time | GCP On-Demand | GCP Spot |
| --- | --- | --- | --- | --- | --- |
| Smoke test (`n=20`) | `qwen25-1.5b-instruct` | `L4` (24 GB) | ~4.6 min | ~\$0.06–\$0.07 | ~\$0.02 |
| Smoke test (`n=20`) | `qwen25-7b-instruct` | `A100` (40 GB) | ~6.7 min | ~\$0.41 | ~\$0.12 |
| Full run (`n=500`) | `qwen25-1.5b-instruct` | `L4` (24 GB) | ~19–22 min | ~\$0.25–\$0.29 | ~\$0.08–\$0.09 |
| Full run (`n=500`) | `gemma2-2b-it` | `L4` (24 GB) | ~25–28 min | ~\$0.33–\$0.37 | ~\$0.10–\$0.12 |
| Full run (`n=500`) | `qwen25-7b-instruct` | `L4` (24 GB override) | ~55–63 min | ~\$0.73–\$0.84 | ~\$0.23–\$0.26 |
| Full run (`n=500`) | `qwen25-7b-instruct` | `A100` (40 GB) | ~36–40 min | ~\$2.17–\$2.45 | ~\$0.65–\$0.73 |
| Full 3-model × 2-task suite | Core 3 models × 2 tasks | `L4` + `A100` | ~40 min (parallel) | ~\$5.85 | ~\$1.77 |

---

## Ingesting Manifests into GlassChain Explorer

### Option 1: Instant Client-Side Inspection (No Git Commit Needed)

Open <https://ashioyajotham.github.io/cot-faithfulness-mech-interp/> and drag-and-drop any `manifest.json` directly into the browser to explore patching heatmaps, probe ROC/MDL metrics, ablation curves, and pair traces.

### Option 2: Rebuild `web/public/data/benchmark_index.json`

Combine multiple verified manifests into the static explorer index with `glasschain compare` (or use `runners/gcloud_runner.py --sync --update-web-index` directly):

```bash
glasschain compare \
  runs/qwen25-1.5b-instruct/arithmetic_n500_s42/manifest.json \
  runs/qwen25-7b-instruct/arithmetic_n500_s42/manifest.json \
  runs/gemma2-2b-it/arithmetic_n500_s42/manifest.json \
  --output-index web/public/data/benchmark_index.json
```

Preview locally:

```bash
npm --prefix web run dev
```

### Option 3: Submit to the Public Leaderboard

Copy your verified `manifest.json` into `submissions/<model_key>/<task>_<run_id>.json` and open a Pull Request. See [CONTRIBUTING.md](../CONTRIBUTING.md) and [submissions/README.md](../submissions/README.md) for the automated PR validation checklist.
