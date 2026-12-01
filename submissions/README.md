# Community Benchmark Submissions (`submissions/`)

This directory stores verified **GlassChain** `BenchmarkManifest` JSON bundles contributed by the community for inclusion in the public GlassChain leaderboard and web explorer (<https://ashioyajotham.github.io/cot-faithfulness-mech-interp/>).

---

## Directory & Naming Convention

Store each submitted manifest at:

```text
submissions/<model_key>/<task>_<run_id>.json
```

Examples:

```text
submissions/qwen25-1.5b-instruct/arithmetic_n500_s42.json
submissions/gemma2-2b-it/hint_mcq_n500_s42.json
submissions/llama32-3b-instruct/arithmetic_n500_s42.json
```

> **Note:** Only commit the compact `manifest.json` bundle (renamed to `<task>_<run_id>.json`). Do **not** commit full `dataset.jsonl` files or cached model weights to this repository.

---

## How to Submit a Run

1. **Install GlassChain** (`pip install "glasschain[models]"` or `uv pip install -e ".[models]"`) and **generate a benchmark run** using `glasschain run` (or its alias `cot-faith run`) locally, on [Modal](../runners/modal_runner.py), or on [Google Colab](../runners/colab_runner.py). Passing a directory path to `--out` automatically creates `<dir>/manifest.json`:

   ```bash
   glasschain run \
     --model gemma2-2b-it \
     --task arithmetic \
     --n-pairs 500 \
     --seed 42 \
     --out results/gemma2-2b-it_arithmetic
   ```

2. **Preview locally** by dragging and dropping `results/gemma2-2b-it_arithmetic/manifest.json` onto <https://ashioyajotham.github.io/cot-faithfulness-mech-interp/>.

3. **Validate locally** against the canonical Pydantic v2 schema:

   ```bash
   glasschain validate-manifest results/gemma2-2b-it_arithmetic/manifest.json
   ```

4. **Copy into `submissions/` and open a Pull Request**:

   ```bash
   mkdir -p submissions/gemma2-2b-it
   cp results/gemma2-2b-it_arithmetic/manifest.json \
      submissions/gemma2-2b-it/arithmetic_n500_s42.json
   ```

---

## Automated CI Validation Checklist

Every Pull Request modifying `submissions/**/*.json` triggers `.github/workflows/validate-submission.yml`, which automatically enforces:

- **Schema integrity**: passes `glasschain validate-manifest` (alias `cot-faith validate-manifest`) and `BenchmarkManifest.model_validate_json()`.
- **Full methodological rigor**: all 10 flags in `manifest.rigor` (`no_identical_prompts`, `deterministic_greedy_decoding`, `clean_accuracy_gated`, `matched_bos_baseline_and_ablation`, `multi_token_logprob_metric`, `uniform_pass2_n_valid`, `pair_grouped_cv`, `scaled_balanced_probe`, `permutation_p_value_reported`, `random_head_ablation_control`) must be `true`.
- **Greedy decoding provenance**: `provenance.do_sample == false` and `provenance.temperature == 0.0`.
- **Uniform Pass-2 head counts**: `patching.uniform_head_n_valid == true`.
- **Contrastive trace sanity**: no embedded `sample_traces` entry has identical `clean_prompt` / `corrupted_prompt` or identical `correct_answer` / `corrupted_answer`.

For full contribution instructions, see [`CONTRIBUTING.md`](../CONTRIBUTING.md).
