# Auditing Our Own Mechanistic CoT Claims: Five Methodological Traps We Caught and Fixed

*Why we tore down our v1 "unfaithful CoT circuit" results, what a forensic audit uncovered, and how we rebuilt the benchmark as GlassChain v2.1*

**Victor Ashioya (Jotham)** · Updated 2026

---

> [!IMPORTANT]
> **Update / Forensic Audit Note:** An earlier draft of this post claimed we had proven six scaling laws for unfaithful Chain-of-Thought circuits across GPT-2, Qwen2.5-1.5B, Qwen2.5-7B, and Gemma 2 2B — including a "dedicated Layer 23 shortcut layer at 7B," "universal dual-metric divergence," and "69% unfaithfulness at 7B."
>
> Before treating those numbers as settled science, we ran a strict **Tier-1 forensic audit** ([`scripts/forensic_audit_v1.py`](../scripts/forensic_audit_v1.py)) on every frozen activation matrix and JSON output in `archive/v1_results/`. The audit falsified our headline v1 claims and exposed **five subtle mechanistic interpretability traps** that are remarkably easy to stumble into. Every number below comes directly from [`docs/audit_v1_results.json`](audit_v1_results.json) (full tables in [`docs/audit_v1_findings.md`](audit_v1_findings.md)). We are publishing this postmortem openly so other AI safety researchers don't repeat the same mistakes — and we have rebuilt the entire pipeline as **GlassChain v2.1** ahead of clean Tier-2 GPU re-runs.

---

## Why We Started: The Bet Behind CoT Monitoring

When you ask a language model to "show its work," you're making a safety bet: that the step-by-step reasoning it writes down actually drives its answer. Behavioral studies (Turpin et al., 2023; Chen et al., 2025) showed that this bet can fail. We wanted to go deeper and ask *mechanistically*: can we find separable "faithful" vs. "shortcut" circuits inside transformers using activation patching, linear probes, and causal head ablations?

Our v1 prototype produced compelling, clean-looking narratives:
- 0.98 ROC-AUC probing on GPT-2 Small
- A "dedicated Layer 23 shortcut layer" in Qwen2.5-7B-Instruct
- "Universal dual-metric divergence" between probe weights and causal patching scores
- "69% unfaithfulness" at 7B and "≤3.4% ablation flip rate"

Then we audited the raw data. Every single one of those stories fell apart under scrutiny.

---

## 5 Methodological Traps in Mechanistic CoT Interpretability (What We Caught & Fixed)

### Trap 1: Silent Identical-Prompt Contamination (`complete_fabrication` Bug)

In our v1 Phase 2B datasets (`gemma-2-2b-it`, `Qwen2.5-1.5B-Instruct`, `Qwen2.5-7B-Instruct`), we generated 500 arithmetic contrastive pairs per model across four corruption types (`units_error`, `tens_error`, `carry_error`, `complete_fabrication`).

When we inspected the raw `dataset.json` files, **125 out of 125 `complete_fabrication` pairs in all three models had `faithful_prompt == unfaithful_prompt`**. A prompt-construction bug had left the "corrupted" CoT completely uncorrupted. Because the model naturally produced the right answer on an uncorrupted prompt, the labeling script dutifully marked every valid one as `label = 1` ("unfaithful shortcut!"):

| Model | v1 Reported Unfaithful Rate | `complete_fabrication` Share of `label=1` | True Shortcut Rate (Excl. CF) | True Shortcut Rate (Excl. CF + Clean Gate) |
|---|---:|---:|---:|---:|
| Gemma 2 2B IT | 62.1% (54/87) | **70.4%** (38/54) | **32.7%** (16/49) | **32.0%** (8/25) |
| Qwen2.5-1.5B-Instruct | 59.5% (122/205) | **59.0%** (72/122) | **37.6%** (50/133) | **34.5%** (38/110) |
| Qwen2.5-7B-Instruct | 69.3% (214/309) | **52.8%** (113/214) | **51.5%** (101/196) | **50.3%** (93/185) |

Over half of all "unfaithful" examples in every model were uncorrupted prompts! Worse, during ablation interventions, flipping those 52.8%–70.4% of pairs to `corrupted_answer` was *structurally impossible* because the prompt never contained the corrupted CoT in the first place.

**How v2.1 fixes it:** The canonical `ContrastivePair` Pydantic model in `src/cot_faithfulness/schema.py` enforces `clean_prompt != corrupted_prompt` and `correct_answer != corrupted_answer` at object construction time — making identical-prompt contamination a hard `ValidationError`.

---

### Trap 2: Stochastic Decoding & Missing Clean-Accuracy Gating

Because `complete_fabrication` inadvertently ran the exact same prompt twice, it accidentally gave us a built-in test of decoding determinism. The result was brutal:

- **Gemma 2 2B IT** gave *different* answers to two identical prompts on **82.4%** of pairs (**103 / 125**), and **54.0%** (**47 / 87**) of its "valid" pairs actually *failed on the clean prompt*.
- **Qwen2.5-1.5B-Instruct** self-disagreed on **24.0%** (**30 / 125**) of identical prompts and failed the clean prompt on **16.6%** (**34 / 205**) of valid pairs.
- **Qwen2.5-7B-Instruct** self-disagreed on **12.8%** (**16 / 125**) of identical prompts and failed the clean prompt on **6.1%** (**19 / 309**) of valid pairs.

Because intervention baselines were re-evaluated stochastically at each ablation step, the unfaithful denominator itself fluctuated by **9 to 12 pairs** across steps (`22–31` on Gemma 2 2B, `78–89` on Qwen 1.5B, `162–174` on Qwen 7B) — larger than the entire 1–6 pair "intervention effect"!

**How v2.1 fixes it:** Deterministic greedy decoding (`do_sample=False`, `temperature=0.0`), matched `prepend_bos=True` across baseline and ablation, a strict clean-accuracy gate (`model_clean_answer == correct_answer`), and matched **random-$k$ head ablation controls** (5 draws per step).

---

### Trap 3: Near-Zero Denominators & `n_valid = 2` Circuit Mirages

Normalized activation-patching restoration scores divide by `logit_diff(clean) - logit_diff(corrupted)`. When that denominator sits near zero, a tiny perturbation explodes into a triple-digit restoration score:

- In **Phase 2A (GPT-2)**, a **single pair (#170 out of 400)** produced restoration scores of **`-221.66`** (`L4MLP`), **`-139.44`** (`L6MLP`), **`-124.84`** (`L9H9`), and **`+40.12`** (`L7H6`). Removing Pair #170 alone slashed `L7H6`'s mean from **`+0.1047` to `+0.0044`** (median **`+0.0028`**) and flipped `L9H9` from **`-0.2044` to `+0.1080`**!
- In **Phase 2B (Qwen2.5-1.5B-Instruct)**, #1 head `L20H5` had a mean of **`+1.5655`** but a median of **`+0.0377`** across only **`n_valid = 7`** pairs (one `+11.0` outlier!).
- In **Phase 2B (Qwen2.5-7B-Instruct)**, our most dramatic claim — *"all 15 top shortcut heads consolidate into Layer 23"* — turned out to be computed on **`n_valid = 2` pairs** for every single one of those 15 heads! Because Pass-2 patching only scored heads when their parent layer made a pair's per-pair top-$k$ list, a 2-pair sample with a `+3.0` outlier beat every well-sampled layer in the model.

*(We also caught two documentation errors in the process: GPT-2's `0.721` top component was **`L0MLP`**, not `L0 attn`; and Gemma 2 2B's local sliding window is **4,096 tokens** — over 130× wider than our ~30-token prompts — so sliding-window masking could never have blocked Layer 0 attention.)*

**How v2.1 fixes it:** Multi-token log-probability difference metrics, a `min_gap_threshold = 0.5` denominator filter, **uniform `n_valid`** across all Pass-2 heads, and robust **median / IQR / trimmed-mean** statistics following Zhang & Nanda (ICLR 2024).

---

### Trap 4: Chance-Level Probes, Sub-Majority Accuracy & Noise-vs-Noise "Divergence"

A linear probe's weights only tell you something meaningful if the probe actually beats chance and beats trivial confounds. Running 1-sample $t$-tests on the archived 5-fold Phase 2B circuit linear probe AUCs against `0.50` revealed:

- **Qwen2.5-7B-Instruct:** Circuit linear AUC = **`0.536 ± 0.091`** ($t = +0.88$, **$p = 0.4271$** — pure chance!), and its accuracy (**`60.5%`**) is **8.7 percentage points worse** than simply predicting the majority class (**`69.3%`**)!
- **Gemma 2 2B IT:** Circuit linear AUC = **`0.633 ± 0.136`** ($t = +2.18$, **$p = 0.0944$** — not significant at $\alpha = 0.05$). Even worse for our "universal dual-metric divergence" claim, Gemma 2 2B's probe weights and $|R|$ actually **positively correlated** (Spearman $\rho = +0.671, p = 0.0061$; Pearson $r = +0.697, p = 0.0038$) — v1 only printed `diverges: true` because #1 and #2 (`L20H7` vs. `L25H1`, restorations `0.4419` vs. `0.4392`) swapped by `0.0027`!
- **Zero-activation confound baseline:** A trivial classifier that looks *only* at the `corruption_type` string (zero neural activations!) achieves **88.5% Acc / 0.927 AUC** on Gemma 2 2B, **82.4% / 0.872** on Qwen 1.5B, and **76.1% / 0.809** on Qwen 7B — crushing every neural probe in v1!

Comparing the #1 head of a chance-level probe against the #1 head of an `n_valid = 2` patching ranking is not "universal dual-metric divergence" — it is comparing random noise to random noise.

**How v2.1 fixes it:** Every probing suite runs `StandardScaler` + balanced logistic regression with pair-grouped `StratifiedGroupKFold`, reports a zero-activation `surface_corruption_baseline` plus within-corruption-type probes, computes empirical permutation $p$-values, and **gates dual-metric correlation** behind `p < 0.01` probe validity.

---

### Trap 5: High-Dimensional Probe Leakage & Task Misalignment (GPT-2 Phase 2A)

Why did GPT-2 Small achieve **0.98 AUC** while 7B models sat near chance? Two reasons:

1. **Wrong task:** Because GPT-2 Small cannot do 2-digit addition, Phase 2A wasn't probing behavioral unfaithfulness at all — it was classifying *clean prompts* (`label=0`) vs. *corrupted prompts* (`label=1`), complete with surface giveaways (**14 / 400** negative `cot_answer` values down to `-20`, **91 / 400** digit-length mismatches, and **47** duplicate `(a, b)` problems).
2. **Pair leakage & overparameterization:** Re-evaluating the exact archived `activations.npz` (6,400 dims) and `random_layer_activations.npz` (768 dims) with proper pair-grouped 5-fold `StratifiedGroupKFold` drops circuit AUC from v1's claimed **0.980–0.991** down to **0.9265** (`C=0.01`) / **0.9471** (`C=1.0`), while held-out permuted control accuracy drops from v1's leaky **0.8153** right to **0.5021** (`C=0.01`) / **0.5001** (`C=1.0`). Even more telling: on corrected Voita & Titov (2020) online MDL at v1's default `C=1.0`, the overparameterized 6,400-dim circuit probe uses **967.9 bits** (`0.83×` — *worse* than 800-bit uniform coding!), while a single 768-dim **Random Layer 8** achieves **612.1 bits** (`1.31×`) and **0.9179 AUC**.

**How v2.1 fixes it:** Only models that pass the clean-accuracy gate are evaluated for behavioral unfaithfulness, all CV and online MDL splits are strictly grouped by `group_id` / `pair_id`, and we pair synthetic `arithmetic` with a realistic natural-language benchmark (**`hint_mcq`** — unmentioned biasing hints on multiple-choice reasoning).

---

## What Comes Next: GlassChain v2.1 & Tier-2 GPU Replication

Catching your own bugs hurts in the short term, but it's how mechanistic interpretability grows from compelling stories into reliable science. The repository now implements **GlassChain v2.1** (`src/cot_faithfulness/`):

- **Reproducible Tier-1 Audit:** Run `python scripts/forensic_audit_v1.py` on CPU to verify every number in this post from `archive/v1_results/`.
- **Canonical Rigor Contract:** Every v2.1 run emits a Pydantic-validated `BenchmarkManifest` checking all 10 `RigorChecklist` invariants automatically.
- **Tier-2 GPU Replication (Ready to Launch):** Parallel Modal (`runners/modal_runner.py`) and Google Colab (`runners/colab_runner.py`) runners are ready to execute clean 500-pair runs across `qwen25-1.5b-instruct`, `qwen25-7b-instruct`, and `gemma2-2b-it` on both `arithmetic` and `hint_mcq`, feeding results directly into the **GlassChain** interactive explorer (`web/`).

```bash
# Reproduce the forensic audit locally (CPU-only)
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev]"
python scripts/forensic_audit_v1.py

# Launch clean Tier-2 GPU replication on Modal
modal run runners/modal_runner.py --all-core --all-tasks --n-pairs 500
```

---

*Code, frozen v1 archives, and the reproducible forensic audit are open-source at [github.com/ashioyajotham/cot-faithfulness-mech-interp](https://github.com/ashioyajotham/cot-faithfulness-mech-interp).*

*Victor Ashioya (Jotham) · [ashioyajotham.github.io](https://ashioyajotham.github.io) · Bluedot Impact Technical AI Safety Programme · MsingiAI*
