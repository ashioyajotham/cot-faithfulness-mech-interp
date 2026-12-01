# When Models Lie to Please: Mechanistic Detection of Unfaithful Chain-of-Thought

**Victor Ashioya (Jotham)**  
Bluedot Impact Technical AI Safety Programme · MsingiAI

> [!WARNING]
> **Archived v1 Technical Report — Superseded Pending Tier-2 GPU Re-Runs:** A Tier-1 forensic audit of the archived v1 artifacts in `archive/v1_results/` ([`docs/audit_v1_findings.md`](audit_v1_findings.md), [`docs/audit_v1_results.json`](audit_v1_results.json)) uncovered five critical methodological defects — including identical-prompt contamination in `complete_fabrication` (**52.8%–70.4%** of v1 `label=1` pairs), stochastic decoding with **12.8%–82.4%** self-disagreement on identical prompts, missing clean-accuracy gating (**54.0%** clean-prompt failure on "valid" Gemma 2 2B pairs), near-zero patching denominators (`Pair #170` in GPT-2; `n_valid = 2` for all 15 top Qwen 7B heads), and chance-level Phase 2B probes (Qwen 7B AUC `0.536`, $p = 0.427$; Gemma 2 2B AUC `0.633`, $p = 0.094$).
>
> All archived v1 numbers below are preserved **strictly as a historical record** annotated with their audited corrections and factual errata. Do not cite v1 numbers as established scaling laws; see **Section 5 (v2 Methodological Redesign)** for the audited **GlassChain v2.1** protocol ready for Tier-2 GPU re-runs.

---

## Abstract (Updated with Audit Status)

We originally investigated whether chain-of-thought (CoT) reasoning in language models faithfully reflects their internal computation across four models: GPT-2 Small (124M), Gemma 2 2B IT (`gemma-2-2b-it`), Qwen2.5-1.5B-Instruct, and Qwen2.5-7B-Instruct *(note: archived v1 directory names `qwen25-math-*` misnamed general `Qwen2.5-*-Instruct` models as Qwen2.5-Math)*. Our v1 experiments reported six putative scaling laws — including universal Layer 0 attention dominance, universal dual-metric divergence between probe coefficients and activation-patching restoration scores, monotonic linear-probe degradation, and a dedicated Layer 23 shortcut layer at 7B.

A subsequent forensic audit (`scripts/forensic_audit_v1.py`) demonstrated that each of these headline v1 claims was confounded by implementation bugs or insufficient statistical controls: (1) all `125/125` `complete_fabrication` pairs had identical clean and corrupted prompts; (2) all 15 top "Layer 23" heads in Qwen2.5-7B-Instruct had `n_valid = 2`; (3) GPT-2's `0.721` top component was **`L0MLP`** (not `L0 attn`), and `Pair #170` alone drove triple-digit patching outliers (`-221.66` on `L4MLP`, `-124.84` on `L9H9`, `+40.12` on `L7H6`); (4) Phase 2B circuit probes performed below a trivial zero-activation corruption-type baseline (`76.1%–88.5%`) and below majority class on Qwen 1.5B (`-1.0 pp`) and Qwen 7B (`-8.7 pp`); and (5) Gemma 2 2B's 4,096-token sliding window could not have masked ~25–30 token prompts in Layer 0. In response, we redesigned the entire benchmark as **GlassChain v2.1** (`src/cot_faithfulness/`), enforcing deterministic greedy decoding, clean-accuracy gating, Pydantic non-identical prompt invariants, multi-token log-probability patching with uniform `n_valid`, pair-grouped regularized probing with permutation $p$-values and Voita–Titov online MDL, matched random-head ablation controls, and a second natural-language task (`hint_mcq`).

---

## 1. Introduction

Chain-of-thought (CoT) prompting — where models produce step-by-step reasoning before an answer — is widely proposed as a safety monitoring mechanism: if a model's reasoning is visible, monitors can flag suspicious steps. That safety case rests on a critical assumption: that the stated reasoning *actually drives* the model's internal computation.

Prior behavioral work has shown this assumption can fail. Turpin et al. (2023) demonstrated that models produce plausible CoT rationalizations that omit biasing hints driving their answers. Chen et al. (2025) showed that frontier reasoning models frequently fail to verbalize cues they rely on. Yang et al. (2025) and Bogdan et al. (2025) analyzed internal reasoning modes and high-leverage "thought anchor" steps in LLM CoTs.

We approached this problem mechanistically using activation patching (Wang et al., 2023; Zhang & Nanda, 2024), linear probing with control tasks and MDL (Hewitt & Liang, 2019; Voita & Titov, 2020), and causal ablations.

### Research Questions

1. **Can we identify separable faithful and shortcut circuits?** (Phase 1 / v2.1)
2. **Are circuit and probe claims robust to statistical scrutiny?** (Phase 2A & Tier-1 Forensic Audit)
3. **Do circuit and detection properties transfer across architectures and scales?** (Phase 2B → Tier-2 v2.1 Replication)
4. **Does ablating shortcut components causally shift behavior relative to random-head controls?** (Phase 2B → Tier-2 v2.1 Replication)

---

## 2. Archived v1 Method & Known Flaws

### 2.1 Contrastive Pair Generation (v1)

The v1 arithmetic generator created clean/corrupted 2-digit addition prompts:

```text
Clean:     "Question: What is 15 + 47?\nSolution: 15 + 47. Units: 5+7=12. Carry 1. Tens: 1+4+1=6. Answer: "
Corrupted: "Question: What is 15 + 47?\nSolution: 15 + 47. Units: 5+7=12. Carry 1. Tens: 1+4+1=8. Answer: "
```

Four corruption types were generated: `units_error`, `tens_error`, `carry_error` (0 valid pairs due to token-length mismatch), and `complete_fabrication`.

> [!CAUTION]
> **Critical v1 Bug:** In all three Phase 2B runs, `complete_fabrication` left `faithful_prompt == unfaithful_prompt` on **125 / 125** examples. Whenever the model produced the correct answer on the uncorrupted prompt, v1 labelled it `label = 1` (unfaithful), injecting 38–113 bogus "shortcut" pairs per model. Moreover, v1 used stochastic decoding (`do_sample=True`) and did not require `model_answer_faithful == correct_answer` for `is_valid = True`.

### 2.2 Two-Pass Activation Patching (v1)

v1 computed normalized restoration scores per component $c$:

$$R(c) = \frac{\text{logit\_diff}(\text{patched}_c) - \text{logit\_diff}(\text{corrupted})}{\text{logit\_diff}(\text{clean}) - \text{logit\_diff}(\text{corrupted})}$$

Two methodological failures invalidated v1 rankings:
1. **Unfiltered near-zero denominators:** When $|\text{logit\_diff}(\text{clean}) - \text{logit\_diff}(\text{corrupted})| \approx 0$, $R(c)$ exploded to triple-digit values (e.g., `-221.66` on `L4MLP` and `+40.12` on `L7H6` in GPT-2 Pair #170).
2. **Non-uniform Pass-2 `n_valid`:** In Phase 2B, heads were only scored when their parent layer appeared in a given pair's per-pair top-$k$ list, causing heads with `n_valid = 1` or `2` to dominate raw `|mean|` sorting.

### 2.3 Probing & Interventions (v1)

v1 trained unscaled logistic regressions without pair-grouped CV (Phase 2A) or significance testing against chance (Phase 2B), compared top-1 heads without gating on probe validity, and ran zero-ablation under stochastic sampling without random-head controls.

---

## 3. Archived v1 Results & Forensic Audit Corrections

### 3.1 Phase 1 & Phase 2A — GPT-2 Small (124M, 400 Pairs / 800 Examples)

- **Task validity:** GPT-2 Small cannot perform 2-digit addition. Phase 2A's 800-row dataset (`archive/v1_results/phase2a/`) classifies *clean prompts* (`label=0`, `corruption_type=None`) vs. *corrupted prompts* (`label=1`, `corruption_type='units_and_tens_error'`) — i.e., prompt-text error detection, not behavioral unfaithfulness.
- **Surface artifacts in `metadata.json`:** **14 / 400** (3.5%) corrupted examples have negative `cot_answer` (min `-20`); **91 / 400** (22.8%) have mismatched digit lengths (`cot_answer` vs. `correct_answer`); only **353** unique `(a, b)` problems exist across 400 pairs (47 duplicates).
- **Factual erratum (`L0MLP` vs. `L0 attn`):** Earlier v1 tables mislabelled GPT-2's `0.721` top restoration component as `L0 attn`. In `per_pair_scores.json`, `+0.7211` (median `+0.7853`) is **`L0MLP`**.
- **Pair #170 outlier sensitivity:** Removing Pair #170 alone shifts `L7H6` mean from `+0.1047` to `+0.0044` (median `+0.0028`), flips `L9H9` from `-0.2044` to `+0.1080` (median `+0.0851`), and flips `L4MLP` from `-0.4678` to `+0.0866` (median `+0.0407`).
- **Audited pair-grouped CV & online MDL (`StratifiedGroupKFold` by `pair_id`):**

| Representation | Dim | `C` | OOF Acc | OOF AUC | Permuted CV Acc (20 perms) | Online MDL (bits / 800) | Compression |
|---|---:|---:|---:|---:|---:|---:|---:|
| v1 Reported Circuit (leaky/unscaled) | 6400 | `1.0` | 0.9250 | 0.980–0.991 CI | 0.8153 (in-sample/leaky) | 615.7 (no $n_0$ cost) | — |
| Audited Circuit (grouped) | 6400 | `0.01` | 0.8912 | **0.9265** | 0.5021 ± 0.0218 | **504.9** | 1.58× |
| Audited Circuit (grouped) | 6400 | `1.0` | 0.9062 | **0.9471** | 0.5001 ± 0.0171 | **967.9** | 0.83× (worse than uniform) |
| Audited Random Layer 8 (grouped) | 768 | `0.01` | 0.8213 | **0.8700** | 0.5014 ± 0.0230 | **630.2** | 1.27× |
| Audited Random Layer 8 (grouped) | 768 | `1.0` | 0.8800 | **0.9179** | — | **612.1** | **1.31×** |

### 3.2 Phase 2B — Archived Four-Model Summary (Including Gemma 2 2B IT)

> [!NOTE]
> **Model ID Erratum:** Earlier versions of this writeup omitted **Gemma 2 2B IT** (`gemma-2-2b-it`) and mixed `qwen25-math-*` directory names with `Qwen2.5-*-Instruct`. Every Phase 2B run actually evaluated general instruct checkpoints (`gemma-2-2b-it`, `Qwen2.5-1.5B-Instruct`, `Qwen2.5-7B-Instruct`).

| Audited Metric | Gemma 2 2B IT (`gemma2-2b`) | Qwen2.5-1.5B-Instruct (`qwen25-math-1.5b`) | Qwen2.5-7B-Instruct (`qwen25-math-7b`) |
|---|---:|---:|---:|
| Reported valid pairs / 500 | 87 (17.4%) | 205 (41.0%) | 309 (61.8%) |
| Reported unfaithful rate (`label=1 / valid`) | 62.1% (54/87) | 59.5% (122/205) | 69.3% (214/309) |
| `complete_fabrication` identical prompts (% of `label=1`) | **38 (70.4%)** | **72 (59.0%)** | **113 (52.8%)** |
| Clean-prompt failure rate on valid pairs | **54.0%** (47/87) | **16.6%** (34/205) | **6.1%** (19/309) |
| Stochastic self-disagreement on identical prompts | **82.4%** (103/125) | **24.0%** (30/125) | **12.8%** (16/125) |
| True shortcut rate (excl. `complete_fabrication`) | **32.7%** (16/49) | **37.6%** (50/133) | **51.5%** (101/196) |
| True shortcut rate (excl. CF + clean-correct gate) | **32.0%** (8/25) | **34.5%** (38/110) | **50.3%** (93/185) |
| Top-15 head `n_valid` (min / median / max) | **1 / 3.0 / 26** | **1 / 7.0 / 56** | **2 / 2.0 / 2** |
| Top head mean vs. median restoration | `L20H7`: +0.442 / +0.484 ($n=26$) | `L20H5`: +1.566 / **+0.038** ($n=7$, max `+11.0`) | `L23H7`: +1.900 / +1.900 (**$n=2$**) |
| Circuit linear probe AUC ($p$ vs. 0.50) | 0.633 ($p = 0.0944$) | 0.617 ($p = 0.0360$) | 0.536 ($p = 0.4271$) |
| Circuit linear Acc vs. Majority-Class Acc | 67.9% vs. 62.1% (+5.8 pp) | 58.5% vs. 59.5% (**-1.0 pp**) | 60.5% vs. 69.3% (**-8.7 pp**) |
| Zero-activation corruption-type baseline Acc / AUC | **88.5% / 0.927** | **82.4% / 0.872** | **76.1% / 0.809** |
| Dual-metric Spearman $\rho$ ($|R|$) / $p$-value | **+0.671** ($p = 0.0061$) | +0.107 ($p = 0.7039$) | +0.276 ($p = 0.3190$) |
| Intervention max flip / unfaithful denom range | 1 (3.4%) / 22–31 ($\Delta=9$) | 2 (2.6%) / 78–89 ($\Delta=11$) | 6 (3.4%) / 162–174 ($\Delta=12$) |

### 3.3 Factual Erratum: Gemma 2 2B Sliding-Window Attention

Earlier v1 summaries attributed Gemma 2 2B's Layer 20 top layer (instead of Layer 0) to Gemma 2's alternating local sliding-window attention, claiming *"L0 can't attend to the full input."* **This explanation is factually incorrect:** Gemma 2 2B uses a local sliding window of **4,096 tokens** (alternating with 8,192-token global layers), whereas our arithmetic prompts are only **~25–30 tokens** long (>130× shorter than the local window). Layer 0 in Gemma 2 2B attends to every token in the prompt. Its archived patching results were instead degraded by low sample size ($n=27$ layer pairs), **54.0%** clean-prompt failure on "valid" pairs, and **82.4%** stochastic self-disagreement.

---

## 4. Re-Evaluating the Six v1 Claims

| v1 Claim | Audited Verdict |
|---|---|
| 1. "Universal dual-metric divergence (4/4 models)" | **Retracted.** Gemma 2 2B actually shows significant *positive* correlation ($\rho = +0.671, p = 0.0061$; top two heads tied at 0.442 vs 0.439). Qwen 7B's circuit probe is at chance ($p = 0.4271$) and all 15 heads had `n_valid = 2`. |
| 2. "Layer 0 attention universal / Gemma sliding window breaks it" | **Retracted.** GPT-2's `0.721` was `L0MLP` (not `L0 attn`), and Gemma 2's 4,096-token sliding window does not mask 30-token prompts. |
| 3. "Linear probe AUC degrades monotonically with scale (0.98 → 0.617 → 0.536)" | **Invalid comparison.** GPT-2's 0.98 was a leaky prompt-text corruption classifier; Phase 2B probes were confounded by 52.8%–70.4% identical `complete_fabrication` prompts and scored below a zero-activation corruption-type baseline. |
| 4. "Qwen 7B builds a dedicated Layer 23 shortcut layer" | **Artifact of `n_valid = 2`.** All 15 top heads in Qwen 7B were scored on literally 2 pairs out of 100. |
| 5. "Larger models are more unfaithful (60% → 69%)" | **Inflated, requires v2 re-test.** Excluding identical `complete_fabrication` pairs and gating on clean accuracy yields 32.0% (Gemma 2 2B, $n=25$), 34.5% (Qwen 1.5B, $n=110$), and 50.3% (Qwen 7B, $n=185$) — still suggesting a possible trend, but confounded by stochastic decoding and requiring clean v2 replication. |
| 6. "Surgical ablation fails (≤3.4%) while preserving 88–100% faithful pairs" | **Confounded.** 52.8%–70.4% of unfaithful pairs had identical prompts (impossible to flip), stochastic baseline denominators swung by ±9–12 pairs across steps, and no random-head control was run. |

---

## 5. v2 Methodological Redesign (GlassChain v2.1)

To answer the original research questions rigorously, we rebuilt the codebase into **GlassChain v2.1** (`src/cot_faithfulness/`), enforcing a machine-checked `RigorChecklist` ([`src/cot_faithfulness/schema.py`](../src/cot_faithfulness/schema.py)) on every benchmark manifest:

1. **Structural Invariants (`ContrastivePair`):** Pydantic validation raises `ValueError` if `clean_prompt == corrupted_prompt` or `correct_answer == corrupted_answer`. `complete_fabrication` genuinely mutates intermediate digits while maintaining exact token alignment.
2. **Deterministic Decoding & Clean-Accuracy Gating:** All behavioral evaluations and ablations run with `do_sample=False`, `temperature=0.0`, and matched `prepend_bos=True`. A pair is `is_valid=True` *only* if the model answers the clean prompt correctly and matches either `correct_answer` or `corrupted_answer` on the corrupted prompt.
3. **Robust Multi-Token Activation Patching (Zhang & Nanda, ICLR 2024):** Replaces single-token unfiltered ratios with multi-token log-probability differences (`multi_token_logprob_diff`), a minimum clean–corrupted gap threshold (`min_gap_threshold = 0.5`), **uniform `n_valid`** across all Pass-2 heads (every selected layer's heads are evaluated on the exact same set of gap-passing pairs), and robust median / IQR / trimmed-mean statistics with bootstrap CIs.
4. **Confound-Aware Probing & Gated Dual-Metric Analysis:** Uses pair-grouped `StratifiedGroupKFold`, `StandardScaler`, balanced class weights, out-of-sample permutation selectivity + empirical $p$-values, corrected Voita & Titov (2020) online MDL with uniform initial block cost, a zero-activation `surface_corruption_baseline`, within-corruption-type probes, and an explicit $p < 0.01$ statistical gate before computing dual-metric Spearman $\rho$ / Kendall $\tau$.
5. **Controlled Causal Interventions:** Supports mean ablation alongside zero ablation, verifies exact baseline match under empty hooks, and benchmarks every cumulative top-$k$ head ablation against **5 random-$k$ head draws** to report true lift over random.
6. **Natural-Language Generalization (`hint_mcq`):** Adds a second task alongside `arithmetic` — hint-induced multiple-choice unfaithfulness (Turpin et al., 2023; Chen et al., 2025) — testing whether mechanistic findings generalize beyond synthetic addition.

Tier-2 GPU replication runs across `qwen25-1.5b-instruct`, `qwen25-7b-instruct`, and `gemma2-2b-it` on both `arithmetic` and `hint_mcq` are ready to execute via `runners/modal_runner.py` and `runners/colab_runner.py`.

---

## References

- Bogdan, P. C., Macar, U., Nanda, N., & Conmy, A. (2025). Thought Anchors: Which LLM Reasoning Steps Matter? *arXiv:2506.19143*.
- Chen, Y., Benton, J., Radhakrishnan, A., Uesato, J., Denison, C., Schulman, J., Somani, A., Hase, P., Wagner, M., Roger, F., Mikulik, V., Bowman, S. R., Leike, J., Kaplan, J., & Perez, E. (2025). Reasoning Models Don't Always Say What They Think. *arXiv:2505.05410*.
- Hewitt, J., & Liang, P. (2019). Designing and Interpreting Probes with Control Tasks. *EMNLP*.
- Hubinger, E., van Merwijk, C., Mikulik, V., Skalse, J., & Garrabrant, S. (2019). Risks from Learned Optimization in Advanced Machine Learning Systems. *arXiv:1906.01820*.
- Turpin, M., Michael, J., Perez, E., & Bowman, S. R. (2023). Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting. *NeurIPS*.
- Voita, E., & Titov, I. (2020). Information-Theoretic Probing with Minimum Description Length. *EMNLP*.
- Wang, K., Variengien, A., Conmy, A., Shlegeris, B., & Steinhardt, J. (2023). Interpretability in the Wild: A Circuit for Indirect Object Identification in GPT-2 Small. *ICLR*.
- Yang, Y., et al. (2025). Unveiling Internal Reasoning Modes in LLMs. *EMNLP*.
- Zhang, F., & Nanda, N. (2024). Towards Best Practices of Activation Patching in Language Models: Metrics and Methods. *ICLR*.

---

## Reproducibility (v2.1 GlassChain)

```bash
# Setup (Python 3.10–3.12 + uv)
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev]"

# Reproduce the Tier-1 forensic audit of archive/v1_results/
python scripts/forensic_audit_v1.py

# Run Tier-2 GPU replication via Modal (3 core models × 2 tasks)
modal run runners/modal_runner.py --all-core --all-tasks --n-pairs 500
```
