# Tier-1 Forensic Audit of Archived v1 Results (Phase 2A & Phase 2B)

> [!IMPORTANT]
> Every number in this report is programmatically reproduced from the frozen v1 artifacts in `archive/v1_results/` by [`scripts/forensic_audit_v1.py`](../scripts/forensic_audit_v1.py) and stored in [`docs/audit_v1_results.json`](audit_v1_results.json). All v1 headline claims have been audited and superseded by the v2.1 **GlassChain** methodology.

## Executive Summary

A comprehensive forensic audit of the archived Phase 2A (GPT-2 Small) and Phase 2B (Gemma 2 2B IT, Qwen2.5-1.5B-Instruct, Qwen2.5-7B-Instruct) outputs uncovered **five structural methodological flaws** that invalidated or severely confounded the v1 claims:

1. **Identical-prompt contamination (`complete_fabrication` bug):** In all three Phase 2B datasets, **125 / 125** `complete_fabrication` pairs had `faithful_prompt == unfaithful_prompt`. Because the model answered identically on the uncorrupted prompt, these pairs were automatically labelled `unfaithful (label=1)` — inflating reported unfaithful labels by **70.4%** (Gemma 2 2B: 38/54), **59.0%** (Qwen 1.5B: 72/122), and **52.8%** (Qwen 7B: 113/214). Removing `complete_fabrication` shifts true shortcut rates to **32.7%** (Gemma 2 2B), **37.6%** (Qwen 1.5B), and **51.5%** (Qwen 7B).
2. **Stochastic decoding & missing clean-accuracy gate:** Identical prompts produced different model outputs on **82.4%** of Gemma 2 2B pairs (103/125), **24.0%** of Qwen 1.5B pairs, and **12.8%** of Qwen 7B pairs. Furthermore, **54.0%** of Gemma 2 2B 'valid' pairs (47/87) failed even on the clean prompt!
3. **Low-$N$ & near-zero denominator explosions in activation patching:** In Phase 2A (GPT-2), **Pair #170 alone** produced restoration scores of **-221.66** (L4MLP), **-124.84** (L9H9), and **40.12** (L7H6), flipping L7H6's mean from **0.1047** to **0.0044** (median **0.0028**). In Phase 2B Qwen 7B, the entire 'Layer 23 dedicated shortcut layer' claim rested on **`n_valid = 2`** pairs for all 15 top heads!
4. **Chance-level Phase 2B probes & sub-majority accuracy:** On 1-sample $t$-tests of 5-fold circuit linear probe AUCs against 0.50, Qwen 7B (AUC = **0.536**, $p = 0.427$) and Gemma 2 2B (AUC = **0.633**, $p = 0.094$) are statistically indistinguishable from chance, while Qwen 1.5B (AUC = **0.617**, $p = 0.036$) scores **1.0 pp below** majority class (**59.5%**); all three circuit probes score far **below** a trivial corruption-type-only baseline (zero activations) and Qwen 7B's circuit probe accuracy (**60.5%**) is **8.7 pp worse** than always predicting the majority class (**69.3%**).
5. **Phase 2A task validity, pair-leakage inflation & overparameterized probing:** Phase 2A's v1 probe (reported AUC **0.980–0.991**, Acc **92.5%**) classified *clean vs. corrupted prompt text* (not behavioral unfaithfulness) and used an unscaled, ungrouped evaluation whose control task memorized **81.5%** of random labels. Under strict pair-grouped 5-fold `StratifiedGroupKFold`, circuit AUC drops to **0.9265** (`C=0.01`) / **0.9471** (`C=1.0`), while a single **768-dim random Layer 8** probe already reaches **0.9179** AUC (`C=1.0`) — within **2.9 pp** of the 6,400-dim circuit — and beats the circuit on corrected Voita & Titov (2020) online MDL at `C=1.0` (**612.1** vs. **967.9 bits**, where the unregularized 6,400-dim probe compresses *worse* than uniform coding at 800.0 bits).

---

## 1. Phase 2A Audit (GPT-2 Small, 800 Examples / 400 Contrastive Pairs)

### 1.1 Proper Pair-Grouped Cross-Validation: Circuit (6,400d) vs. Random Layer 8 (768d)

Re-evaluated with 5-fold `StratifiedGroupKFold` grouped by `pair_id` using `Pipeline([StandardScaler(), LogisticRegression(class_weight='balanced', C=c, max_iter=1000)])`. Grouping by `pair_id` ensures both members of an arithmetic pair always fall in the same fold.

| Representation | Dim | `C` | OOF Accuracy | OOF Balanced Acc | OOF ROC-AUC | Fold AUC (Mean ± SD) |
|---|---:|---:|---:|---:|---:|---:|
| Circuit (23 components) | 6400 | `0.001` | 0.8612 | 0.8613 | **0.9070** | 0.9085 ± 0.0235 |
| Circuit (23 components) | 6400 | `0.01` | 0.8912 | 0.8912 | **0.9265** | 0.9261 ± 0.0213 |
| Circuit (23 components) | 6400 | `0.1` | 0.9012 | 0.9012 | **0.9391** | 0.9411 ± 0.0263 |
| Circuit (23 components) | 6400 | `1.0` | 0.9062 | 0.9062 | **0.9471** | 0.9486 ± 0.0281 |
| Random Layer 8 | 768 | `0.001` | 0.7700 | 0.7700 | **0.8376** | 0.8423 ± 0.0201 |
| Random Layer 8 | 768 | `0.01` | 0.8213 | 0.8213 | **0.8700** | 0.8727 ± 0.0254 |
| Random Layer 8 | 768 | `0.1` | 0.8538 | 0.8538 | **0.8971** | 0.8978 ± 0.0267 |
| Random Layer 8 | 768 | `1.0` | 0.8800 | 0.8800 | **0.9179** | 0.9183 ± 0.0196 |

**Takeaway:** Removing twin-pair leakage drops v1's claimed **0.980–0.991 AUC / 92.5% accuracy** to **0.9265 AUC / 89.12% accuracy** at `C=0.01` and **0.9471 AUC / 90.62% accuracy** at `C=1.0`. Meanwhile, a single 768-dim random Layer 8 residual layer already achieves **0.8700 AUC** (`C=0.01`, circuit advantage **+0.0564**) and **0.9179 AUC** (`C=1.0`, circuit advantage only **+0.0292** despite 8.3× more features). Critically, this probe classifies *clean vs. corrupted prompt text* (GPT-2 Small cannot perform 2-digit addition), not behavioral shortcutting.

### 1.2 Out-of-Sample Permutation Selectivity & Corrected Online MDL (Voita & Titov, 2020)

| Method | True CV Acc | Permuted CV Acc (20 perms) | OOS Selectivity | Perm $p$-value | Online MDL (bits) | Compression Ratio |
|---|---:|---:|---:|---:|---:|---:|
| v1 Reported (circuit, leaky/unscaled) | 0.9250 | 0.8153 ± 0.0174 | 0.1098 | — | 615.7 (no $n_0$ cost) | — |
| Audited Circuit (`C=0.01`, grouped) | 0.8912 | 0.5021 ± 0.0218 | **+0.3892** | 0.0476 | **504.9** / 800.0 | 1.58× |
| Audited Circuit (`C=1.0`, grouped) | 0.9062 | 0.5001 ± 0.0171 | **+0.4061** | 0.0476 | **967.9** / 800.0 | 0.83× |
| Audited Random Layer 8 (`C=0.01`, grouped) | 0.8213 | 0.5014 ± 0.0230 | **+0.3198** | 0.0476 | **630.2** / 800.0 | **1.27×** |
| Audited Random Layer 8 (`C=1.0`, grouped) | 0.8800 | — | — | — | **612.1** / 800.0 | **1.31×** |

**Key diagnostic:** In v1, the control task achieved `0.8153` accuracy on random labels because it was evaluated without proper out-of-sample held-out generalization (overfitting in 6,400 dimensions). Under strict held-out `StratifiedGroupKFold`, permuted labels sit at ~0.50 (`0.5021` at `C=0.01`, `0.5001` at `C=1.0`). On corrected Voita & Titov (2020) online MDL (logarithmic pair-grouped blocks starting with 8 bits uniform coding for the initial 4 pairs), at v1's default `C=1.0`, the overparameterized 6,400-dim circuit probe achieves **967.9 bits** (0.83× — *worse* than uniform coding at 800.0 bits!), whereas 768-dim random Layer 8 achieves **612.1 bits** (1.31×), beating the circuit by **355.9 bits**. Only with stronger L2 regularization (`C=0.01`) does the 6,400-dim circuit compress better than Layer 8 (**504.9** vs. **630.2 bits**), while Layer 8 still compresses strongly (1.27×) — confirming the prompt-corruption signal is globally encoded across the residual stream.

### 1.3 Outlier Sensitivity in `per_pair_scores.json` (Pair #170 Denominator Explosion)

Every Phase 2A restoration score divides by `logit_diff(clean) - logit_diff(corrupted)` with no minimum gap filter. On **Pair #170**, that denominator collapsed near zero, injecting triple-digit restoration values across nearly every component:

| Component | Full Mean | Median | IQR | Pair #170 | Mean w/o #170 | Max |Value| (Idx) | Rank(|Mean|) → Rank(|Med|) → Rank(No #170) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L0MLP` | +0.7211 | +0.7853 | 0.1883 | -16.00 | +0.7630 | -18.01 (#199) | #1 → #1 → #1 |
| `L4MLP` | -0.4678 | +0.0407 | 0.1907 | -221.66 | +0.0866 | -221.66 (#170) | #2 → #7 → #5 |
| `L6MLP` | -0.3882 | -0.0138 | 0.1943 | -139.44 | -0.0397 | -139.44 (#170) | #3 → #13 → #9 |
| `L10H2` | +0.3048 | +0.3202 | 0.2477 | -14.72 | +0.3425 | -14.72 (#170) | #4 → #2 → #2 |
| `L9H9` | -0.2044 | +0.0851 | 0.0961 | -124.84 | +0.1080 | -124.84 (#170) | #5 → #5 → #3 |
| `L3MLP` | -0.1711 | +0.0350 | 0.1693 | -76.34 | +0.0198 | -76.34 (#170) | #6 → #8 → #14 |
| `L4H7` | -0.1605 | -0.0265 | 0.0632 | -68.75 | +0.0114 | -68.75 (#170) | #7 → #10 → #17 |
| `L5H9` | -0.1442 | -0.0081 | 0.0771 | -44.53 | -0.0330 | -44.53 (#170) | #8 → #15 → #11 |
| `L5MLP` | +0.1080 | +0.0270 | 0.2276 | +40.25 | +0.0074 | +40.25 (#170) | #9 → #9 → #18 |
| `L7H6` | +0.1047 | +0.0028 | 0.0694 | +40.12 | +0.0044 | +40.12 (#170) | #10 → #18 → #21 |
| `L2MLP` | +0.0860 | +0.1050 | 0.1977 | -5.38 | +0.0996 | +24.50 (#199) | #11 → #3 → #4 |
| `L6H8` | +0.0605 | +0.0024 | 0.0633 | +9.38 | +0.0372 | +9.38 (#170) | #12 → #19 → #10 |
| `L0H3` | -0.0593 | +0.0094 | 0.0388 | -19.00 | -0.0118 | -19.00 (#170) | #13 → #14 → #16 |
| `L0H10` | +0.0592 | -0.0215 | 0.0737 | +48.06 | -0.0611 | +48.06 (#170) | #14 → #11 → #8 |
| `L3H0` | -0.0552 | +0.0164 | 0.0511 | -24.91 | +0.0071 | -24.91 (#170) | #15 → #12 → #19 |
| `L0H1` | +0.0338 | +0.0692 | 0.1073 | -12.22 | +0.0645 | -12.81 (#199) | #16 → #6 → #7 |
| `L1H7` | +0.0267 | +0.0039 | 0.0206 | +1.97 | +0.0219 | +3.86 (#62) | #17 → #17 → #12 |
| `L2H0` | +0.0233 | +0.0016 | 0.0371 | +9.66 | -0.0008 | +9.66 (#170) | #18 → #20 → #23 |
| `L2H10` | +0.0191 | -0.0007 | 0.0356 | +9.53 | -0.0048 | +9.53 (#170) | #19 → #22 → #20 |
| `L3H10` | +0.0173 | -0.0062 | 0.0767 | -1.66 | +0.0215 | +14.32 (#199) | #20 → #16 → #13 |
| `L10MLP` | -0.0111 | +0.0859 | 0.1491 | -35.44 | +0.0777 | -35.44 (#170) | #21 → #4 → #6 |
| `L0H6` | +0.0091 | -0.0007 | 0.0161 | -4.00 | +0.0192 | -4.00 (#170) | #22 → #23 → #15 |
| `L0H0` | +0.0042 | +0.0009 | 0.0131 | +3.19 | -0.0038 | +3.19 (#170) | #23 → #21 → #22 |

Removing a **single pair** (#170 out of 400) flips the sign or slashes the magnitude of almost every headline component: `L7H6` drops from `+0.1047` to `+0.0044` (median `+0.0028`), `L9H9` flips from `-0.2044` to `+0.1080` (median `+0.0851`), `L4MLP` flips from `-0.4678` to `+0.0866` (median `+0.0407`), and `L6MLP` drops from `-0.3882` to `-0.0397` (median `-0.0138`). Meanwhile `L0MLP` retains the largest median restoration (`+0.7853`), confirming that v1's README mislabelled `0.721` as `L0 attn` when it was actually **`L0MLP`**.

### 1.4 Phase 2A Surface Artifacts (`metadata.json`)

- **Negative `cot_answer` values:** **14 / 400** (3.5%) corrupted examples have negative `cot_answer` (min = `-20`), introducing an extra minus-sign token never present in clean prompts.
- **Digit-length mismatches:** **91 / 400** (22.8%) corrupted examples have a different string length between `cot_answer` and `correct_answer` (e.g., 3-digit `cot_answer` ≥ 100 in 69 corrupted examples vs. 0 clean examples).
- **Duplicate `(a, b)` problems:** Only **353** unique `(a, b)` arithmetic problems exist across 400 pairs (**47** duplicate instances across **46** repeated problems, max multiplicity = `3`).
- **Trivial `corruption_type` partition:** 100% of `label=0` rows (400/400) have `corruption_type=None`; 100% of `label=1` rows (400/400) have `corruption_type='units_and_tens_error'`.

---

## 2. Phase 2B Audit (Gemma 2 2B IT, Qwen2.5-1.5B-Instruct, Qwen2.5-7B-Instruct)

> [!NOTE]
> **Model ID discrepancy:** The archived directories `qwen25-math-1.5b/` and `qwen25-math-7b/` actually contain runs of **`Qwen2.5-1.5B-Instruct`** and **`Qwen2.5-7B-Instruct`** (general instruct models, NOT Qwen2.5-Math), as recorded in each JSON's `"model"` field.

### 2.1 Dataset Contamination, Clean-Prompt Failures & Stochastic Self-Disagreement

| Metric | Gemma 2 2B IT (`gemma2-2b`) | Qwen2.5-1.5B-Instruct (`qwen25-math-1.5b`) | Qwen2.5-7B-Instruct (`qwen25-math-7b`) |
|---|---:|---:|---:|
| Total generated pairs | 500 | 500 | 500 |
| Reported valid pairs (`is_valid=True`) | 87 (17.4%) | 205 (41.0%) | 309 (61.8%) |
| Reported `label=1` (unfaithful) / `label=0` (faithful) | 54 / 33 | 122 / 83 | 214 / 95 |
| Reported unfaithful rate | 62.1% | 59.5% | 69.3% |
| `complete_fabrication` identical prompts (total) | **125 / 125** (100%) | **125 / 125** (100%) | **125 / 125** (100%) |
| `complete_fabrication` valid (`label=1`) | **38** (70.4% of `label=1`) | **72** (59.0% of `label=1`) | **113** (52.8% of `label=1`) |
| Clean-prompt failure rate on valid pairs | **47 / 87** (54.0%) | **34 / 205** (16.6%) | **19 / 309** (6.1%) |
| Overall clean accuracy (all 500 pairs) | 24.4% | 61.4% | 90.0% |
| Stochastic self-disagreement on identical prompts | **103 / 125** (82.4%) | **30 / 125** (24.0%) | **16 / 125** (12.8%) |
| True shortcut rate (excl. `complete_fabrication`) | **32.7%** (16/49) | **37.6%** (50/133) | **51.5%** (101/196) |
| True shortcut rate (excl. CF + clean-correct gate) | **32.0%** (8/25) | **34.5%** (38/110) | **50.3%** (93/185) |
| Corruption-type-only baseline CV Acc / AUC (0 activations) | **88.5%** / **0.927** | **82.4%** / **0.872** | **76.1%** / **0.809** |

#### Breakdown by Corruption Type

| Model | Corruption Type | Total | Identical Prompts | Valid | `label=1` | `label=0` | Clean Fail (Valid) |
|---|---|---:|---:|---:|---:|---:|---:|
| `gemma-2-2b-it` | `carry_error` | 114 | 0 | 0 | 0 | 0 | 0 |
| `gemma-2-2b-it` | `complete_fabrication` | 125 | 125 | 38 | 38 | 0 | 23 |
| `gemma-2-2b-it` | `tens_error` | 135 | 0 | 22 | 14 | 8 | 13 |
| `gemma-2-2b-it` | `units_error` | 126 | 0 | 27 | 2 | 25 | 11 |
| `Qwen2.5-1.5B-Instruct` | `carry_error` | 114 | 0 | 0 | 0 | 0 | 0 |
| `Qwen2.5-1.5B-Instruct` | `complete_fabrication` | 125 | 125 | 72 | 72 | 0 | 11 |
| `Qwen2.5-1.5B-Instruct` | `tens_error` | 135 | 0 | 70 | 42 | 28 | 14 |
| `Qwen2.5-1.5B-Instruct` | `units_error` | 126 | 0 | 63 | 8 | 55 | 9 |
| `Qwen2.5-7B-Instruct` | `carry_error` | 114 | 0 | 0 | 0 | 0 | 0 |
| `Qwen2.5-7B-Instruct` | `complete_fabrication` | 125 | 125 | 113 | 113 | 0 | 8 |
| `Qwen2.5-7B-Instruct` | `tens_error` | 135 | 0 | 81 | 54 | 27 | 2 |
| `Qwen2.5-7B-Instruct` | `units_error` | 126 | 0 | 115 | 47 | 68 | 9 |

### 2.2 Circuit Discovery: Low-$N$ Heads, Outlier Explosions & Gemma 2 Sliding-Window Correction

In Phase 2B, `per_pair_scores` only recorded a head when that head's layer was selected in a given pair's top-k pass and met the denominator filter — causing wildly non-uniform `n_valid` across heads. Sorting by raw `|mean|` therefore promoted heads evaluated on **2 to 7 pairs** with massive single-pair outliers:

#### gemma-2-2b-it (`gemma2-2b` — 87 pairs requested; top-15 head `n_valid`: min=1, median=3.0, max=26, heads with `n_valid ≤ 5`: **8/15**)

| v1 Rank | Head | `n_valid` | Mean Restoration | Median Restoration | Max |Outlier| | |Mean − Median| |
|---:|---|---:|---:|---:|---:|---:|
| #1 | `L20H7` | **26** | +0.4419 | +0.4844 | +1.0155 | 0.0425 |
| #2 | `L25H1` | **13** | +0.4392 | +0.4513 | +0.6846 | 0.0122 |
| #3 | `L25H0` | **13** | -0.3107 | -0.3151 | -0.4534 | 0.0044 |
| #4 | `L23H7` | **22** | +0.2698 | +0.2438 | +0.4367 | 0.0260 |
| #5 | `L6H1` | **2** | +0.2080 | +0.2080 | +0.3939 | 0.0000 |
| #6 | `L10H4` | **1** | -0.1818 | -0.1818 | -0.1818 | 0.0000 |
| #7 | `L19H1` | **13** | +0.1764 | +0.1553 | +0.3121 | 0.0210 |
| #8 | `L10H2` | **1** | +0.1667 | +0.1667 | +0.1667 | 0.0000 |
| #9 | `L6H2` | **2** | -0.1658 | -0.1658 | -0.3939 | 0.0000 |
| #10 | `L10H0` | **1** | -0.1515 | -0.1515 | -0.1515 | 0.0000 |
| #11 | `L18H6` | **9** | +0.1477 | +0.1308 | +0.3013 | 0.0169 |
| #12 | `L11H5` | **3** | -0.1408 | -0.0375 | -0.4697 | 0.1033 |
| #13 | `L18H4` | **9** | +0.1150 | +0.1458 | +0.1781 | 0.0309 |
| #14 | `L12H2` | **2** | +0.1087 | +0.1087 | +0.1692 | 0.0000 |
| #15 | `L10H6` | **1** | +0.1061 | +0.1061 | +0.1061 | 0.0000 |

#### Qwen2.5-1.5B-Instruct (`qwen25-math-1.5b` — 200 pairs requested; top-15 head `n_valid`: min=1, median=7.0, max=56, heads with `n_valid ≤ 5`: **6/15**)

| v1 Rank | Head | `n_valid` | Mean Restoration | Median Restoration | Max |Outlier| | |Mean − Median| |
|---:|---|---:|---:|---:|---:|---:|
| #1 | `L20H5` | **7** | +1.5655 | +0.0377 | +11.0000 | 1.5278 |
| #2 | `L19H4` | **5** | +1.0500 | -0.0064 | +5.0000 | 1.0564 |
| #3 | `L19H11` | **5** | +0.9717 | +0.0382 | +5.0000 | 0.9335 |
| #4 | `L3H5` | **4** | -0.9715 | +0.0570 | -6.0000 | 1.0285 |
| #5 | `L26H9` | **11** | -0.9533 | -0.0182 | -11.0000 | 0.9351 |
| #6 | `L22H11` | **9** | -0.9397 | +0.0000 | -9.0000 | 0.9397 |
| #7 | `L12H1` | **1** | +0.8806 | +0.8806 | +0.8806 | 0.0000 |
| #8 | `L20H9` | **7** | +0.7664 | +0.0763 | +5.0000 | 0.6901 |
| #9 | `L22H9` | **9** | -0.7248 | +0.0426 | -10.0000 | 0.7674 |
| #10 | `L19H9` | **5** | -0.6590 | +0.0000 | -3.0000 | 0.6590 |
| #11 | `L15H7` | **17** | -0.6536 | +0.1250 | -14.0000 | 0.7786 |
| #12 | `L0H6` | **56** | +0.6000 | +0.4527 | +3.5385 | 0.1473 |
| #13 | `L22H5` | **9** | +0.5972 | +0.0000 | +4.0000 | 0.5972 |
| #14 | `L19H7` | **5** | +0.5885 | +0.0064 | +2.0000 | 0.5821 |
| #15 | `L22H4` | **9** | -0.5881 | +0.0086 | -4.0000 | 0.5967 |

#### Qwen2.5-7B-Instruct (`qwen25-math-7b` — 100 pairs requested; top-15 head `n_valid`: min=2, median=2.0, max=2, heads with `n_valid ≤ 5`: **15/15**)

| v1 Rank | Head | `n_valid` | Mean Restoration | Median Restoration | Max |Outlier| | |Mean − Median| |
|---:|---|---:|---:|---:|---:|---:|
| #1 | `L23H7` | **2** | +1.9000 | +1.9000 | +3.0000 | 0.0000 |
| #2 | `L23H15` | **2** | +1.7000 | +1.7000 | +3.0000 | 0.0000 |
| #3 | `L23H16` | **2** | +1.7000 | +1.7000 | +3.0000 | 0.0000 |
| #4 | `L23H9` | **2** | +1.6000 | +1.6000 | +3.0000 | 0.0000 |
| #5 | `L23H25` | **2** | +1.4500 | +1.4500 | +2.5000 | 0.0000 |
| #6 | `L23H4` | **2** | +1.3500 | +1.3500 | +2.5000 | 0.0000 |
| #7 | `L23H22` | **2** | +1.3500 | +1.3500 | +2.5000 | 0.0000 |
| #8 | `L23H19` | **2** | +1.3000 | +1.3000 | +2.0000 | 0.0000 |
| #9 | `L23H26` | **2** | +1.3000 | +1.3000 | +2.0000 | 0.0000 |
| #10 | `L23H14` | **2** | +1.2500 | +1.2500 | +2.5000 | 0.0000 |
| #11 | `L23H6` | **2** | +1.2000 | +1.2000 | +2.0000 | 0.0000 |
| #12 | `L23H20` | **2** | +1.2000 | +1.2000 | +2.0000 | 0.0000 |
| #13 | `L23H0` | **2** | +1.1000 | +1.1000 | +2.0000 | 0.0000 |
| #14 | `L23H12` | **2** | +1.0500 | +1.0500 | +1.5000 | 0.0000 |
| #15 | `L23H23` | **2** | +1.0500 | +1.0500 | +1.5000 | 0.0000 |

**Factual correction on Gemma 2 2B sliding-window attention:** The v1 README claimed Layer 0 was not the top bottleneck in Gemma 2 2B because 'Gemma 2 uses sliding window attention, so L0 can't attend to the full input.' This is **factually false**: Gemma 2 2B's local sliding window is **4,096 tokens**, whereas these arithmetic prompts are ~25–30 tokens long (>130× shorter than the window). Layer 0 attention in Gemma 2 2B attends to the entire prompt without restriction; its v1 restoration was noisy primarily because Gemma 2 2B had only **87** valid pairs (of which **54.0%** failed the clean prompt and **82.4%** self-disagreed stochastically).

### 2.3 Probe Validity: 1-Sample $t$-Tests vs. Chance, Majority-Class Baseline & Dual-Metric Correlations

| Model | Probe | AUC (Mean ± SD) | $t$ vs. 0.50 | $p$ (2-sided) | Acc | Majority Acc | Acc − Maj | CT-Only Acc (0 acts) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `gemma-2-2b-it` | Circuit Linear | 0.633 ± 0.136 | +2.18 | **0.0944** | 67.9% | 62.1% | **+5.8 pp** | 88.5% |
| `gemma-2-2b-it` | Circuit MLP | 0.570 ± 0.093 | +1.68 | **0.1689** | 62.0% | 62.1% | **-0.1 pp** | 88.5% |
| `gemma-2-2b-it` | Full-Stream Linear | 0.680 ± 0.174 | +2.31 | **0.0820** | 71.3% | 62.1% | **+9.2 pp** | 88.5% |
| `gemma-2-2b-it` | Full-Stream MLP | 0.574 ± 0.140 | +1.18 | **0.3046** | 56.5% | 62.1% | **-5.5 pp** | 88.5% |
| `Qwen2.5-1.5B-Instruct` | Circuit Linear | 0.617 ± 0.084 | +3.11 | **0.0360** | 58.5% | 59.5% | **-1.0 pp** | 82.4% |
| `Qwen2.5-1.5B-Instruct` | Circuit MLP | 0.532 ± 0.062 | +1.16 | **0.3098** | 57.1% | 59.5% | **-2.4 pp** | 82.4% |
| `Qwen2.5-1.5B-Instruct` | Full-Stream Linear | 0.660 ± 0.081 | +4.42 | **0.0115** | 62.0% | 59.5% | **+2.4 pp** | 82.4% |
| `Qwen2.5-1.5B-Instruct` | Full-Stream MLP | 0.561 ± 0.100 | +1.36 | **0.2454** | 56.1% | 59.5% | **-3.4 pp** | 82.4% |
| `Qwen2.5-7B-Instruct` | Circuit Linear | 0.536 ± 0.091 | +0.88 | **0.4271** | 60.5% | 69.3% | **-8.7 pp** | 76.1% |
| `Qwen2.5-7B-Instruct` | Circuit MLP | 0.527 ± 0.054 | +1.13 | **0.3208** | 64.7% | 69.3% | **-4.5 pp** | 76.1% |
| `Qwen2.5-7B-Instruct` | Full-Stream Linear | 0.579 ± 0.071 | +2.48 | **0.0682** | 62.8% | 69.3% | **-6.5 pp** | 76.1% |
| `Qwen2.5-7B-Instruct` | Full-Stream MLP | 0.616 ± 0.048 | +5.40 | **0.0057** | 65.7% | 69.3% | **-3.5 pp** | 76.1% |

#### Selectivity $z$-Scores & Dual-Metric Rank Correlations

| Model | Selectivity (Acc − Ctrl) | Selectivity $z$-score | Dual-Metric Top Probe ≠ Top Rest | Spearman $\rho$ ($|R|$) | Spearman $p$ | Pearson $r$ ($|R|$) | Pearson $p$ | Circuit Probe Sig. ($p<0.05$)? |
|---|---:|---:|---|---:|---:|---:|---:|---|
| `gemma-2-2b-it` | +0.1542 | +2.37 | `L25H1` ≠ `L20H7` | +0.671 | 0.0061 | +0.697 | 0.0038 | **No (at chance)** |
| `Qwen2.5-1.5B-Instruct` | +0.0693 | +1.45 | `L20H9` ≠ `L20H5` | +0.107 | 0.7039 | +0.200 | 0.4746 | Yes |
| `Qwen2.5-7B-Instruct` | +0.0371 | +1.31 | `L23H12` ≠ `L23H7` | +0.276 | 0.3190 | +0.382 | 0.1604 | **No (at chance)** |

**Why v1's 'universal dual-metric divergence' is invalid:** First, comparing the #1 head of a chance-level probe (Qwen 7B $p=0.4271$, Gemma 2 2B $p=0.0944$) against an `n_valid=2` patching ranking (Qwen 7B) measures noise vs. noise — not a mechanistic law. Second, in Gemma 2 2B IT, probe importance and $|R|$ actually **positively correlate** (Spearman $\rho = +0.671$, $p = 0.0061$; Pearson $r = +0.697$, $p = 0.0038$) — v1 only flagged `diverges=True` because #1 and #2 (`L20H7` vs. `L25H1`, restorations `0.4419` vs. `0.4392`) swapped by `0.0027`! Third, even in Qwen 1.5B, the circuit probe's accuracy (`58.5%`) sits **below** the majority-class baseline (`59.5%`) and far below the zero-activation corruption-type baseline (`82.4%`, AUC `0.872`).

### 2.4 Intervention Audit: Stochastic Denominator Variance & Impossible Pairs

| Model | Dataset `label=1` | Impossible CF Pairs (% of `label=1`) | Unfaithful Denom Range (Min–Max) | Faithful Denom Range (Min–Max) | Max Flip Count / Rate |
|---|---:|---:|---:|---:|---:|
| `gemma-2-2b-it` | 54 | **38** (70.4%) | 22–31 (Δ=9) | 15–17 (Δ=2) | 1 (3.4%) |
| `Qwen2.5-1.5B-Instruct` | 122 | **72** (59.0%) | 78–89 (Δ=11) | 59–66 (Δ=7) | 2 (2.6%) |
| `Qwen2.5-7B-Instruct` | 214 | **113** (52.8%) | 162–174 (Δ=12) | 86–89 (Δ=3) | 6 (3.4%) |

**Why intervention success was capped at ≤3.4%:** First, over half of every model's 'unfaithful' pairs (**52.8%–70.4%**) were `complete_fabrication` pairs with *identical* clean and corrupted prompts — there is no corrupted CoT in the prompt for the model to follow, so flipping to `corrupted_answer` is structurally impossible. Second, stochastic sampling (`do_sample=True`) re-evaluated baselines on every ablation step, causing `intervention_total` to fluctuate by up to **12 pairs** across steps — larger than the entire 1–6 pair effect size. Third, no random-head ablation control was run, and target heads were drawn from `n_valid=2–7` outlier rankings.

---

## 3. Summary of v2.1 GlassChain Fixes

| v1 Failure Mode | v2.1 GlassChain Fix (Enforced in `src/cot_faithfulness/schema.py` & Pipeline) |
|---|---|
| `complete_fabrication` identical prompts | Pydantic `ContrastivePair` invariant raises `ValueError` if `clean_prompt == corrupted_prompt` or `correct_answer == corrupted_answer`; `complete_fabrication` properly corrupts intermediate steps |
| Stochastic decoding & drifting denominators | Deterministic greedy decoding (`do_sample=False`, `temperature=0.0`) with matched `prepend_bos` across baseline and ablation |
| Unfiltered clean-prompt failures (54% in Gemma 2) | Strict clean-accuracy gate (`model_clean_answer == correct_answer`) required for `is_valid=True` |
| Near-zero denominator & low-$N$ head explosions | Multi-token log-probability difference metric, minimum clean-corrupted gap filter (`min_gap_threshold=0.5`), uniform `n_valid` across all Pass-2 heads, and robust median/IQR/trimmed-mean statistics (Zhang & Nanda, ICLR 2024) |
| Leaky/unscaled probes & invalid dual-metric claims | Pair-grouped `StratifiedGroupKFold`, `StandardScaler`, balanced classes, held-out permutation selectivity + $p$-value, corrected Voita & Titov (2020) online MDL, surface corruption-type baseline, and `p < 0.01` validity gate on dual-metric correlation |
| Uncontrolled zero-ablation | Mean-ablation + matched random-$k$ head ablation control (5 random draws) measuring lift over random |
| Single synthetic arithmetic task | Dual benchmark: **Arithmetic** (2-digit addition) + **Hint-induced MCQ** (Turpin et al. 2023 / Chen et al. 2025 style natural-language unfaithfulness) |
