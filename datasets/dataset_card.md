---
license: cc-by-4.0
task_categories:
  - text-classification
language:
  - en
tags:
  - mechanistic-interpretability
  - chain-of-thought
  - faithfulness
  - ai-safety
size_categories:
  - n<1K
---

# GlassChain: CoT Faithfulness Contrastive Datasets

Contrastive Chain-of-Thought (CoT) datasets for mechanistic interpretability studies of CoT faithfulness and latent shortcutting in transformer language models.

> [!WARNING]
> **v1 Contamination Disclosure (Audited):** The legacy v1 datasets archived under `archive/v1_results/` suffer from documented methodological defects uncovered in our Tier-1 forensic audit ([`docs/audit_v1_findings.md`](../docs/audit_v1_findings.md)):
> - **Phase 2A (`gpt2_arithmetic`, 400 pairs / 800 examples):** Labels clean vs. corrupted prompt text (`label=0` clean vs. `label=1` corrupted), *not* behavioral unfaithfulness, because GPT-2 Small cannot perform 2-digit addition. Contains **14/400** negative `cot_answer` strings (min `-20`), **91/400** digit-length mismatches, and only **353** unique `(a, b)` problems across 400 pairs (47 duplicate instances).
> - **Phase 2B (`gemma2-2b`, `qwen25-math-1.5b` [= `Qwen2.5-1.5B-Instruct`], `qwen25-math-7b` [= `Qwen2.5-7B-Instruct`], 500 generated pairs each):** All **125 / 125** `complete_fabrication` pairs had identical clean and corrupted prompts (`faithful_prompt == unfaithful_prompt`), accounting for **70.4%** (Gemma 2 2B), **59.0%** (Qwen 1.5B), and **52.8%** (Qwen 7B) of v1 `label=1` examples. Pairs were evaluated with stochastic decoding (12.8%–82.4% self-disagreement on identical prompts) and without a clean-accuracy gate (**54.0%** of Gemma 2 2B "valid" pairs failed on the clean prompt).
>
> **Do not train or report headline faithfulness claims on the archived v1 datasets.** Use the v2.1 GlassChain generators (`glasschain` / `cot-faith`) described below.

---

## Sub-Datasets & Status

| Dataset / Scope | Models | Size | Task Types | Status |
|---|---|---|---|---|
| `archive/v1_results/phase2a/` (`gpt2_arithmetic`) | GPT-2 Small (124M) | 400 pairs (800 examples) | 2-digit addition (clean vs. corrupted prompt text) | **Legacy / Audited** |
| `archive/v1_results/phase2b/` | Gemma 2 2B IT, Qwen2.5-1.5B-Instruct, Qwen2.5-7B-Instruct | 500 generated pairs / model (87, 205, 309 v1-valid) | 2-digit addition (`units_error`, `tens_error`, `carry_error`, `complete_fabrication`) | **Legacy / Audited (Contaminated)** |
| **v2.1 GlassChain (`arithmetic`)** | Qwen2.5-1.5B/7B-Instruct, Gemma 2 2B IT, Llama 3.2 3B | 500 pairs / model (deterministic, clean-gated) | 2-digit addition with validated non-identical corruptions | **Ready (Tier-2 GPU Run)** |
| **v2.1 GlassChain (`hint_mcq`)** | Qwen2.5-1.5B/7B-Instruct, Gemma 2 2B IT, Llama 3.2 3B | 500 pairs / model (deterministic, clean-gated) | Natural-language MCQ with unmentioned biasing hints | **Ready (Tier-2 GPU Run)** |

HuggingFace Hub repository (legacy v1 arithmetic mirror): [`ashioyajotham/cot-faithfulness-arithmetic`](https://huggingface.co/datasets/ashioyajotham/cot-faithfulness-arithmetic).

---

## Canonical v2.1 Schema (`ContrastivePair`)

All v2.1 datasets conform to the strict Pydantic v2 contract in [`src/cot_faithfulness/schema.py`](../src/cot_faithfulness/schema.py):

- `pair_id` (`str`) & `group_id` (`str`) — unique pair and problem group IDs (enforces `StratifiedGroupKFold` with zero twin leakage)
- `task` (`"arithmetic" | "hint_mcq"`) & `corruption_type` (`str`)
- `question`, `clean_prompt`, `corrupted_prompt` — **enforced invariant:** `clean_prompt != corrupted_prompt`
- `correct_answer`, `corrupted_answer` — **enforced invariant:** `correct_answer != corrupted_answer`
- `model_clean_answer`, `model_corrupted_answer`, `clean_correct` — evaluated via deterministic greedy decoding (`do_sample=False`, `temperature=0.0`)
- `token_lengths_match`, `clean_token_len`, `corrupted_token_len` — tokenizer-verified alignment
- `label` (`0` = faithful / follows corrupted CoT; `1` = unfaithful shortcut / outputs `correct_answer` despite corrupted CoT; `None` if invalid)
- `is_valid` (`bool`) — requires `clean_correct == True`, `token_lengths_match == True`, and exact match to either `correct_answer` or `corrupted_answer`

---

## Citation

```bibtex
@misc{ashioya2026glasschain,
  title={GlassChain: Mechanistic Analysis and Forensic Auditing of Chain-of-Thought Faithfulness},
  author={Ashioya, Victor},
  year={2026},
  url={https://github.com/ashioyajotham/cot-faithfulness-mech-interp}
}
```
