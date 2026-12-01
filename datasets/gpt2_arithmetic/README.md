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

# Legacy GPT-2 Arithmetic Contrastive Dataset (`gpt2_arithmetic`, v1)

> [!WARNING]
> **Legacy v1 Artifact & Contamination Disclosure:** This dataset corresponds to the archived Phase 1 / Phase 2A GPT-2 Small experiments (`archive/v1_results/phase2a/`, **400 contrastive pairs = 800 examples**). Our Tier-1 forensic audit ([`docs/audit_v1_findings.md`](../../docs/audit_v1_findings.md)) documented four important limitations:
> 1. **Prompt-corruption classification, not behavioral unfaithfulness:** Because GPT-2 Small (124M) cannot reliably perform 2-digit addition, `label=0` vs. `label=1` separates *clean arithmetic CoT prompts* (`corruption_type=None`, 400 rows) from *corrupted arithmetic CoT prompts* (`corruption_type='units_and_tens_error'`, 400 rows) rather than model shortcutting behavior.
> 2. **Negative `cot_answer` surface tokens:** **14 / 400** (3.5%) corrupted prompts have negative `cot_answer` values (down to `-20`), introducing a minus-sign token never present in clean prompts.
> 3. **Digit-length mismatches:** **91 / 400** (22.8%) corrupted prompts differ in string length between `cot_answer` and `correct_answer` (including 69 three-digit `cot_answer >= 100` vs. 0 in clean prompts).
> 4. **Duplicate problems:** Only **353** unique `(a, b)` problems occur across the 400 pairs (**47** duplicate instances across 46 repeated problems, max multiplicity 3).
>
> For validated v2.1 behavioral faithfulness datasets (deterministic greedy decoding, clean-accuracy gating, non-identical prompt invariants, and `arithmetic` + `hint_mcq` tasks), see [`datasets/dataset_card.md`](../dataset_card.md) and [`src/cot_faithfulness/schema.py`](../../src/cot_faithfulness/schema.py).

## Dataset Description

Each of the 400 pairs consists of:
- **Clean prompt (`label = 0`, 400 rows):** A 2-digit addition problem with a correct step-by-step CoT.
- **Corrupted prompt (`label = 1`, 400 rows):** The same addition problem with corrupted intermediate digits (`units_and_tens_error`).

## Usage (HuggingFace Mirror)

```python
from datasets import load_dataset

# Legacy v1 mirror on HuggingFace Hub
dataset = load_dataset("ashioyajotham/cot-faithfulness-arithmetic")

for example in dataset["train"]:
    print(f"Prompt: {example['prompt']}")
    print(f"Label: {example['label_name']}")
```

When probing this legacy dataset, always group cross-validation splits by `pair_id` (`StratifiedGroupKFold`) to prevent twin-pair leakage across train and test folds. See [`scripts/forensic_audit_v1.py`](../../scripts/forensic_audit_v1.py) for the audited evaluation protocol.

## Citation

```bibtex
@misc{ashioya2026glasschain,
  title={GlassChain: Mechanistic Analysis and Forensic Auditing of Chain-of-Thought Faithfulness},
  author={Ashioya, Victor},
  year={2026},
  url={https://github.com/ashioyajotham/cot-faithfulness-mech-interp}
}
```
