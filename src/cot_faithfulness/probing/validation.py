"""Voita & Titov (2020) online prequential Minimum Description Length (MDL) coding.

Fixes v1 MDL bugs:
- Uses logarithmic portion sizes (not linear increments).
- Respects `group_id` boundaries so twin/duplicate problems never leak across portions.
- Includes the mandatory uniform coding cost `n_0 * log2(2)` of the first portion.
- Fits `StandardScaler` + `LogisticRegression(class_weight="balanced")` strictly on
  prior portions only.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def compute_online_mdl(
    X: np.ndarray,
    y: np.ndarray,
    groups: Sequence[str] | np.ndarray,
    n_portions: int = 10,
    c: float = 0.1,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute online prequential MDL bits, uniform code bits, and compression ratio.

    Returns:
        `(online_mdl_bits, uniform_code_bits, compression_ratio)` where
        `compression_ratio = uniform_code_bits / online_mdl_bits` (> 1.0 indicates
        compression better than chance; ~1.0 indicates uncompressible noise).
    """
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=int)
    groups_arr = np.asarray(groups)
    n_samples = int(y_arr.shape[0])

    if n_samples == 0:
        return 0.0, 0.0, 1.0

    uniform_bits = float(n_samples) * math.log2(2.0)

    # Group sample indices so samples sharing a group_id stay in the same portion
    unique_groups = np.unique(groups_arr)
    rng = np.random.default_rng(seed)
    perm_groups = rng.permutation(unique_groups)
    n_groups = int(perm_groups.shape[0])

    if n_groups < 2 or len(np.unique(y_arr)) < 2:
        return uniform_bits, uniform_bits, 1.0

    group_to_indices: dict[object, list[int]] = {}
    for idx, g in enumerate(groups_arr):
        group_to_indices.setdefault(g, []).append(idx)

    # Logarithmic portion boundaries in group space
    first_g = max(2, min(n_groups - 1, int(round(0.05 * n_groups))))
    raw_bounds = np.geomspace(first_g, n_groups, num=max(2, n_portions + 1))
    bounds = sorted({int(round(b)) for b in raw_bounds if first_g <= int(round(b)) <= n_groups})
    if bounds[-1] != n_groups:
        bounds.append(n_groups)
    if len(bounds) < 2:
        bounds = [first_g, n_groups]

    def _indices_for_group_slice(start_g: int, end_g: int) -> np.ndarray:
        idxs: list[int] = []
        for g in perm_groups[start_g:end_g]:
            idxs.extend(group_to_indices[g])
        return np.asarray(idxs, dtype=int)

    # Portion 0: encoded with uniform code (mandatory first-portion cost!)
    first_indices = _indices_for_group_slice(0, bounds[0])
    mdl_bits = float(first_indices.size) * math.log2(2.0)

    for prev_b, next_b in zip(bounds[:-1], bounds[1:], strict=True):
        train_idx = _indices_for_group_slice(0, prev_b)
        test_idx = _indices_for_group_slice(prev_b, next_b)
        if test_idx.size == 0:
            continue

        y_train = y_arr[train_idx]
        y_test = y_arr[test_idx]
        if len(np.unique(y_train)) < 2:
            mdl_bits += float(test_idx.size) * math.log2(2.0)
            continue

        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=c,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=seed,
                    ),
                ),
            ]
        )
        pipe.fit(X_arr[train_idx], y_train)
        probs = pipe.predict_proba(X_arr[test_idx])
        classes = list(pipe.named_steps["clf"].classes_)
        col_indices = np.array([classes.index(int(lbl)) for lbl in y_test], dtype=int)
        p_true = np.clip(probs[np.arange(test_idx.size), col_indices], 1e-12, 1.0 - 1e-12)
        mdl_bits += float(-np.sum(np.log2(p_true)))

    compression_ratio = float(uniform_bits / mdl_bits) if mdl_bits > 0 else 1.0
    return float(mdl_bits), float(uniform_bits), compression_ratio
