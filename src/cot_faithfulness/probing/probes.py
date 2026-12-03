"""Leak-free grouped cross-validation probing with permutation selectivity & confound controls.

Fixes v1 probing bugs:
- Uses `StratifiedGroupKFold` grouped strictly by `group_id`.
- Fits `StandardScaler` + `LogisticRegression(class_weight="balanced")` (or regularized
  `PCA + MLPClassifier`) strictly inside every fold (zero train/test leakage).
- Computes out-of-sample bootstrap 95% CI on out-of-fold probabilities.
- Computes out-of-sample permutation selectivity and empirical `permutation_p_value`
  via the exact same CV pipeline.
- Exposes surface-confound baseline (`corruption_type` one-hot) and within-corruption-type
  probing controls.
"""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Sequence
from typing import Literal

import numpy as np
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from cot_faithfulness.probing.validation import compute_online_mdl
from cot_faithfulness.schema import ProbeMetrics


def _build_pipeline(
    model_type: Literal["linear", "mlp"],
    c_val: float,
    n_train: int,
    n_features: int,
    seed: int,
) -> Pipeline:
    if model_type == "linear":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=c_val,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=seed,
                    ),
                ),
            ]
        )
    if model_type == "mlp":
        steps: list[tuple[str, object]] = [("scaler", StandardScaler())]
        max_pca = min(64, max(1, n_train - 1), n_features)
        if n_features > max_pca:
            steps.append(
                ("pca", PCA(n_components=max_pca, svd_solver="randomized", random_state=seed))
            )
        steps.append(
            (
                "clf",
                MLPClassifier(
                    hidden_layer_sizes=(64,),
                    alpha=1.0,
                    max_iter=1000,
                    early_stopping=False,
                    random_state=seed,
                ),
            )
        )
        return Pipeline(steps)
    raise ValueError(f"Unsupported model_type: {model_type!r}")


def _effective_n_splits(y: np.ndarray, groups: np.ndarray, requested: int) -> int:
    class_group_counts = [
        len(np.unique(groups[y == cls])) for cls in np.unique(y)
    ]
    if len(class_group_counts) < 2:
        return 0
    min_groups = min(class_group_counts)
    return min(requested, min_groups)


def _gram_project_fold(
    X_tr_s: np.ndarray,
    X_te_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Representer-Theorem projection for L2 logistic regression when `d > n_train`.

    Because L2-regularized weights `w` lie strictly in `rowspan(X_tr_s)`, fitting on
    `Z_tr = U * sqrt(lam)` (dimension `r <= n_train`) produces identical probabilities,
    AUCs, and reconstructed weights `w = X_tr_s.T @ (U * (coef / sqrt(lam)))` while
    avoiding O(d) L-BFGS iterations when `d >> n_train` (e.g. d=14336, n=400).
    """
    K = X_tr_s @ X_tr_s.T  # [n_tr, n_tr]
    eigvals, eigvecs = np.linalg.eigh(K)
    max_eig = float(eigvals[-1]) if eigvals.size else 0.0
    tol = max(1e-10, 1e-12 * max(1.0, max_eig))
    keep = eigvals > tol
    if not np.any(keep):
        r = 1
        return (
            np.zeros((X_tr_s.shape[0], r), dtype=np.float64),
            np.zeros((X_te_s.shape[0], r), dtype=np.float64),
            np.zeros((X_tr_s.shape[0], r), dtype=np.float64),
            np.ones((r,), dtype=np.float64),
        )
    vals = eigvals[keep]
    vecs = eigvecs[:, keep]  # [n_tr, r]
    sqrt_vals = np.sqrt(vals)
    inv_sqrt = 1.0 / sqrt_vals
    Z_tr = vecs * sqrt_vals  # [n_tr, r]
    Z_te = (X_te_s @ X_tr_s.T) @ (vecs * inv_sqrt)  # [n_te, r]
    return Z_tr, Z_te, vecs, inv_sqrt


def _select_inner_c(
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    c_grid: Sequence[float],
    seed: int,
) -> float:
    """Select regularization `C` via lightweight, leak-free inner group-stratified holdout."""
    if len(c_grid) == 1 or len(np.unique(y_train)) < 2:
        return float(c_grid[0])
    inner_splits = _effective_n_splits(y_train, groups_train, requested=3)
    if inner_splits < 2:
        return float(c_grid[len(c_grid) // 2])

    inner_cv = StratifiedGroupKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    chosen_split: tuple[np.ndarray, np.ndarray] | None = None
    for tr_i, va_i in inner_cv.split(X_train, y_train, groups_train):
        if len(np.unique(y_train[tr_i])) == 2 and len(np.unique(y_train[va_i])) == 2:
            chosen_split = (tr_i, va_i)
            break
    if chosen_split is None:
        return float(c_grid[len(c_grid) // 2])

    tr_i, va_i = chosen_split
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train[tr_i])
    X_va_s = scaler.transform(X_train[va_i])
    if X_tr_s.shape[1] > X_tr_s.shape[0]:
        X_tr_s, X_va_s, _, _ = _gram_project_fold(X_tr_s, X_va_s)
    y_tr_i = y_train[tr_i]
    y_va_i = y_train[va_i]

    sorted_grid = sorted(float(c) for c in c_grid)
    clf = LogisticRegression(
        C=sorted_grid[0],
        class_weight="balanced",
        max_iter=500,
        tol=1e-3,
        warm_start=True,
        random_state=seed,
    )
    best_c = sorted_grid[0]
    best_key = (-1.0, -np.inf)
    for c_val in sorted_grid:
        clf.set_params(C=c_val)
        clf.fit(X_tr_s, y_tr_i)
        probs = clf.predict_proba(X_va_s)[:, 1]
        score = float(roc_auc_score(y_va_i, probs))
        p_clip = np.clip(probs, 1e-12, 1.0 - 1e-12)
        neg_ll = float(np.mean(y_va_i * np.log(p_clip) + (1.0 - y_va_i) * np.log(1.0 - p_clip)))
        key = (round(score, 6), neg_ll)
        if key > best_key:
            best_key = key
            best_c = c_val

    return best_c


def _run_cv_oof(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    model_type: Literal["linear", "mlp"],
    c_grid: Sequence[float],
    n_splits: int,
    seed: int,
    tune_c: bool = True,
    need_coef: bool = True,
) -> tuple[np.ndarray, list[float], list[float], list[float], np.ndarray | None]:
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_probs = np.full(y.shape[0], 0.5, dtype=np.float64)
    fold_aucs: list[float] = []
    fold_accs: list[float] = []
    chosen_cs: list[float] = []
    coef_accum: list[np.ndarray] = []

    for fold_idx, (tr_idx, te_idx) in enumerate(cv.split(X, y, groups)):
        y_tr, y_te = y[tr_idx], y[te_idx]
        if len(np.unique(y_tr)) < 2:
            fold_probs = np.full(te_idx.shape[0], float(np.mean(y_tr)), dtype=np.float64)
            oof_probs[te_idx] = fold_probs
            fold_accs.append(float(accuracy_score(y_te, (fold_probs >= 0.5).astype(int))))
            if len(np.unique(y_te)) == 2:
                fold_aucs.append(0.5)
            continue

        if model_type == "linear":
            if tune_c and len(c_grid) > 1:
                c_val = _select_inner_c(
                    X[tr_idx], y_tr, groups[tr_idx], c_grid, seed=seed + fold_idx
                )
            else:
                c_val = float(c_grid[0])
            chosen_cs.append(c_val)

            if X.shape[1] > len(tr_idx):
                scaler = StandardScaler()
                X_tr_s = scaler.fit_transform(X[tr_idx])
                X_te_s = scaler.transform(X[te_idx])
                Z_tr, Z_te, vecs, inv_sqrt = _gram_project_fold(X_tr_s, X_te_s)
                clf = LogisticRegression(
                    C=c_val,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=seed + fold_idx,
                )
                clf.fit(Z_tr, y_tr)
                fold_probs = clf.predict_proba(Z_te)[:, 1]
                if need_coef:
                    alpha = vecs @ (clf.coef_[0] * inv_sqrt)
                    w = alpha @ X_tr_s
                    coef_accum.append(np.abs(w))
            else:
                pipe = _build_pipeline(
                    model_type, c_val, len(tr_idx), X.shape[1], seed=seed + fold_idx
                )
                pipe.fit(X[tr_idx], y_tr)
                fold_probs = pipe.predict_proba(X[te_idx])[:, 1]
                if need_coef:
                    coef = np.abs(pipe.named_steps["clf"].coef_[0])
                    coef_accum.append(coef)
        else:
            c_val = 1.0
            pipe = _build_pipeline(
                model_type, c_val, len(tr_idx), X.shape[1], seed=seed + fold_idx
            )
            pipe.fit(X[tr_idx], y_tr)
            fold_probs = pipe.predict_proba(X[te_idx])[:, 1]

        oof_probs[te_idx] = fold_probs
        fold_preds = (fold_probs >= 0.5).astype(int)
        fold_accs.append(float(accuracy_score(y_te, fold_preds)))
        if len(np.unique(y_te)) == 2:
            fold_aucs.append(float(roc_auc_score(y_te, fold_probs)))

    mean_abs_coef = np.mean(np.stack(coef_accum, axis=0), axis=0) if coef_accum else None
    return oof_probs, fold_aucs, fold_accs, chosen_cs, mean_abs_coef


def _stratified_bootstrap_auc_ci(
    y: np.ndarray,
    probs: np.ndarray,
    n_bootstrap: int,
    seed: int,
) -> tuple[float, float]:
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if pos_idx.size == 0 or neg_idx.size == 0 or n_bootstrap <= 0:
        val = float(roc_auc_score(y, probs)) if len(np.unique(y)) == 2 else 0.5
        return val, val

    rng = np.random.default_rng(seed)
    boot_aucs = np.empty(n_bootstrap, dtype=np.float64)
    n_pos, n_neg = int(pos_idx.size), int(neg_idx.size)
    y_boot = np.concatenate([np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)])

    for b in range(n_bootstrap):
        p_draw = rng.choice(pos_idx, size=n_pos, replace=True)
        n_draw = rng.choice(neg_idx, size=n_neg, replace=True)
        idx = np.concatenate([p_draw, n_draw])
        boot_aucs[b] = roc_auc_score(y_boot, probs[idx])

    lo, hi = np.percentile(boot_aucs, [2.5, 97.5])
    return float(lo), float(hi)


def _permute_group_labels(
    y: np.ndarray, groups: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Permute labels preserving group structure when each group has a uniform label."""
    unique_groups, inverse = np.unique(groups, return_inverse=True)
    if unique_groups.size == y.size:
        return rng.permutation(y)

    # Check if every group has a single label
    group_labels = np.empty(unique_groups.size, dtype=int)
    uniform = True
    for g_idx in range(unique_groups.size):
        vals = y[inverse == g_idx]
        if np.all(vals == vals[0]):
            group_labels[g_idx] = int(vals[0])
        else:
            uniform = False
            break
    if not uniform:
        return rng.permutation(y)

    perm_group_labels = rng.permutation(group_labels)
    return perm_group_labels[inverse]


def evaluate_probe_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups: Sequence[str] | np.ndarray,
    probe_name: str,
    model_type: Literal["linear", "mlp"] = "linear",
    c_grid: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0),
    n_splits: int = 5,
    n_permutations: int = 100,
    n_bootstrap: int = 1000,
    compute_mdl: bool = True,
    tune_c: bool = True,
    seed: int = 42,
) -> tuple[ProbeMetrics, np.ndarray, np.ndarray | None]:
    """Evaluate a linear or MLP probe via leak-free `StratifiedGroupKFold` CV.

    Uses symmetric regularization (`tune_c`) across both real labels and
    permutation null draws to eliminate tuning asymmetry.

    Returns:
        `(metrics, oof_probs, mean_abs_coef)` where `mean_abs_coef` is the fold-averaged
        absolute standardized logistic coefficient vector (or `None` for MLP).
    """
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=int)
    groups_arr = np.asarray(groups)

    if X_arr.ndim != 2:
        raise ValueError(f"X must be 2D [n_samples, n_features], got shape {X_arr.shape}.")
    if X_arr.shape[0] != y_arr.shape[0] or y_arr.shape[0] != groups_arr.shape[0]:
        raise ValueError(
            f"Length mismatch: X={X_arr.shape[0]}, y={y_arr.shape[0]}, groups={groups_arr.shape[0]}."
        )

    # Guard against NaN / +/-Inf activations from upstream numerical instability
    if not np.all(np.isfinite(X_arr)):
        X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0)

    n_samples, feature_dim = int(X_arr.shape[0]), int(X_arr.shape[1])
    majority_acc = (
        float(max(np.mean(y_arr == 0), np.mean(y_arr == 1))) if n_samples > 0 else 0.5
    )

    eff_splits = (
        _effective_n_splits(y_arr, groups_arr, requested=n_splits)
        if (n_samples > 0 and feature_dim > 0)
        else 0
    )
    if eff_splits < 2:
        oof_probs = np.full(
            n_samples, float(np.mean(y_arr)) if n_samples else 0.5, dtype=np.float64
        )
        metrics = ProbeMetrics(
            probe_name=probe_name,
            feature_dim=feature_dim,
            n_samples=n_samples,
            n_folds=0,
            accuracy=majority_acc,
            balanced_accuracy=0.5,
            auc=0.5,
            auc_ci_lower=0.5,
            auc_ci_upper=0.5,
            auc_std=0.0,
            fold_aucs=[],
            fold_accuracies=[],
            majority_class_accuracy=majority_acc,
            best_c=None,
            control_accuracy_mean=majority_acc,
            control_accuracy_std=0.0,
            selectivity=0.0,
            permutation_p_value=1.0,
            significant_above_chance=False,
        )
        return metrics, oof_probs, None

    if not c_grid:
        c_grid = (0.1,)
    active_tune_c = bool(tune_c and model_type == "linear" and len(c_grid) > 1)
    active_c_grid = tuple(float(c) for c in c_grid) if active_tune_c else (float(c_grid[0]),)

    oof_probs, fold_aucs, fold_accs, chosen_cs, mean_abs_coef = _run_cv_oof(
        X_arr,
        y_arr,
        groups_arr,
        model_type=model_type,
        c_grid=active_c_grid,
        n_splits=eff_splits,
        seed=seed,
        tune_c=active_tune_c,
    )

    oof_preds = (oof_probs >= 0.5).astype(int)
    auc = float(roc_auc_score(y_arr, oof_probs))
    accuracy = float(accuracy_score(y_arr, oof_preds))
    balanced_acc = float(balanced_accuracy_score(y_arr, oof_preds))
    auc_std = float(np.std(fold_aucs, ddof=1)) if len(fold_aucs) > 1 else 0.0
    ci_lo, ci_hi = _stratified_bootstrap_auc_ci(y_arr, oof_probs, n_bootstrap, seed=seed + 7)
    best_c = (
        float(Counter(chosen_cs).most_common(1)[0][0])
        if (model_type == "linear" and chosen_cs)
        else None
    )

    # Out-of-sample permutation selectivity using the exact same symmetric CV pipeline
    ctrl_acc_mean: float | None = None
    ctrl_acc_std: float | None = None
    selectivity: float | None = None
    perm_p: float | None = None
    significant = False

    if n_permutations > 0:
        rng_perm = np.random.default_rng(seed + 10_000)
        perm_labels = [
            _permute_group_labels(y_arr, groups_arr, rng_perm)
            for _ in range(n_permutations)
        ]

        def _eval_one_perm(p_idx: int, y_perm: np.ndarray) -> tuple[float, float]:
            p_splits = _effective_n_splits(y_perm, groups_arr, requested=eff_splits)
            if p_splits < 2:
                return 0.5, majority_acc
            p_oof, _, _, _, _ = _run_cv_oof(
                X_arr,
                y_perm,
                groups_arr,
                model_type=model_type,
                c_grid=active_c_grid,
                n_splits=p_splits,
                seed=seed + 20_000 + p_idx,
                tune_c=active_tune_c,
                need_coef=False,
            )
            return (
                float(roc_auc_score(y_perm, p_oof)),
                float(accuracy_score(y_perm, (p_oof >= 0.5).astype(int))),
            )

        # Thread-based parallelism (CUDA-safe: never forks) gives ~3-4x speedup
        # when OPENBLAS_NUM_THREADS=1 on multi-vCPU hosts for high-dim probes.
        n_workers = min(4, os.cpu_count() or 1)
        if n_workers > 1 and n_permutations >= 10 and feature_dim >= 64:
            perm_results = Parallel(n_jobs=n_workers, prefer="threads")(
                delayed(_eval_one_perm)(p_idx, y_perm)
                for p_idx, y_perm in enumerate(perm_labels)
            )
        else:
            perm_results = [
                _eval_one_perm(p_idx, y_perm)
                for p_idx, y_perm in enumerate(perm_labels)
            ]

        perm_aucs = [res[0] for res in perm_results]
        perm_accs = [res[1] for res in perm_results]

        ctrl_acc_mean = float(np.mean(perm_accs))
        ctrl_acc_std = float(np.std(perm_accs, ddof=1)) if len(perm_accs) > 1 else 0.0
        selectivity = float(accuracy - ctrl_acc_mean)
        n_ge = sum(1 for pa in perm_aucs if pa >= auc)
        perm_p = float((1 + n_ge) / (1 + len(perm_aucs)))
        significant = bool(perm_p < 0.01 and auc > 0.55)

    mdl_bits: float | None = None
    uniform_bits: float | None = None
    comp_ratio: float | None = None
    if compute_mdl and model_type == "linear":
        mdl_c = best_c if best_c is not None else 0.1
        mdl_bits, uniform_bits, comp_ratio = compute_online_mdl(
            X_arr, y_arr, groups_arr, c=mdl_c, seed=seed
        )

    metrics = ProbeMetrics(
        probe_name=probe_name,
        feature_dim=feature_dim,
        n_samples=n_samples,
        n_folds=eff_splits,
        accuracy=accuracy,
        balanced_accuracy=balanced_acc,
        auc=auc,
        auc_ci_lower=ci_lo,
        auc_ci_upper=ci_hi,
        auc_std=auc_std,
        fold_aucs=fold_aucs,
        fold_accuracies=fold_accs,
        majority_class_accuracy=majority_acc,
        best_c=best_c,
        control_accuracy_mean=ctrl_acc_mean,
        control_accuracy_std=ctrl_acc_std,
        selectivity=selectivity,
        permutation_p_value=perm_p,
        significant_above_chance=significant,
        online_mdl_bits=mdl_bits,
        uniform_code_bits=uniform_bits,
        compression_ratio=comp_ratio,
    )
    return metrics, oof_probs, mean_abs_coef


def evaluate_surface_corruption_baseline(
    corruption_types: Sequence[str],
    y: np.ndarray,
    groups: Sequence[str] | np.ndarray,
    n_splits: int = 5,
    n_permutations: int = 100,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> ProbeMetrics:
    """Train a one-hot `corruption_type` probe to detect surface-feature confounds."""
    y_arr = np.asarray(y, dtype=int)
    if len(corruption_types) == 0 or y_arr.size == 0:
        metrics, _, _ = evaluate_probe_cv(
            np.empty((0, 0), dtype=np.float64),
            y_arr,
            groups,
            probe_name="surface_corruption_baseline",
            model_type="linear",
            n_splits=n_splits,
            n_permutations=n_permutations,
            n_bootstrap=n_bootstrap,
            compute_mdl=False,
            seed=seed,
        )
        return metrics

    enc = OneHotEncoder(sparse_output=False)
    X_surf = enc.fit_transform(np.asarray(corruption_types).reshape(-1, 1))
    metrics, _, _ = evaluate_probe_cv(
        X_surf,
        y_arr,
        groups,
        probe_name="surface_corruption_baseline",
        model_type="linear",
        c_grid=(0.1, 1.0),
        n_splits=n_splits,
        n_permutations=n_permutations,
        n_bootstrap=n_bootstrap,
        compute_mdl=True,
        seed=seed,
    )
    return metrics


def evaluate_within_corruption_type(
    X: np.ndarray,
    y: np.ndarray,
    groups: Sequence[str] | np.ndarray,
    corruption_types: Sequence[str],
    n_splits: int = 5,
    n_permutations: int = 100,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> dict[str, ProbeMetrics]:
    """Evaluate probe AUC strictly within each corruption type to rule out prompt-type confounds."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=int)
    groups_arr = np.asarray(groups)
    ctypes_arr = np.asarray(corruption_types)

    results: dict[str, ProbeMetrics] = {}
    for idx, ctype in enumerate(sorted(set(corruption_types))):
        mask = ctypes_arr == ctype
        if int(np.sum(mask)) < 4:
            continue
        metrics, _, _ = evaluate_probe_cv(
            X_arr[mask],
            y_arr[mask],
            groups_arr[mask],
            probe_name=f"within_{ctype}",
            model_type="linear",
            n_splits=n_splits,
            n_permutations=n_permutations,
            n_bootstrap=n_bootstrap,
            compute_mdl=False,
            seed=seed + 100 + idx,
        )
        results[str(ctype)] = metrics

    return results
