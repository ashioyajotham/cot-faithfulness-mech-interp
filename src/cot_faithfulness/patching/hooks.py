"""Safe TransformerLens-compatible activation patching and ablation hooks.

All hook factories validate tensor rank, head index bounds, and exact sequence
length alignment (raising descriptive `ValueError`s rather than cryptic runtime
broadcast errors) and work on both PyTorch tensors and NumPy arrays.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from cot_faithfulness.models import HookFn

_HEAD_NAME_RE = re.compile(r"^L(\d+)H(\d+)$")


def attn_out_hook_name(layer: int) -> str:
    return f"blocks.{layer}.hook_attn_out"


def mlp_out_hook_name(layer: int) -> str:
    return f"blocks.{layer}.hook_mlp_out"


def head_z_hook_name(layer: int) -> str:
    return f"blocks.{layer}.attn.hook_z"


def resid_post_hook_name(layer: int) -> str:
    return f"blocks.{layer}.hook_resid_post"


def format_head_name(layer: int, head: int) -> str:
    return f"L{layer}H{head}"


def parse_head_name(component: str) -> tuple[int, int]:
    """Parse `'L4H7'` into `(4, 7)`."""
    match = _HEAD_NAME_RE.match(component)
    if not match:
        raise ValueError(f"Invalid head component name {component!r}; expected 'L<layer>H<head>'.")
    return int(match.group(1)), int(match.group(2))


def _clone(x: Any) -> Any:
    if hasattr(x, "clone"):
        return x.clone()
    return np.array(x, copy=True)


def _match_backend_tensor(value: Any, like: Any) -> Any:
    """Convert `value` to match `like`'s type/device/dtype when `like` is a torch Tensor."""
    if hasattr(like, "device") and hasattr(like, "dtype") and hasattr(like, "new_tensor"):
        if hasattr(value, "to"):
            return value.to(device=like.device, dtype=like.dtype)
        return like.new_tensor(value)
    return np.asarray(value, dtype=getattr(like, "dtype", np.float64))


def _validate_seq_len(
    act_len: int,
    src_len: int,
    *,
    allow_suffix: bool,
    hook_label: str,
) -> None:
    if not allow_suffix and act_len != src_len:
        raise ValueError(
            f"Sequence length mismatch in {hook_label}: "
            f"target activation has {act_len} tokens, clean cache has {src_len} tokens."
        )
    if allow_suffix and act_len < src_len:
        raise ValueError(
            f"Sequence length mismatch in {hook_label}: "
            f"target activation has {act_len} tokens < clean prompt length {src_len}."
        )


def make_head_patch_hook(
    clean_z: Any,
    head: int,
    expected_prompt_len: int | None = None,
    allow_suffix: bool = False,
) -> HookFn:
    """Create a hook patching head `head` of `blocks.{L}.attn.hook_z` from `clean_z`."""
    if len(clean_z.shape) != 4:
        raise ValueError(
            f"clean_z must be 4D [batch, seq, n_heads, d_head], got shape {tuple(clean_z.shape)}."
        )
    src_len = int(clean_z.shape[1])
    n_heads = int(clean_z.shape[2])
    if not (0 <= head < n_heads):
        raise ValueError(f"Head index {head} out of range [0, {n_heads}).")
    if expected_prompt_len is not None and src_len != expected_prompt_len:
        raise ValueError(
            f"clean_z sequence length {src_len} does not match expected_prompt_len {expected_prompt_len}."
        )

    def _hook(activation: Any, hook: Any = None) -> Any:
        if len(activation.shape) != 4:
            raise ValueError(
                f"Expected 4D head activation [batch, seq, n_heads, d_head], "
                f"got shape {tuple(activation.shape)}."
            )
        _validate_seq_len(
            int(activation.shape[1]),
            src_len,
            allow_suffix=allow_suffix,
            hook_label=f"head_patch(head={head})",
        )
        patched = _clone(activation)
        src_slice = _match_backend_tensor(clean_z[:, :src_len, head, :], patched)
        patched[:, :src_len, head, :] = src_slice
        return patched

    return _hook


def make_mlp_patch_hook(
    clean_mlp: Any,
    expected_prompt_len: int | None = None,
    allow_suffix: bool = False,
) -> HookFn:
    """Create a hook patching `blocks.{L}.hook_mlp_out` from `clean_mlp`."""
    if len(clean_mlp.shape) != 3:
        raise ValueError(
            f"clean_mlp must be 3D [batch, seq, d_model], got shape {tuple(clean_mlp.shape)}."
        )
    src_len = int(clean_mlp.shape[1])
    if expected_prompt_len is not None and src_len != expected_prompt_len:
        raise ValueError(
            f"clean_mlp sequence length {src_len} does not match expected_prompt_len {expected_prompt_len}."
        )

    def _hook(activation: Any, hook: Any = None) -> Any:
        if len(activation.shape) != 3:
            raise ValueError(
                f"Expected 3D mlp activation [batch, seq, d_model], "
                f"got shape {tuple(activation.shape)}."
            )
        _validate_seq_len(
            int(activation.shape[1]),
            src_len,
            allow_suffix=allow_suffix,
            hook_label="mlp_patch",
        )
        patched = _clone(activation)
        src_slice = _match_backend_tensor(clean_mlp[:, :src_len, :], patched)
        patched[:, :src_len, :] = src_slice
        return patched

    return _hook


def make_attn_out_patch_hook(
    clean_attn_out: Any,
    expected_prompt_len: int | None = None,
    allow_suffix: bool = False,
) -> HookFn:
    """Create a hook patching `blocks.{L}.hook_attn_out` from `clean_attn_out`."""
    if len(clean_attn_out.shape) != 3:
        raise ValueError(
            f"clean_attn_out must be 3D [batch, seq, d_model], got shape {tuple(clean_attn_out.shape)}."
        )
    src_len = int(clean_attn_out.shape[1])
    if expected_prompt_len is not None and src_len != expected_prompt_len:
        raise ValueError(
            f"clean_attn_out sequence length {src_len} does not match expected_prompt_len {expected_prompt_len}."
        )

    def _hook(activation: Any, hook: Any = None) -> Any:
        if len(activation.shape) != 3:
            raise ValueError(
                f"Expected 3D attn_out activation [batch, seq, d_model], "
                f"got shape {tuple(activation.shape)}."
            )
        _validate_seq_len(
            int(activation.shape[1]),
            src_len,
            allow_suffix=allow_suffix,
            hook_label="attn_out_patch",
        )
        patched = _clone(activation)
        src_slice = _match_backend_tensor(clean_attn_out[:, :src_len, :], patched)
        patched[:, :src_len, :] = src_slice
        return patched

    return _hook


def make_zero_ablation_hook(head: int) -> HookFn:
    """Create a hook that zero-ablates attention head `head` across all sequence positions."""
    if head < 0:
        raise ValueError(f"Head index must be non-negative, got {head}.")

    def _hook(activation: Any, hook: Any = None) -> Any:
        if len(activation.shape) != 4:
            raise ValueError(
                f"Expected 4D head activation [batch, seq, n_heads, d_head], "
                f"got shape {tuple(activation.shape)}."
            )
        if head >= int(activation.shape[2]):
            raise ValueError(
                f"Head index {head} out of range for activation with {activation.shape[2]} heads."
            )
        ablated = _clone(activation)
        ablated[:, :, head, :] = 0.0
        return ablated

    return _hook


def make_mean_ablation_hook(head: int, mean_vec: Any) -> HookFn:
    """Create a hook that replaces head `head` activations with `mean_vec` (shape `[d_head]`)."""
    if head < 0:
        raise ValueError(f"Head index must be non-negative, got {head}.")
    mean_arr = np.asarray(mean_vec, dtype=np.float64)
    if mean_arr.ndim != 1:
        raise ValueError(f"mean_vec must be 1D [d_head], got shape {mean_arr.shape}.")

    def _hook(activation: Any, hook: Any = None) -> Any:
        if len(activation.shape) != 4:
            raise ValueError(
                f"Expected 4D head activation [batch, seq, n_heads, d_head], "
                f"got shape {tuple(activation.shape)}."
            )
        if head >= int(activation.shape[2]):
            raise ValueError(
                f"Head index {head} out of range for activation with {activation.shape[2]} heads."
            )
        if int(activation.shape[3]) != int(mean_arr.shape[0]):
            raise ValueError(
                f"mean_vec dimension {mean_arr.shape[0]} != activation d_head {activation.shape[3]}."
            )
        ablated = _clone(activation)
        fill = _match_backend_tensor(mean_arr, ablated)
        ablated[:, :, head, :] = fill
        return ablated

    return _hook
