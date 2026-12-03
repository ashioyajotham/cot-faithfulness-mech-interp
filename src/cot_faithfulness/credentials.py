"""Secure OS Keychain (`keyring`) credential vault and Compute profile config.

Storage hierarchy (strongest first):
1. Explicit CLI/caller override (never persisted).
2. Process environment variables (`HF_TOKEN`, `MODAL_TOKEN_ID`, etc.).
3. Native OS Keychain via `keyring` (macOS Keychain, Windows Credential Locker,
   Linux SecretService/KWallet) under service name ``"glasschain"``.
4. Headless fallback: owner-only ``chmod 0600`` JSON vault under
   ``~/.config/glasschain/credentials.json`` (only when no OS keyring backend
   is available, e.g. Docker / SSH / CI).
5. Local ``.env`` file in the working directory (read-only convenience fallback).

Non-secret Compute defaults (`gcp_project`, `gcs_bucket`, `gcp_region`,
`default_backend`, `default_gpu`, `ssh_host`) live separately in
``~/.config/glasschain/config.json``.
"""

from __future__ import annotations

import json
import os
import stat
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SERVICE_NAME = "glasschain"

KNOWN_SECRETS: tuple[tuple[str, str], ...] = (
    ("HF_TOKEN", "HuggingFace Hub (gated models: Gemma-2, Llama-3.2)"),
    ("MODAL_TOKEN_ID", "Modal serverless GPU token ID"),
    ("MODAL_TOKEN_SECRET", "Modal serverless GPU token secret"),
    ("WANDB_API_KEY", "Weights & Biases optional experiment logging"),
)

KNOWN_SECRET_NAMES: frozenset[str] = frozenset(name for name, _ in KNOWN_SECRETS)


@dataclass(frozen=True)
class SecretResolution:
    """Resolved secret metadata with masked display representation."""

    name: str
    value: str | None
    source: str
    masked: str

    @property
    def is_set(self) -> bool:
        return bool(self.value)


@dataclass
class ComputeConfig:
    """Non-secret compute defaults persisted in `~/.config/glasschain/config.json`."""

    gcp_project: str = ""
    gcs_bucket: str = ""
    gcp_region: str = "us-central1"
    default_backend: str = "gcp_vertex"
    default_gpu: str = "auto"
    ssh_host: str = ""
    ssh_remote_dir: str = "~/glasschain"


def config_dir(base_dir: Path | None = None) -> Path:
    """Return the GlassChain user config directory (`$XDG_CONFIG_HOME/glasschain`)."""
    if base_dir is not None:
        return Path(base_dir)
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        return Path(xdg).expanduser() / "glasschain"
    return Path.home() / ".config" / "glasschain"


def mask_secret(value: str | None) -> str:
    """Return a safe masked preview of a secret (never exposes full token)."""
    if not value:
        return "unset"
    clean = value.strip()
    if len(clean) <= 8:
        return "••••••••"
    if clean.startswith("hf_") and len(clean) > 10:
        return f"hf_••••••••{clean[-4:]}"
    return f"{clean[:3]}••••••••{clean[-4:]}"


def _read_dotenv(dotenv_path: Path | None = None) -> dict[str, str]:
    """Read key=value pairs from a local `.env` file without mutating `os.environ`."""
    path = Path.cwd() / ".env" if dotenv_path is None else Path(dotenv_path)
    if not path.is_file():
        return {}
    out: dict[str, str] = {}
    try:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            if key and val:
                out[key] = val
    except OSError:
        return {}
    return out


def _get_os_keyring() -> tuple[Any | None, str]:
    """Return `(keyring_module, human_backend_name)` if a real OS keyring is active."""
    if os.environ.get("GLASSCHAIN_DISABLE_KEYRING", "").strip().lower() in ("1", "true", "yes"):
        return None, "File vault (0600 · keyring disabled)"
    try:
        import keyring
        from keyring.backends import fail, null

        backend = keyring.get_keyring()
        if isinstance(backend, (fail.Keyring, null.Keyring)):
            return None, "File vault (0600 · headless fallback)"
        cls_name = type(backend).__name__
        mod_name = type(backend).__module__
        if "macOS" in mod_name or "macOS" in cls_name:
            label = "macOS Keychain (keyring)"
        elif "Windows" in mod_name or "WinVault" in cls_name:
            label = "Windows Credential Locker (keyring)"
        elif "SecretService" in mod_name or "SecretService" in cls_name:
            label = "Linux SecretService (keyring)"
        elif "kwallet" in mod_name.lower():
            label = "KDE KWallet (keyring)"
        else:
            label = f"{cls_name} (keyring)"
        return keyring, label
    except Exception:
        return None, "File vault (0600 · headless fallback)"


def active_vault_backend() -> str:
    """Return a concise human-readable label for the active credential storage backend."""
    _, label = _get_os_keyring()
    return label


def _fallback_vault_path(base_dir: Path | None = None) -> Path:
    return config_dir(base_dir) / "credentials.json"


def _read_fallback_vault(base_dir: Path | None = None) -> dict[str, str]:
    path = _fallback_vault_path(base_dir)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items() if isinstance(v, str) and v}
    except Exception:
        return {}
    return {}


def _write_fallback_vault(data: dict[str, str], base_dir: Path | None = None) -> Path:
    path = _fallback_vault_path(base_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Create/replace atomically with strict owner-only 0600 permissions
    tmp = path.with_suffix(".json.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
            fh.write("\n")
    finally:
        try:
            os.chmod(tmp, stat.S_IRUSR | stat.S_IWUSR)
        except OSError:
            pass
    os.replace(tmp, path)
    try:
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass
    return path


def set_secret(
    name: str,
    value: str,
    *,
    base_dir: Path | None = None,
) -> str:
    """Store `name` in the OS Keychain (falling back to 0600 vault if headless).

    Returns a short description of the storage backend used.
    """
    key = name.strip()
    secret = value.strip()
    if not key:
        raise ValueError("Secret name must not be empty.")
    if not secret:
        raise ValueError("Secret value must not be empty.")

    kr, label = _get_os_keyring()
    if kr is not None and base_dir is None:
        try:
            kr.set_password(SERVICE_NAME, key, secret)
            return label
        except Exception:
            pass

    vault = _read_fallback_vault(base_dir)
    vault[key] = secret
    path = _write_fallback_vault(vault, base_dir)
    return f"file 0600 ({path})"


def delete_secret(
    name: str,
    *,
    base_dir: Path | None = None,
) -> bool:
    """Delete `name` from the OS Keychain and/or 0600 fallback vault."""
    key = name.strip()
    deleted = False

    kr, _ = _get_os_keyring()
    if kr is not None and base_dir is None:
        try:
            existing = kr.get_password(SERVICE_NAME, key)
            if existing is not None:
                kr.delete_password(SERVICE_NAME, key)
                deleted = True
        except Exception:
            pass

    vault = _read_fallback_vault(base_dir)
    if key in vault:
        del vault[key]
        _write_fallback_vault(vault, base_dir)
        deleted = True

    return deleted


def resolve_secret(
    name: str,
    *,
    explicit: str | None = None,
    base_dir: Path | None = None,
    dotenv_path: Path | None = None,
) -> SecretResolution:
    """Resolve a secret across explicit override -> env -> OS keyring -> 0600 vault -> .env."""
    key = name.strip()

    if explicit and explicit.strip():
        val = explicit.strip()
        return SecretResolution(name=key, value=val, source="cli flag", masked=mask_secret(val))

    env_val = os.environ.get(key)
    if env_val and env_val.strip():
        val = env_val.strip()
        return SecretResolution(name=key, value=val, source="env", masked=mask_secret(val))

    kr, label = _get_os_keyring()
    if kr is not None and base_dir is None:
        try:
            kr_val = kr.get_password(SERVICE_NAME, key)
            if kr_val and kr_val.strip():
                val = kr_val.strip()
                return SecretResolution(name=key, value=val, source=label, masked=mask_secret(val))
        except Exception:
            pass

    vault = _read_fallback_vault(base_dir)
    if key in vault and vault[key].strip():
        val = vault[key].strip()
        return SecretResolution(name=key, value=val, source="file (0600)", masked=mask_secret(val))

    dotenv_vals = _read_dotenv(dotenv_path)
    if key in dotenv_vals and dotenv_vals[key].strip():
        val = dotenv_vals[key].strip()
        return SecretResolution(name=key, value=val, source=".env", masked=mask_secret(val))

    return SecretResolution(name=key, value=None, source="unset", masked="unset")


def list_secret_statuses(
    *,
    base_dir: Path | None = None,
    dotenv_path: Path | None = None,
) -> list[tuple[str, str, SecretResolution]]:
    """Return `(key_name, description, SecretResolution)` for all known secrets."""
    return [
        (name, desc, resolve_secret(name, base_dir=base_dir, dotenv_path=dotenv_path))
        for name, desc in KNOWN_SECRETS
    ]


def import_secrets_from_dotenv(
    *,
    dotenv_path: Path | None = None,
    base_dir: Path | None = None,
) -> list[tuple[str, str]]:
    """Import any known secrets found in `.env` into the OS Keychain / 0600 vault."""
    dotenv_vals = _read_dotenv(dotenv_path)
    imported: list[tuple[str, str]] = []
    for name, _ in KNOWN_SECRETS:
        if name in dotenv_vals:
            backend = set_secret(name, dotenv_vals[name], base_dir=base_dir)
            imported.append((name, backend))
    return imported


def load_compute_config(*, base_dir: Path | None = None) -> ComputeConfig:
    """Load saved Compute defaults from `~/.config/glasschain/config.json`."""
    path = config_dir(base_dir) / "config.json"
    cfg = ComputeConfig()
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for field_name in asdict(cfg):
                    if field_name in raw and isinstance(raw[field_name], str):
                        setattr(cfg, field_name, raw[field_name])
        except Exception:
            pass
    # Fill unset fields from env if present
    if not cfg.gcp_project:
        cfg.gcp_project = os.environ.get("GLASSCHAIN_GCP_PROJECT", "")
    if not cfg.gcs_bucket:
        cfg.gcs_bucket = os.environ.get("GLASSCHAIN_GCS_BUCKET", "")
    return cfg


def save_compute_config(cfg: ComputeConfig, *, base_dir: Path | None = None) -> Path:
    """Persist Compute defaults to `~/.config/glasschain/config.json`."""
    path = config_dir(base_dir) / "config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(cfg), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
