"""Unit & CLI tests for secure OS Keychain (`keyring`) credentials & Compute config."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from cot_faithfulness.cli import main as cli_main
from cot_faithfulness.credentials import (
    ComputeConfig,
    delete_secret,
    import_secrets_from_dotenv,
    load_compute_config,
    mask_secret,
    resolve_secret,
    save_compute_config,
    set_secret,
)


def test_mask_secret_never_exposes_full_token() -> None:
    assert mask_secret(None) == "unset"
    assert mask_secret("") == "unset"
    assert mask_secret("short") == "••••••••"
    masked = mask_secret("hf_1234567890abcdefXYZ9")
    assert masked == "hf_••••••••XYZ9"
    assert "1234567890" not in masked


def test_fallback_vault_enforces_0600_and_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GLASSCHAIN_DISABLE_KEYRING", "1")
    monkeypatch.delenv("HF_TOKEN", raising=False)

    dotenv = tmp_path / ".env"
    dotenv.write_text('HF_TOKEN="hf_dotenv_secret_1111"\n', encoding="utf-8")

    # 1. Lowest priority: .env read-only fallback
    r_envfile = resolve_secret("HF_TOKEN", base_dir=tmp_path, dotenv_path=dotenv)
    assert r_envfile.value == "hf_dotenv_secret_1111"
    assert r_envfile.source == ".env"

    # 2. Vault overrides .env and writes with strict 0o600 permissions
    backend = set_secret("HF_TOKEN", "hf_vault_secret_2222", base_dir=tmp_path)
    assert "0600" in backend
    vault_file = tmp_path / "credentials.json"
    assert vault_file.is_file()
    mode = stat.S_IMODE(os.stat(vault_file).st_mode)
    assert mode == 0o600

    r_vault = resolve_secret("HF_TOKEN", base_dir=tmp_path, dotenv_path=dotenv)
    assert r_vault.value == "hf_vault_secret_2222"
    assert r_vault.source == "file (0600)"

    # 3. Process env overrides vault
    monkeypatch.setenv("HF_TOKEN", "hf_process_env_3333")
    r_env = resolve_secret("HF_TOKEN", base_dir=tmp_path, dotenv_path=dotenv)
    assert r_env.value == "hf_process_env_3333"
    assert r_env.source == "env"

    # 4. Explicit CLI flag overrides everything
    r_cli = resolve_secret(
        "HF_TOKEN", explicit="hf_explicit_4444", base_dir=tmp_path, dotenv_path=dotenv
    )
    assert r_cli.value == "hf_explicit_4444"
    assert r_cli.source == "cli flag"

    # Delete removes from vault cleanly
    assert delete_secret("HF_TOKEN", base_dir=tmp_path) is True
    assert delete_secret("HF_TOKEN", base_dir=tmp_path) is False


def test_import_dotenv_and_compute_config_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GLASSCHAIN_DISABLE_KEYRING", "1")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)

    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "HF_TOKEN=hf_migrated_token_9876\nMODAL_TOKEN_ID=ak-1234567890abcd\nUNKNOWN=ignore\n",
        encoding="utf-8",
    )
    imported = import_secrets_from_dotenv(dotenv_path=dotenv, base_dir=tmp_path)
    names = {k for k, _ in imported}
    assert names == {"HF_TOKEN", "MODAL_TOKEN_ID"}

    cfg = ComputeConfig(
        gcp_project="my-proj",
        gcs_bucket="gs://my-bucket",
        gcp_region="us-east4",
        default_backend="ssh",
        ssh_host="alice@cluster.edu",
    )
    save_compute_config(cfg, base_dir=tmp_path)
    loaded = load_compute_config(base_dir=tmp_path)
    assert loaded == cfg


def test_cli_auth_status_and_config_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("GLASSCHAIN_DISABLE_KEYRING", "1")
    monkeypatch.delenv("HF_TOKEN", raising=False)

    rc = cli_main(
        [
            "--no-banner",
            "auth",
            "config",
            "--gcp-project",
            "demo-proj",
            "--gcs-bucket",
            "gs://demo-bkt",
            "--ssh-host",
            "user@gpu.local",
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()

    rc2 = cli_main(["--no-banner", "auth", "status", "--json"])
    assert rc2 == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["compute_defaults"]["gcp_project"] == "demo-proj"
    assert payload["compute_defaults"]["gcs_bucket"] == "gs://demo-bkt"
    assert payload["compute_defaults"]["ssh_host"] == "user@gpu.local"
