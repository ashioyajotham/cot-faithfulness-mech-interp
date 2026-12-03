"""Pure-CPU unit tests for the credit-safe Google Cloud GPU runner (`runners/gcloud_runner.py`)."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

import runners
from cot_faithfulness.models import MODEL_REGISTRY
from runners import gcloud_runner as gr

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestSyntaxAndExports:
    def test_ast_parse_clean(self) -> None:
        for rel in ("runners/gcloud_runner.py", "runners/__init__.py"):
            source = (REPO_ROOT / rel).read_text(encoding="utf-8")
            ast.parse(source, filename=rel)

    def test_runners_init_exports_gcp_metadata(self) -> None:
        assert runners.VERTEX_PYTORCH_IMAGE == gr.VERTEX_PYTORCH_IMAGE
        assert runners.GCE_IMAGE_FAMILY == "pytorch-latest-gpu"
        assert runners.GCE_IMAGE_PROJECT == "deeplearning-platform-release"
        assert runners.GCP_GPU_PROFILES is gr.GPU_PROFILES
        assert set(runners.GCP_GPU_PROFILES) == {"L4", "A100", "A100-80GB"}
        assert runners.estimate_run_cost is gr.estimate_run_cost
        assert runners.resolve_gpu_tier is gr.resolve_gpu_tier

    def test_model_keys_align_with_model_registry(self) -> None:
        all_runner_models = set(gr.SMALL_MODELS) | set(gr.LARGE_MODELS)
        assert all_runner_models == set(MODEL_REGISTRY.keys())
        for key, spec in MODEL_REGISTRY.items():
            if spec.requires_hf_auth:
                assert key in gr.GATED_MODELS
            else:
                assert key not in gr.GATED_MODELS


class TestGpuTierSelection:
    @pytest.mark.parametrize(
        "model",
        [
            "gpt2-small",
            "qwen25-1.5b-instruct",
            "qwen25-math-1.5b-instruct",
            "gemma2-2b-it",
            "llama32-3b-instruct",
        ],
    )
    def test_small_models_default_to_l4(self, model: str) -> None:
        profile = gr.resolve_gpu_tier(model)
        assert profile.name == "L4"
        assert profile.machine_type == "g2-standard-4"
        assert profile.accelerator_type == "NVIDIA_L4"
        assert profile.vram_gb == 24

    @pytest.mark.parametrize("model", ["qwen25-7b-instruct", "qwen25-math-7b-instruct"])
    def test_large_models_default_to_a100(self, model: str) -> None:
        profile = gr.resolve_gpu_tier(model)
        assert profile.name == "A100"
        assert profile.machine_type == "a2-highgpu-1g"
        assert profile.accelerator_type == "NVIDIA_TESLA_A100"
        assert profile.vram_gb == 40

    @pytest.mark.parametrize("model", ["qwen25-7b-instruct", "qwen25-math-7b-instruct"])
    def test_l4_override_allowed_for_7b_models(self, model: str) -> None:
        profile = gr.resolve_gpu_tier(model, gpu_override="L4")
        assert profile.name == "L4"
        assert profile.machine_type == "g2-standard-4"
        assert profile.accelerator_type == "NVIDIA_L4"

    def test_a100_80gb_and_aliases(self) -> None:
        ultra = gr.resolve_gpu_tier("qwen25-7b-instruct", gpu_override="A100-80GB")
        assert ultra.name == "A100-80GB"
        assert ultra.machine_type == "a2-ultragpu-1g"
        assert ultra.accelerator_type == "NVIDIA_A100_80GB"
        assert ultra.vram_gb == 80

        alias_40 = gr.resolve_gpu_tier("qwen25-1.5b-instruct", gpu_override="a100-40gb")
        assert alias_40.name == "A100"

    def test_unknown_gpu_raises(self) -> None:
        with pytest.raises(ValueError, match="Unsupported GPU tier"):
            gr.resolve_gpu_tier("qwen25-1.5b-instruct", gpu_override="H200-FAKE")


class TestCostEstimation:
    def test_smoke_test_l4_estimate(self) -> None:
        est = gr.estimate_run_cost(
            model="qwen25-1.5b-instruct",
            task="arithmetic",
            n_pairs=20,
            gpu="L4",
            spot=False,
        )
        assert est["gpu"] == "L4"
        assert est["machine_type"] == "g2-standard-4"
        assert est["hourly_rate_usd"] == pytest.approx(0.80)
        assert 3.5 <= est["estimated_minutes"] <= 7.0
        assert 0.04 <= est["estimated_cost_usd"] <= 0.10
        assert est["estimated_cost_spot_usd"] < est["estimated_cost_ondemand_usd"]

    def test_spot_saves_roughly_60_to_70_percent(self) -> None:
        ondemand = gr.estimate_run_cost(
            model="qwen25-7b-instruct",
            task="arithmetic",
            n_pairs=500,
            gpu="A100",
            spot=False,
        )
        spot = gr.estimate_run_cost(
            model="qwen25-7b-instruct",
            task="arithmetic",
            n_pairs=500,
            gpu="A100",
            spot=True,
        )
        assert spot["estimated_minutes"] == ondemand["estimated_minutes"]
        ratio = spot["estimated_cost_usd"] / ondemand["estimated_cost_usd"]
        assert 0.25 <= ratio <= 0.40

    def test_7b_on_l4_is_slower_but_cheaper_than_a100(self) -> None:
        on_l4 = gr.estimate_run_cost("qwen25-7b-instruct", "arithmetic", 500, gpu="L4", spot=True)
        on_a100 = gr.estimate_run_cost(
            "qwen25-7b-instruct", "arithmetic", 500, gpu="A100", spot=True
        )
        assert on_l4["estimated_minutes"] > on_a100["estimated_minutes"]
        assert on_l4["estimated_cost_usd"] < on_a100["estimated_cost_usd"]

    def test_cost_estimation_validation(self) -> None:
        with pytest.raises(ValueError, match="Unsupported task"):
            gr.estimate_run_cost("qwen25-1.5b-instruct", "unknown_task", 20)
        with pytest.raises(ValueError, match="n_pairs must be positive"):
            gr.estimate_run_cost("qwen25-1.5b-instruct", "arithmetic", 0)


class TestVertexConfigGeneration:
    def _make_job(self, **overrides: Any) -> gr.JobSpec:
        kwargs: dict[str, Any] = {
            "model": "qwen25-1.5b-instruct",
            "task": "arithmetic",
            "n_pairs": 20,
            "seed": 42,
            "bucket": "gs://test-bucket/",
            "region": "us-central1",
            "mode": "vertex",
            "spot": False,
        }
        kwargs.update(overrides)
        return gr.expand_jobs(**kwargs)[0]

    def test_vertex_config_ondemand_and_commands(self) -> None:
        job = self._make_job(spot=False)
        cfg = gr.build_vertex_job_config(job, hf_token=None)

        assert cfg["scheduling"]["timeout"] == "7200s"
        assert cfg["scheduling"]["restartJobOnWorkerRestart"] is False
        assert "strategy" not in cfg["scheduling"]

        pool = cfg["workerPoolSpecs"][0]
        assert pool["machineSpec"]["machineType"] == "g2-standard-4"
        assert pool["machineSpec"]["acceleratorType"] == "NVIDIA_L4"
        assert pool["machineSpec"]["acceleratorCount"] == 1
        assert pool["replicaCount"] == 1

        cspec = pool["containerSpec"]
        assert cspec["imageUri"] == gr.VERTEX_PYTORCH_IMAGE
        assert cspec["command"] == ["/bin/bash", "-lc"]

        script = cspec["args"][0]
        assert 'pip install --no-cache-dir' in script
        assert "glasschain[models]" in script
        assert "glasschain run --model qwen25-1.5b-instruct --task arithmetic --n-pairs 20 --seed 42 --out /tmp/glasschain_out" in script
        assert "glasschain validate-manifest /tmp/glasschain_out/manifest.json" in script
        assert "gs://test-bucket/glasschain/qwen25-1.5b-instruct/arithmetic_n20_s42/" in script
        assert "gcloud storage cp" in script
        assert "gsutil -m cp" in script

        env_names = {entry["name"] for entry in cspec["env"]}
        assert "HF_TOKEN" not in env_names

        cmd = gr.build_vertex_command(job, "/tmp/job.yaml")
        assert cmd[:4] == ["gcloud", "ai", "custom-jobs", "create"]
        assert "--region=us-central1" in cmd
        assert f"--display-name={job.display_name}" in cmd
        assert "--config=/tmp/job.yaml" in cmd

    def test_vertex_config_spot_and_hf_token_forwarding(self) -> None:
        job = self._make_job(model="gemma2-2b-it", task="hint_mcq", spot=True, max_runtime_minutes=90)
        cfg = gr.build_vertex_job_config(job, hf_token="hf_secret_token_123")

        assert cfg["scheduling"]["strategy"] == "SPOT"
        assert cfg["scheduling"]["timeout"] == "5400s"

        env_map = {
            entry["name"]: entry["value"]
            for entry in cfg["workerPoolSpecs"][0]["containerSpec"]["env"]
        }
        assert env_map["HF_TOKEN"] == "hf_secret_token_123"

        yaml_plain = gr.render_vertex_config_yaml(cfg, redact_secrets=False)
        assert "strategy: SPOT" in yaml_plain
        assert "hf_secret_token_123" in yaml_plain

        yaml_redacted = gr.render_vertex_config_yaml(cfg, redact_secrets=True)
        assert "HF_TOKEN" in yaml_redacted
        assert "***REDACTED***" in yaml_redacted
        assert "hf_secret_token_123" not in yaml_redacted

    def test_vertex_install_from_git_option(self) -> None:
        job = self._make_job(install_from_git=True, git_ref="feat/gcp-runner")
        script = gr.build_container_script(job)
        assert "git+https://github.com/ashioyajotham/cot-faithfulness-mech-interp.git@feat/gcp-runner" in script


class TestGceEphemeralVmMode:
    def test_gce_command_and_hardened_auto_delete_trap(self) -> None:
        job = gr.expand_jobs(
            model="qwen25-7b-instruct",
            task="arithmetic",
            n_pairs=100,
            seed=7,
            bucket="my-bucket",
            region="us-central1",
            zone="us-central1-b",
            mode="gce",
            gpu_override="L4",
            spot=True,
            max_runtime_minutes=45,
        )[0]

        cmd = gr.build_gce_command(job, "/tmp/startup.sh", boot_disk_size_gb=120)
        assert cmd[:4] == ["gcloud", "compute", "instances", "create"]
        assert "--zone=us-central1-b" in cmd
        assert "--machine-type=g2-standard-4" in cmd
        assert "--accelerator=type=nvidia-l4,count=1" in cmd
        assert "--image-family=pytorch-latest-gpu" in cmd
        assert "--image-project=deeplearning-platform-release" in cmd
        assert "--boot-disk-size=120GB" in cmd
        assert "--maintenance-policy=TERMINATE" in cmd
        assert "--scopes=cloud-platform" in cmd
        assert "--provisioning-model=SPOT" in cmd
        assert "--instance-termination-action=DELETE" in cmd
        assert "--metadata-from-file=startup-script=/tmp/startup.sh" in cmd

        script = gr.build_gce_startup_script(job, hf_token="hf_abc", redact_secrets=False)
        assert "trap cleanup EXIT" in script
        assert 'gcloud compute instances delete "$INSTANCE_NAME" --zone="$ZONE" --quiet || sudo shutdown -h now' in script
        assert "timeout --signal=TERM --kill-after=60 2700" in script
        assert "/var/log/glasschain_runner.log" in script
        assert "gs://my-bucket/glasschain/qwen25-7b-instruct/arithmetic_n100_s7/" in script
        assert "glasschain validate-manifest /tmp/glasschain_out/manifest.json" in script
        assert "export HF_TOKEN=hf_abc" in script

        redacted_script = gr.build_gce_startup_script(job, hf_token="hf_abc", redact_secrets=True)
        assert "hf_abc" not in redacted_script
        assert "***REDACTED***" in redacted_script


class TestJobExpansionAndSanitization:
    def test_all_core_all_tasks_expands_to_6_jobs(self) -> None:
        jobs = gr.expand_jobs(
            model="qwen25-1.5b-instruct",
            task="arithmetic",
            n_pairs=500,
            seed=42,
            bucket="gs://glasschain-prod",
            all_core=True,
            all_tasks=True,
            spot=True,
        )
        assert len(jobs) == 6
        pairs = {(j.model, j.task) for j in jobs}
        assert pairs == {
            ("qwen25-1.5b-instruct", "arithmetic"),
            ("qwen25-1.5b-instruct", "hint_mcq"),
            ("qwen25-7b-instruct", "arithmetic"),
            ("qwen25-7b-instruct", "hint_mcq"),
            ("gemma2-2b-it", "arithmetic"),
            ("gemma2-2b-it", "hint_mcq"),
        }
        gpu_by_model = {j.model: j.gpu.name for j in jobs}
        assert gpu_by_model == {
            "qwen25-1.5b-instruct": "L4",
            "gemma2-2b-it": "L4",
            "qwen25-7b-instruct": "A100",
        }
        # Every display name must be a valid RFC-1035 GCP resource name (<= 63 chars).
        for j in jobs:
            assert len(j.display_name) <= 63
            assert re.fullmatch(r"[a-z][a-z0-9-]*[a-z0-9]", j.display_name)

    def test_bucket_normalization(self) -> None:
        assert gr.normalize_bucket_name("gs://my-bucket/") == "my-bucket"
        assert gr.normalize_bucket_name("my-bucket") == "my-bucket"
        with pytest.raises(ValueError):
            gr.normalize_bucket_name("gs://")
        with pytest.raises(ValueError):
            gr.normalize_bucket_name("gs://my-bucket/nested/path")


class TestCliWorkflows:
    def test_dry_run_vertex_all_core_all_tasks_exits_0(
        self,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.setenv("GLASSCHAIN_DISABLE_KEYRING", "1")
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
        monkeypatch.chdir(tmp_path)
        with patch("runners.gcloud_runner.subprocess.run") as mock_run:
            rc = gr.main(
                [
                    "--all-core",
                    "--all-tasks",
                    "--n-pairs",
                    "500",
                    "--bucket",
                    "gs://demo-bucket",
                    "--spot",
                    "--dry-run",
                ]
            )
            mock_run.assert_not_called()

        assert rc == 0
        captured = capsys.readouterr()
        assert "Jobs queued:     6" in captured.out
        assert "Job 6/6:" in captured.out
        assert "strategy: SPOT" in captured.out
        assert "gcloud ai custom-jobs create" in captured.out
        # Warns clearly because gemma2-2b-it is gated and HF_TOKEN is unset.
        assert "WARNING: Gated model(s) gemma2-2b-it" in captured.err

    def test_dry_run_gce_mode_with_l4_override_on_7b(
        self, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HF_TOKEN", "hf_live_secret")
        with patch("runners.gcloud_runner.subprocess.run") as mock_run:
            rc = gr.main(
                [
                    "--mode",
                    "gce",
                    "--model",
                    "qwen25-7b-instruct",
                    "--task",
                    "arithmetic",
                    "--n-pairs",
                    "20",
                    "--gpu",
                    "L4",
                    "--spot",
                    "--dry-run",
                ]
            )
            mock_run.assert_not_called()

        assert rc == 0
        captured = capsys.readouterr()
        assert "gcloud compute instances create" in captured.out
        assert "trap cleanup EXIT" in captured.out
        assert "hf_live_secret" not in captured.out
        assert "Running 7B model(s) qwen25-7b-instruct on L4" in captured.err

    def test_check_quota_diagnostic(self, capsys: pytest.CaptureFixture[str]) -> None:
        region_payload = json.dumps(
            {
                "quotas": [
                    {"metric": "NVIDIA_L4_GPUS", "usage": 0, "limit": 2},
                    {"metric": "NVIDIA_A100_GPUS", "usage": 0, "limit": 0},
                ]
            }
        )

        def fake_run(cmd: list[str], **_kwargs: Any) -> MagicMock:
            res = MagicMock()
            res.returncode = 0
            res.stderr = ""
            if cmd[:3] == ["gcloud", "auth", "list"]:
                res.stdout = "researcher@example.com\n"
            elif cmd[:3] == ["gcloud", "config", "get-value"]:
                res.stdout = "glasschain-gcp-proj\n"
            elif cmd[:3] == ["gcloud", "services", "list"]:
                res.stdout = "aiplatform.googleapis.com\ncompute.googleapis.com\n"
            elif cmd[:4] == ["gcloud", "storage", "buckets", "describe"]:
                res.stdout = "my-bucket\n"
            elif cmd[:4] == ["gcloud", "compute", "regions", "describe"]:
                res.stdout = region_payload
            else:
                res.stdout = ""
            return res

        with (
            patch("runners.gcloud_runner.shutil.which", return_value="/usr/local/bin/gcloud"),
            patch("runners.gcloud_runner.subprocess.run", side_effect=fake_run),
        ):
            rc = gr.main(
                [
                    "--check-quota",
                    "--region",
                    "us-central1",
                    "--bucket",
                    "gs://my-bucket",
                ]
            )

        assert rc == 0
        out = capsys.readouterr().out
        assert "[PASS] Active account: researcher@example.com" in out
        assert "[PASS] Active project: glasschain-gcp-proj" in out
        assert "[PASS] API enabled:    aiplatform.googleapis.com" in out
        assert "[PASS] GCS bucket:     gs://my-bucket" in out
        assert "[PASS] NVIDIA_L4_GPUS" in out
        assert "[WARN] NVIDIA_A100_GPUS" in out

    def test_sync_and_update_web_index(self, tmp_path: Path) -> None:
        local_dir = tmp_path / "runs"
        web_index = tmp_path / "benchmark_index.json"
        manifest_file = local_dir / "qwen25-1.5b-instruct" / "arithmetic_n20_s42" / "manifest.json"

        calls: list[list[str]] = []

        def fake_subprocess(cmd: list[str], **_kwargs: Any) -> MagicMock:
            calls.append(cmd)
            if cmd[:3] == ["gcloud", "storage", "rsync"]:
                manifest_file.parent.mkdir(parents=True, exist_ok=True)
                manifest_file.write_text('{"schema_version": "2.0.0"}', encoding="utf-8")
            res = MagicMock()
            res.returncode = 0
            return res

        with (
            patch("runners.gcloud_runner.shutil.which", side_effect=lambda name: f"/usr/bin/{name}"),
            patch("runners.gcloud_runner.subprocess.run", side_effect=fake_subprocess),
        ):
            rc = gr.main(
                [
                    "--sync",
                    "--bucket",
                    "gs://my-bucket",
                    "--local-dir",
                    str(local_dir),
                    "--update-web-index",
                    "--web-index-path",
                    str(web_index),
                ]
            )

        assert rc == 0
        assert len(calls) == 3
        assert calls[0] == ["gcloud", "storage", "rsync", "-r", "gs://my-bucket/glasschain", str(local_dir)]
        assert calls[1] == ["/usr/bin/glasschain", "validate-manifest", str(manifest_file)]
        assert calls[2] == [
            "/usr/bin/glasschain",
            "compare",
            str(manifest_file),
            "--output-index",
            str(web_index),
        ]
