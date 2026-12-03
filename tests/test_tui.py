"""Headless Textual pilot tests for the GlassChain TUI workbench."""

from __future__ import annotations

import asyncio
from pathlib import Path

from textual.widgets import Input, Select, Static

from cot_faithfulness.banner import TAGLINE
from cot_faithfulness.tui import GlassChainApp, build_launch_plan, discover_manifests
from cot_faithfulness.tui.screens import (
    CircuitsView,
    CloudGpuView,
    ComputeView,
    CredentialsModal,
    LoadManifestModal,
    ModelRegistryModal,
    PairsView,
)
from cot_faithfulness.tui.widgets import CircuitToggleCard, PatchingHeatmapWidget, TopNavBar

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_discover_manifests_loads_web_benchmark_index() -> None:
    """Auto-discovery finds the audited benchmark_index.json runs inside the repo."""
    runs = discover_manifests(base_dir=REPO_ROOT)
    assert len(runs) >= 3
    model_keys = {m.provenance.model_key for _, m in runs}
    assert "gemma2-2b" in model_keys


def test_build_launch_plan_backends_and_cost_estimates() -> None:
    """Cloud GPU planner generates accurate commands and auto-tiers VRAM."""
    p_vertex = build_launch_plan(
        backend="gcp_vertex",
        model="gemma2-2b-it",
        task="arithmetic",
        n_pairs=200,
        gpu_tier="auto",
        gcs_bucket="gs://glasschain-test",
    )
    assert "runners/gcloud_runner.py --mode vertex" in p_vertex.command_str
    assert "--model gemma2-2b-it" in p_vertex.command_str
    assert "--bucket gs://glasschain-test" in p_vertex.command_str
    assert p_vertex.requires_hf_auth is True
    assert p_vertex.est_minutes > 0
    assert p_vertex.est_usd > 0

    p_spot = build_launch_plan(
        backend="gcp_spot",
        model="qwen25-7b-instruct",
        task="both",
        n_pairs=500,
        gpu_tier="auto",
    )
    assert "runners/gcloud_runner.py --mode gce" in p_spot.command_str
    assert "--spot" in p_spot.command_str
    assert "--all-tasks" in p_spot.command_str
    assert p_spot.gpu_flag == "a100-40gb"
    assert p_spot.requires_hf_auth is False

    p_modal = build_launch_plan(
        backend="modal",
        model="all-core",
        task="hint_mcq",
        n_pairs=20,
        gpu_tier="l4",
    )
    assert "modal run runners/modal_runner.py" in p_modal.command_str
    assert "--all-core" in p_modal.command_str
    assert "--gpu L4" in p_modal.command_str

    p_colab = build_launch_plan(
        backend="colab",
        model="gemma2-2b-it",
        task="arithmetic",
        n_pairs=200,
    )
    assert "runners/colab_runner.py" in p_colab.command_str
    assert "--model gemma2-2b-it" in p_colab.command_str
    assert p_colab.est_usd == 0.0

    p_ssh = build_launch_plan(
        backend="ssh",
        model="qwen25-7b-instruct",
        task="hint_mcq",
        n_pairs=500,
        device="cuda",
        ssh_host="alice@cluster.edu",
    )
    assert "ssh alice@cluster.edu" in p_ssh.command_str
    assert "--device cuda" in p_ssh.command_str
    assert p_ssh.est_usd == 0.0

    p_local = build_launch_plan(
        backend="local",
        model="gpt2-small",
        task="arithmetic",
        n_pairs=20,
        device="mps",
    )
    assert "glasschain run --model gpt2-small" in p_local.command_str
    assert "--device mps" in p_local.command_str
    assert p_local.est_usd == 0.0


def test_tui_end_to_end_navigation_theme_and_views() -> None:
    """Exercise all 4 views, 27+10 toggle, Pairs, Circuits heatmap, Cloud launcher, modals, theme, and quit."""

    async def _run() -> None:
        app = GlassChainApp(base_dir=REPO_ROOT)
        async with app.run_test(size=(130, 38)) as pilot:
            await pilot.pause()

            # 1. Boots cleanly on Studio in Obsidian Dark theme with bold ASCII wordmark & tagline
            assert app.active_view == "studio"
            assert app.theme == "glasschain-dark"
            hero_text = str(app.query_one("#studio-hero", Static).render())
            assert "██████╗" in hero_text
            assert TAGLINE in hero_text
            nav_text = str(app.query_one("#top-nav", TopNavBar).render())
            assert "Compute" in nav_text
            assert "Cloud GPU" not in nav_text

            # Space toggles CircuitToggleCard between Faithful (27) and Shortcut (37)
            card = app.query_one("#circuit-toggle-card", CircuitToggleCard)
            assert card.mode == "faithful"
            assert "Answer: 27" in str(card.render())

            await pilot.press("space")
            await pilot.pause()
            assert card.mode == "shortcut"
            assert "Answer: 37" in str(card.render())

            await pilot.press("space")
            await pilot.pause()
            assert card.mode == "faithful"

            # 2. Switch to [2] Pairs Explorer: n/p, Tab, f, r
            await pilot.press("2")
            await pilot.pause()
            assert app.active_view == "pairs"
            pairs_view = app.query_one("#view-pairs", PairsView)
            assert pairs_view.task_name == "arithmetic"
            assert pairs_view.pair_idx == 0

            await pilot.press("n")
            await pilot.pause()
            assert pairs_view.pair_idx == 1

            await pilot.press("p")
            await pilot.pause()
            assert pairs_view.pair_idx == 0

            await pilot.press("tab")
            await pilot.pause()
            assert pairs_view.task_name == "hint_mcq"

            await pilot.press("f")
            await pilot.pause()
            assert pairs_view.corruption_filter is not None

            seed_before = pairs_view.current_seed
            await pilot.press("r")
            await pilot.pause()
            assert pairs_view.current_seed != seed_before

            # 3. Switch to [3] Circuits Lab: real benchmark_index.json loaded, heatmap arrow nav updates inspector
            await pilot.press("3")
            await pilot.pause()
            assert app.active_view == "circuits"
            circuits_view = app.query_one("#view-circuits", CircuitsView)
            assert len(circuits_view.runs) >= 3

            heatmap = app.query_one("#patching-heatmap", PatchingHeatmapWidget)
            init_coord = (heatmap.selected_layer, heatmap.selected_head)
            inspector = app.query_one("#head-inspector-card", Static)
            assert f"L{init_coord[0]}H{init_coord[1]}" in str(inspector.render())

            # Navigate heatmap with arrow keys and confirm inspector updates
            h_key = "left" if init_coord[1] > 0 else "right"
            v_key = "up" if init_coord[0] > 0 else "down"
            await pilot.press(h_key)
            await pilot.pause()
            await pilot.press(v_key)
            await pilot.pause()
            after_nav = (heatmap.selected_layer, heatmap.selected_head)
            assert after_nav != init_coord
            assert f"L{after_nav[0]}H{after_nav[1]}" in str(inspector.render())

            # Toggle traces mode (v) and back
            await pilot.press("v")
            await pilot.pause()
            assert circuits_view.show_traces is True
            await pilot.press("v")
            await pilot.pause()
            assert circuits_view.show_traces is False

            # Cycle loaded run (m)
            run_idx_before = circuits_view.active_run_idx
            await pilot.press("m")
            await pilot.pause()
            assert circuits_view.active_run_idx != run_idx_before

            # 4. Switch to [4] Cloud GPU Launcher: live updates command & cost across GCP / Modal / Colab / Local
            await pilot.press("4")
            await pilot.pause()
            assert app.active_view == "cloud"
            cloud_view = app.query_one("#view-cloud", CloudGpuView)
            assert "gcloud_runner.py --mode vertex" in cloud_view.current_plan.command_str

            await pilot.click("#pill-backend-gcp_spot")
            cloud_view.query_one("#sel-model", Select).value = "qwen25-7b-instruct"
            await pilot.click("#pill-pairs-500")
            cloud_view.query_one("#inp-gcs-bucket", Input).value = "gs://my-bucket"
            await pilot.pause()

            assert "gcloud_runner.py --mode gce" in cloud_view.current_plan.command_str
            assert "--spot" in cloud_view.current_plan.command_str
            assert "--model qwen25-7b-instruct" in cloud_view.current_plan.command_str
            assert "--n-pairs 500" in cloud_view.current_plan.command_str
            assert "--bucket gs://my-bucket" in cloud_view.current_plan.command_str
            assert cloud_view.current_plan.gpu_flag == "a100-40gb"

            # Verify Modal & Google Colab pills switch live cleanly
            await pilot.click("#pill-backend-modal")
            await pilot.pause()
            assert "modal run runners/modal_runner.py" in cloud_view.current_plan.command_str

            await pilot.click("#pill-backend-colab")
            await pilot.pause()
            assert "runners/colab_runner.py" in cloud_view.current_plan.command_str

            # Dry-run preview button works cleanly
            await pilot.click("#btn-cloud-dryrun")
            await pilot.pause()

            # 5. Theme toggle (`t`) flips Obsidian Dark <-> Warm Archival Light cleanly
            await pilot.press("1")
            await pilot.pause()
            assert app.active_view == "studio"

            await pilot.press("t")
            await pilot.pause()
            assert app.theme == "glasschain-light"

            await pilot.press("t")
            await pilot.pause()
            assert app.theme == "glasschain-dark"

            # 6. Modals open & dismiss cleanly
            app.action_open_models()
            await pilot.pause()
            assert isinstance(app.screen, ModelRegistryModal)
            await pilot.press("escape")
            await pilot.pause()

            app.action_load_manifest()
            await pilot.pause()
            assert isinstance(app.screen, LoadManifestModal)
            await pilot.press("escape")
            await pilot.pause()

            app.action_open_credentials_force()
            await pilot.pause()
            assert isinstance(app.screen, CredentialsModal)
            await pilot.press("escape")
            await pilot.pause()

            # 7. `q` exits cleanly
            await pilot.press("q")
            await pilot.pause()

    asyncio.run(_run())


def test_tui_responsive_resize_small_to_fullscreen_no_cutoff() -> None:
    """Verify starting in a narrow terminal and expanding to fullscreen restores full layout cleanly."""

    async def _run() -> None:
        app = GlassChainApp(base_dir=REPO_ROOT)
        async with app.run_test(size=(84, 24)) as pilot:
            await pilot.pause()
            # Starts narrow -> stacked responsive class enabled
            assert app.screen.has_class("narrow")
            assert CloudGpuView is ComputeView

            # Switch to fullscreen (172x48) -> narrow removed, full ASCII wordmark & wide schematic restored!
            await pilot.resize_terminal(172, 48)
            await pilot.pause()
            assert not app.screen.has_class("narrow")
            hero_wide = str(app.query_one("#studio-hero", Static).render())
            assert "██████╗" in hero_wide
            assert TAGLINE in hero_wide
            card_wide = str(app.query_one("#circuit-toggle-card", CircuitToggleCard).render())
            assert "┌───────────┐" in card_wide

            # Verify Compute view also resizes cleanly between wide and narrow
            await pilot.press("4")
            await pilot.pause()
            await pilot.click("#pill-backend-ssh")
            await pilot.pause()
            compute = app.query_one("#view-cloud", ComputeView)
            assert "ssh " in compute.current_plan.command_str

            await pilot.resize_terminal(84, 24)
            await pilot.pause()
            assert app.screen.has_class("narrow")

            await pilot.resize_terminal(160, 44)
            await pilot.pause()
            assert not app.screen.has_class("narrow")

    asyncio.run(_run())
