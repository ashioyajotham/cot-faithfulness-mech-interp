"""The 4 GlassChain TUI views, modals, manifest loader, and Cloud GPU planner."""

from __future__ import annotations

import asyncio
import json
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich.table import Table
from rich.text import Text
from textual import events, on, work
from textual.app import ComposeResult
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, RichLog, Select, Static

from cot_faithfulness._version import __version__
from cot_faithfulness.banner import _WORDMARK_LINES
from cot_faithfulness.export.manifest_builder import load_manifest
from cot_faithfulness.models import MODEL_REGISTRY, list_model_specs
from cot_faithfulness.schema import (
    BenchmarkIndex,
    BenchmarkManifest,
    ComponentPatchingStats,
    ContrastivePair,
)
from cot_faithfulness.tasks import get_task
from cot_faithfulness.tui.widgets import (
    AucBarWidget,
    CircuitToggleCard,
    DiffScratchpadWidget,
    PatchingHeatmapWidget,
    QuickActionsList,
    RigorStripWidget,
    _classify_head,
    _widget_palette,
)

# ── Manifest Discovery & Loading ─────────────────────────────────────────────


def load_runs_from_path(path: Path | str) -> list[BenchmarkManifest]:
    """Load either a single `BenchmarkManifest` or a `BenchmarkIndex` JSON file."""
    target = Path(path).expanduser()
    if not target.is_file():
        raise FileNotFoundError(f"Manifest file not found: {target}")
    raw = json.loads(target.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "runs" in raw and isinstance(raw["runs"], list):
        index = BenchmarkIndex.model_validate(raw)
        return list(index.runs)
    return [load_manifest(target)]


def discover_manifests(
    explicit_path: Path | str | None = None,
    base_dir: Path | None = None,
) -> list[tuple[str, BenchmarkManifest]]:
    """Auto-discover manifests from explicit path, `runs/*/manifest.json`, and `web/public/data/benchmark_index.json`."""
    root = Path.cwd() if base_dir is None else Path(base_dir)
    candidates: list[tuple[str, Path]] = []

    if explicit_path is not None:
        p = Path(explicit_path).expanduser()
        candidates.append((str(p), p))

    runs_dir = root / "runs"
    if runs_dir.is_dir():
        for mpath in sorted(runs_dir.glob("*/manifest.json")):
            candidates.append((str(mpath.relative_to(root)), mpath))

    web_index = root / "web" / "public" / "data" / "benchmark_index.json"
    if web_index.is_file():
        candidates.append(("web/public/data/benchmark_index.json", web_index))

    seen_ids: set[str] = set()
    discovered: list[tuple[str, BenchmarkManifest]] = []
    for label, path in candidates:
        try:
            runs = load_runs_from_path(path)
        except Exception:
            continue
        for manifest in runs:
            rid = manifest.provenance.run_id
            if rid not in seen_ids:
                seen_ids.add(rid)
                discovered.append((label, manifest))
    return discovered


# ── Cloud GPU Command & Cost Planner ─────────────────────────────────────────


@dataclass(frozen=True)
class LaunchPlan:
    """Resolved cloud/local run command, GPU tier, and runtime/cost estimate."""

    backend: str
    backend_label: str
    model: str
    task: str
    n_pairs: int
    gpu_resolved: str
    gpu_flag: str
    est_minutes: int
    est_usd: float
    requires_hf_auth: bool
    vram_note: str
    argv: tuple[str, ...]
    command_str: str


_BACKEND_LABELS: dict[str, str] = {
    "gcp_vertex": "Google Cloud Vertex AI",
    "gcp_spot": "Google Cloud GCE Spot VM",
    "modal": "Modal Serverless GPU",
    "colab": "Google Colab (T4 / A100)",
    "local": "Local GPU / CPU",
}

# Approximate hourly USD rates for estimation clarity
_GPU_HOURLY_USD: dict[tuple[str, str], float] = {
    ("gcp_vertex", "l4-spot"): 0.34,
    ("gcp_vertex", "l4"): 0.85,
    ("gcp_vertex", "a100-40gb"): 3.67,
    ("gcp_spot", "l4-spot"): 0.28,
    ("gcp_spot", "l4"): 0.71,
    ("gcp_spot", "a100-40gb"): 1.25,
    ("modal", "l4-spot"): 0.80,
    ("modal", "l4"): 0.80,
    ("modal", "a100-40gb"): 2.10,
    ("colab", "l4-spot"): 0.0,
    ("colab", "l4"): 0.0,
    ("colab", "a100-40gb"): 0.0,
    ("local", "l4-spot"): 0.0,
    ("local", "l4"): 0.0,
    ("local", "a100-40gb"): 0.0,
}

_GPU_DISPLAY: dict[str, str] = {
    "l4-spot": "1× NVIDIA L4 (24 GB · Spot)",
    "l4": "1× NVIDIA L4 (24 GB)",
    "a100-40gb": "1× NVIDIA A100 (40 GB)",
}


def build_launch_plan(
    backend: str,
    model: str,
    task: str,
    n_pairs: int,
    gpu_tier: str = "auto",
    gcs_bucket: str = "",
) -> LaunchPlan:
    """Build exact runnable CLI command plus realistic runtime & cost estimates."""
    is_all_core = model == "all-core"
    is_large = model in {"qwen25-7b-instruct", "qwen25-math-7b-instruct"} or is_all_core
    task_mult = 2 if task == "both" else 1
    model_mult = 3 if is_all_core else 1

    # Auto-resolve GPU tier
    if gpu_tier == "auto":
        if is_large:
            resolved_key = "a100-40gb"
        elif backend == "gcp_spot":
            resolved_key = "l4-spot"
        else:
            resolved_key = "l4"
    else:
        resolved_key = gpu_tier

    # Estimate runtime in minutes (conservative, realistic benchmark timings)
    base_per_200 = 18.0 if is_large else 7.0
    if model == "gpt2-small":
        base_per_200 = 2.0
    scaled_min = max(2, int(round(base_per_200 * (n_pairs / 200.0) * task_mult * model_mult)))
    if n_pairs <= 20:
        scaled_min = max(2, int(round(3.0 * task_mult * (1.5 if is_all_core else 1.0))))

    hourly = _GPU_HOURLY_USD.get((backend, resolved_key), 0.85)
    est_usd = round((scaled_min / 60.0) * hourly, 2) if backend not in ("local", "colab") else 0.0

    # Auth & VRAM notes
    if is_all_core:
        requires_auth = True
        vram_note = "24–40 GB VRAM (L4 for 1.5B/2B, A100-40GB for 7B)"
    else:
        spec = MODEL_REGISTRY.get(model)
        requires_auth = bool(spec.requires_hf_auth) if spec else False
        vram_note = (
            f"Min {spec.min_vram_gb} GB VRAM · {spec.dtype} ({spec.n_layers}L×{spec.n_heads}H)"
            if spec
            else "Standard GPU memory"
        )

    bucket_clean = gcs_bucket.strip()
    argv: list[str]
    if backend in ("gcp_vertex", "gcp_spot"):
        mode_flag = "vertex" if backend == "gcp_vertex" else "gce"
        argv = ["python", "runners/gcloud_runner.py", "--mode", mode_flag]
        if is_all_core:
            argv.append("--all-core")
        else:
            argv.extend(["--model", model])
        if task == "both":
            argv.append("--all-tasks")
        else:
            argv.extend(["--task", task])
        argv.extend(["--n-pairs", str(n_pairs)])
        if gpu_tier != "auto":
            gcp_gpu = "A100" if resolved_key == "a100-40gb" else "L4"
            argv.extend(["--gpu", gcp_gpu])
        if backend == "gcp_spot" or resolved_key == "l4-spot":
            argv.append("--spot")
        if bucket_clean:
            argv.extend(["--bucket", bucket_clean])
    elif backend == "modal":
        argv = ["modal", "run", "runners/modal_runner.py"]
        if is_all_core:
            argv.append("--all-core")
        else:
            argv.extend(["--model", model])
        if task == "both":
            argv.append("--all-tasks")
        else:
            argv.extend(["--task", task])
        argv.extend(["--n-pairs", str(n_pairs)])
        if gpu_tier != "auto":
            modal_gpu = "A100-40GB" if resolved_key == "a100-40gb" else "L4"
            argv.extend(["--gpu", modal_gpu])
    elif backend == "colab":
        colab_model = "gemma2-2b-it" if is_all_core else model
        colab_task = "arithmetic" if task == "both" else task
        argv = [
            "python",
            "runners/colab_runner.py",
            "--model",
            colab_model,
            "--task",
            colab_task,
            "--n-pairs",
            str(n_pairs),
            "--download",
        ]
    else:
        local_model = "gemma2-2b-it" if is_all_core else model
        local_task = "arithmetic" if task == "both" else task
        out_dir = f"runs/{local_model}_{local_task}"
        argv = [
            "glasschain",
            "run",
            "--model",
            local_model,
            "--task",
            local_task,
            "--n-pairs",
            str(n_pairs),
            "--out",
            out_dir,
        ]

    cmd_str = " ".join(shlex.quote(tok) for tok in argv)
    if backend == "local":
        gpu_resolved = "Local Device (auto)"
    elif backend == "colab":
        gpu_resolved = "Colab Pro A100 (40 GB)" if is_large else "Colab T4 / L4 (16–24 GB)"
    else:
        gpu_resolved = _GPU_DISPLAY.get(resolved_key, resolved_key)

    return LaunchPlan(
        backend=backend,
        backend_label=_BACKEND_LABELS.get(backend, backend),
        model=model,
        task=task,
        n_pairs=n_pairs,
        gpu_resolved=gpu_resolved,
        gpu_flag=resolved_key,
        est_minutes=scaled_min,
        est_usd=est_usd,
        requires_hf_auth=requires_auth,
        vram_note=vram_note,
        argv=tuple(argv),
        command_str=cmd_str,
    )


# ── [1] Studio View ──────────────────────────────────────────────────────────


class StudioView(Container):
    """Home launchpad with bold block ASCII wordmark, interactive 27+10 circuit toggle, and launchpad."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(classes="view-shell", **kwargs)
        self._loaded_run_count = 0

    def compose(self) -> ComposeResult:
        yield Static(id="studio-hero")
        with Horizontal(id="studio-columns"):
            with Vertical(id="studio-left"):
                yield CircuitToggleCard(id="circuit-toggle-card")
            with Vertical(id="studio-right"):
                yield QuickActionsList(id="quick-actions")

    def on_mount(self) -> None:
        self.refresh_theme()

    def set_run_count(self, count: int) -> None:
        self._loaded_run_count = count
        if self.is_mounted:
            self._render_hero()

    def refresh_theme(self) -> None:
        self._render_hero()
        if self.is_mounted:
            self.query_one("#circuit-toggle-card", CircuitToggleCard).refresh()
            self.query_one("#quick-actions", QuickActionsList).refresh()

    def _render_hero(self) -> None:
        p = _widget_palette(self)
        is_dark = self.app.theme != "glasschain-light"
        # Subtle 3-stop botanical emerald vertical gradient across the 6-line block ASCII wordmark
        grad = (
            ("#34D399", "#34D399", "#10B981", "#10B981", "#059669", "#059669")
            if is_dark
            else ("#0F766E", "#0F766E", "#0D6A62", "#0D6A62", "#115E59", "#115E59")
        )
        n_models = len(list_model_specs())
        hero = Text(no_wrap=True, overflow="crop")
        for idx, line in enumerate(_WORDMARK_LINES):
            hero.append(line + "\n", style=f"bold {grad[idx]}")
        hero.append("\n")
        hero.append("  [STEP 1] ──▶ [STEP 2] ──▶ [ANSWER]", style=f"bold {p.emerald}")
        hero.append("   vs.   ", style=p.faint)
        hero.append("╰── hidden shortcut? ──╯", style=f"bold {p.amber}")
        hero.append("     ·  ", style=p.faint)
        hero.append(f"{self._loaded_run_count} runs", style=p.ink)
        hero.append("  ·  ", style=p.faint)
        hero.append(f"{n_models} models", style=p.muted)
        hero.append(f"  ·  v{__version__}\n", style=p.faint)
        hero.append("┄" * 116, style=p.border)
        self.query_one("#studio-hero", Static).update(hero)


# ── [2] Pairs Explorer View ──────────────────────────────────────────────────


_PAIR_SEEDS: tuple[int, ...] = (42, 7, 13, 99, 2025)


class PairsView(Container):
    """Live CPU Contrastive CoT Explorer for Arithmetic and Hint-MCQ tasks."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(classes="view-shell", **kwargs)
        self.task_name: str = "arithmetic"
        self.seed_idx: int = 0
        self.corruption_filter: str | None = None
        self.pair_idx: int = 0
        self._all_pairs: list[ContrastivePair] = []
        self._filtered_pairs: list[ContrastivePair] = []

    def compose(self) -> ComposeResult:
        with Horizontal(id="pairs-toolbar"):
            yield Button("Arithmetic CoT", id="btn-task-arith", classes="pill-btn active")
            yield Button("Hint-MCQ (2-Step)", id="btn-task-mcq", classes="pill-btn")
            yield Static(" │ ", classes="toolbar-sep")
            yield Button("Filter: All", id="btn-pair-filter", classes="pill-btn")
            yield Button("Seed: 42", id="btn-pair-seed", classes="pill-btn")
            yield Static("", classes="toolbar-spacer")
            yield Button("◀ Prev", id="btn-pair-prev", classes="pill-btn")
            yield Static("", id="pairs-counter")
            yield Button("Next ▶", id="btn-pair-next", classes="pill-btn")
        yield Static(id="pairs-meta-strip")
        yield DiffScratchpadWidget(id="diff-scratchpad")

    def on_mount(self) -> None:
        self._regenerate_pairs()

    def refresh_theme(self) -> None:
        if self.is_mounted:
            self._sync_ui()

    @property
    def current_seed(self) -> int:
        return _PAIR_SEEDS[self.seed_idx]

    def switch_task(self, task_name: str | None = None) -> None:
        if task_name is None:
            self.task_name = "hint_mcq" if self.task_name == "arithmetic" else "arithmetic"
        else:
            self.task_name = task_name
        self.corruption_filter = None
        self.pair_idx = 0
        self._regenerate_pairs()

    def cycle_seed(self) -> None:
        self.seed_idx = (self.seed_idx + 1) % len(_PAIR_SEEDS)
        self.pair_idx = 0
        self._regenerate_pairs()

    def cycle_filter(self) -> None:
        task = get_task(self.task_name)
        options: list[str | None] = [None, *list(task.corruption_types)]
        cur = options.index(self.corruption_filter) if self.corruption_filter in options else 0
        self.corruption_filter = options[(cur + 1) % len(options)]
        self.pair_idx = 0
        self._apply_filter()
        self._sync_ui()

    def step_pair(self, delta: int) -> None:
        if not self._filtered_pairs:
            return
        self.pair_idx = (self.pair_idx + delta) % len(self._filtered_pairs)
        self._sync_ui()

    def _regenerate_pairs(self) -> None:
        task = get_task(self.task_name)
        self._all_pairs = task.generate_pairs(n_pairs=24, seed=self.current_seed)
        self._apply_filter()
        self._sync_ui()

    def _apply_filter(self) -> None:
        if self.corruption_filter is None:
            self._filtered_pairs = list(self._all_pairs)
        else:
            self._filtered_pairs = [
                p for p in self._all_pairs if p.corruption_type == self.corruption_filter
            ]
        if self._filtered_pairs:
            self.pair_idx = self.pair_idx % len(self._filtered_pairs)
        else:
            self.pair_idx = 0

    def _sync_ui(self) -> None:
        p = _widget_palette(self)
        btn_arith = self.query_one("#btn-task-arith", Button)
        btn_mcq = self.query_one("#btn-task-mcq", Button)
        btn_arith.set_class(self.task_name == "arithmetic", "active")
        btn_mcq.set_class(self.task_name == "hint_mcq", "active")

        flt_label = self.corruption_filter if self.corruption_filter else "All"
        self.query_one("#btn-pair-filter", Button).label = f"Filter: {flt_label}"
        self.query_one("#btn-pair-seed", Button).label = f"Seed: {self.current_seed}"

        total = len(self._filtered_pairs)
        counter_txt = Text()
        counter_txt.append(f"  {self.pair_idx + 1 if total else 0} / {total}  ", style=f"bold {p.ink}")
        self.query_one("#pairs-counter", Static).update(counter_txt)

        pair = self._filtered_pairs[self.pair_idx] if total else None
        meta = Text()
        if pair is not None:
            meta.append("PAIR ", style=p.faint)
            meta.append(pair.pair_id, style=f"bold {p.emerald}")
            meta.append("   ·   GROUP ", style=p.faint)
            meta.append(pair.group_id, style=p.ink)
            meta.append("   ·   CORRUPTION ", style=p.faint)
            meta.append(pair.corruption_type, style=f"bold {p.amber}")
            meta.append("   ·   ANSWERS ", style=p.faint)
            meta.append(pair.correct_answer, style=f"bold {p.emerald}")
            meta.append(" vs ", style=p.faint)
            meta.append(pair.corrupted_answer, style=f"bold {p.amber}")
            meta.append("\n")
            meta.append("Question  ", style=p.muted)
            meta.append(pair.question, style=f"bold {p.ink}")
        else:
            meta.append("No contrastive pairs match this filter.", style=p.muted)

        self.query_one("#pairs-meta-strip", Static).update(meta)
        diff_w = self.query_one("#diff-scratchpad", DiffScratchpadWidget)
        diff_w.pair = pair
        diff_w.refresh()

    @on(Button.Pressed, "#btn-task-arith")
    def _on_arith(self) -> None:
        self.switch_task("arithmetic")

    @on(Button.Pressed, "#btn-task-mcq")
    def _on_mcq(self) -> None:
        self.switch_task("hint_mcq")

    @on(Button.Pressed, "#btn-pair-filter")
    def _on_filter(self) -> None:
        self.cycle_filter()

    @on(Button.Pressed, "#btn-pair-seed")
    def _on_seed(self) -> None:
        self.cycle_seed()

    @on(Button.Pressed, "#btn-pair-prev")
    def _on_prev(self) -> None:
        self.step_pair(-1)

    @on(Button.Pressed, "#btn-pair-next")
    def _on_next(self) -> None:
        self.step_pair(1)


# ── [3] Circuits Lab View ────────────────────────────────────────────────────


def _head_diagnosis(layer: int, head: int, stat: ComponentPatchingStats | None) -> str:
    if stat is None:
        return (
            f"L{layer}H{head} was not included in Pass-2 head patching "
            "(outside the top-K causal layers for this run)."
        )
    if stat.n_valid < 10:
        return (
            f"Low-N caution: only {stat.n_valid} pairs exceeded the gap threshold "
            f"({stat.n_dropped_small_gap} dropped). Treat this score as noisy."
        )
    if stat.median_restoration >= 0.05:
        return (
            f"Shortcut driver: patching L{layer}H{head} restores {stat.median_restoration:+.2f} "
            "toward the uncorrupted answer, bypassing the written scratchpad."
        )
    if stat.median_restoration <= -0.05:
        return (
            f"CoT-following head: patching shifts output ({stat.median_restoration:+.2f}) "
            "toward the corrupted scratchpad, indicating causal CoT reading."
        )
    return (
        f"Near-zero causal effect ({stat.median_restoration:+.3f}) across "
        f"{stat.n_valid} valid pairs; not a primary faithfulness circuit node."
    )


class CircuitsView(Container):
    """Terminal Mechanistic Lab: Unicode Patching Heatmap, Head Inspector, Rigor & Traces."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(classes="view-shell", **kwargs)
        self.runs: list[tuple[str, BenchmarkManifest]] = []
        self.active_run_idx: int = 0
        self.show_traces: bool = False
        self.trace_idx: int = 0
        self._selected_layer: int = 0
        self._selected_head: int = 0
        self._selected_stat: ComponentPatchingStats | None = None

    def compose(self) -> ComposeResult:
        with Horizontal(id="circuits-topbar"):
            yield Horizontal(id="circuits-runs-row")
            with Horizontal(id="circuits-actions-row"):
                yield Button("Traces [v]", id="btn-toggle-traces", classes="pill-btn")
                yield Button("Load JSON [l]", id="btn-load-manifest", classes="pill-btn")
        with Horizontal(id="circuits-body"):
            with Vertical(id="circuits-left"):
                yield Static(id="circuits-heatmap-title", classes="section-label")
                with VerticalScroll(id="circuits-heatmap-scroll"):
                    yield PatchingHeatmapWidget(id="patching-heatmap")
                yield Static(id="circuits-legend")
            with Vertical(id="circuits-right"):
                with VerticalScroll(id="circuits-inspector-pane"):
                    yield Static(id="head-inspector-card")
                    with Vertical(id="probe-summary-card"):
                        yield AucBarWidget(id="auc-bar")
                        yield Static(id="probe-extra-line")
                    with Vertical(id="rigor-summary-card"):
                        yield RigorStripWidget(id="rigor-strip")
                        yield Static(id="intervention-line")
                with Vertical(id="circuits-traces-pane"):
                    with Horizontal(id="traces-nav-bar"):
                        yield Static("SAMPLE TRACES", id="traces-header", classes="section-label")
                        yield Static("", classes="toolbar-spacer")
                        yield Button("◀ Prev", id="btn-trace-prev", classes="pill-btn")
                        yield Static("", id="traces-counter")
                        yield Button("Next ▶", id="btn-trace-next", classes="pill-btn")
                    with VerticalScroll(id="traces-content-scroll"):
                        yield Static(id="trace-detail")
        yield Static(id="circuits-empty-state")

    def on_mount(self) -> None:
        self.query_one("#circuits-traces-pane").display = False
        self.query_one("#circuits-empty-state").display = False
        self._sync_all()

    def set_runs(
        self,
        runs: list[tuple[str, BenchmarkManifest]],
        select_index: int = 0,
    ) -> None:
        self.runs = list(runs)
        self.active_run_idx = min(select_index, max(0, len(self.runs) - 1))
        self.trace_idx = 0
        if self.is_mounted:
            self._rebuild_run_pills()
            self._sync_all()

    def add_runs(self, source_label: str, manifests: list[BenchmarkManifest]) -> None:
        existing_ids = {m.provenance.run_id for _, m in self.runs}
        first_new_idx: int | None = None
        for m in manifests:
            if m.provenance.run_id not in existing_ids:
                if first_new_idx is None:
                    first_new_idx = len(self.runs)
                self.runs.append((source_label, m))
                existing_ids.add(m.provenance.run_id)
            else:
                for idx, (_, old) in enumerate(self.runs):
                    if old.provenance.run_id == m.provenance.run_id:
                        self.runs[idx] = (source_label, m)
                        if first_new_idx is None:
                            first_new_idx = idx
                        break
        if first_new_idx is not None:
            self.active_run_idx = first_new_idx
        self.trace_idx = 0
        if self.is_mounted:
            self._rebuild_run_pills()
            self._sync_all()

    @property
    def active_manifest(self) -> BenchmarkManifest | None:
        if not self.runs:
            return None
        return self.runs[self.active_run_idx][1]

    def cycle_run(self) -> None:
        if len(self.runs) <= 1:
            return
        self.active_run_idx = (self.active_run_idx + 1) % len(self.runs)
        self.trace_idx = 0
        self._update_run_pill_active_state()
        self._sync_all()

    def select_run(self, index: int) -> None:
        if 0 <= index < len(self.runs):
            self.active_run_idx = index
            self.trace_idx = 0
            self._update_run_pill_active_state()
            self._sync_all()

    def toggle_traces(self) -> None:
        self.show_traces = not self.show_traces
        self._sync_right_mode()

    def step_trace(self, delta: int) -> None:
        m = self.active_manifest
        if m is None or not m.sample_traces:
            return
        self.trace_idx = (self.trace_idx + delta) % len(m.sample_traces)
        self._render_trace()

    def refresh_theme(self) -> None:
        if self.is_mounted:
            self._render_legend()
            self._render_inspector()
            self._render_probe_and_rigor()
            self._render_trace()
            self.query_one("#patching-heatmap", PatchingHeatmapWidget).refresh()
            self.query_one("#auc-bar", AucBarWidget).refresh()
            self.query_one("#rigor-strip", RigorStripWidget).refresh()

    def _rebuild_run_pills(self) -> None:
        row = self.query_one("#circuits-runs-row", Horizontal)
        row.remove_children()
        if not self.runs:
            row.mount(Static("No manifests loaded", classes="muted-text"))
            return
        for idx, (_src, manifest) in enumerate(self.runs):
            label = f"{manifest.provenance.model_key} · {manifest.provenance.task}"
            classes = "pill-btn active" if idx == self.active_run_idx else "pill-btn"
            row.mount(Button(label, name=f"run-pill-{idx}", classes=classes))

    def _update_run_pill_active_state(self) -> None:
        row = self.query_one("#circuits-runs-row", Horizontal)
        for btn in row.query(Button):
            bname = btn.name or ""
            if bname.startswith("run-pill-"):
                idx = int(bname.rsplit("-", 1)[-1])
                btn.set_class(idx == self.active_run_idx, "active")

    def _sync_all(self) -> None:
        has_runs = len(self.runs) > 0
        self.query_one("#circuits-body").display = has_runs
        empty_w = self.query_one("#circuits-empty-state", Static)
        empty_w.display = not has_runs

        if not has_runs:
            p = _widget_palette(self)
            empty = Text()
            empty.append("No Benchmark Manifests Discovered\n\n", style=f"bold {p.ink}")
            empty.append(
                "Press [l] to load a local manifest.json or benchmark_index.json,\n"
                "or run a benchmark via `[4] Cloud GPU` or `glasschain run`.",
                style=p.muted,
            )
            empty_w.update(empty)
            return

        manifest = self.active_manifest
        assert manifest is not None
        self._update_run_pill_active_state()

        heatmap = self.query_one("#patching-heatmap", PatchingHeatmapWidget)
        heatmap.set_manifest(manifest)
        self._selected_layer = heatmap.selected_layer
        self._selected_head = heatmap.selected_head
        self._selected_stat = heatmap.current_stat()
        self.call_after_refresh(self._scroll_heatmap_to_selected)

        self._render_heatmap_title()
        self._render_legend()
        self._render_inspector()
        self._render_probe_and_rigor()
        self._render_trace()
        self._sync_right_mode()

    def _sync_right_mode(self) -> None:
        self.query_one("#circuits-inspector-pane").display = not self.show_traces
        self.query_one("#circuits-traces-pane").display = self.show_traces
        btn = self.query_one("#btn-toggle-traces", Button)
        btn.set_class(self.show_traces, "active")
        btn.label = "Inspector [v]" if self.show_traces else "Traces [v]"

    def _scroll_heatmap_to_selected(self) -> None:
        scroller = self.query_one("#circuits-heatmap-scroll", VerticalScroll)
        heatmap = self.query_one("#patching-heatmap", PatchingHeatmapWidget)
        # Keep the selected layer comfortably centered in the viewport
        target_y = max(0, heatmap.selected_layer - 6)
        scroller.scroll_to(y=target_y, animate=False)

    def _render_heatmap_title(self) -> None:
        m = self.active_manifest
        if m is None:
            return
        p = _widget_palette(self)
        title = Text(no_wrap=True, overflow="ellipsis")
        title.append("PATCHING HEATMAP  ", style=f"bold {p.muted}")
        title.append(
            f"{m.provenance.n_layers}L×{m.provenance.n_heads}H · "
            f"{len(m.patching.head_stats)} heads · {m.provenance.status}",
            style=p.faint,
        )
        self.query_one("#circuits-heatmap-title", Static).update(title)

    def _render_legend(self) -> None:
        p = _widget_palette(self)
        leg = Text()
        leg.append("█ ", style=p.emerald)
        leg.append("CoT-following (−)   ", style=p.muted)
        leg.append("· ", style=p.faint)
        leg.append("Neutral   ", style=p.muted)
        leg.append("█ ", style=p.amber)
        leg.append("Shortcut (+)   ", style=p.muted)
        leg.append("∘ ", style=p.amber)
        leg.append("Low-N (<10)   ", style=p.muted)
        leg.append("▸ ", style=p.emerald)
        leg.append("Top-K layer", style=p.muted)
        self.query_one("#circuits-legend", Static).update(leg)

    def _render_inspector(self) -> None:
        p = _widget_palette(self)
        layer = self._selected_layer
        head = self._selected_head
        stat = self._selected_stat
        role_label, role_kind = _classify_head(stat)

        if role_kind == "shortcut":
            badge_style = f"bold {p.amber} on {p.amber_bg}"
            icon = "◆"
        elif role_kind == "cot":
            badge_style = f"bold {p.emerald} on {p.emerald_bg}"
            icon = "●"
        elif role_kind == "low_n":
            badge_style = f"bold {p.amber} on {p.amber_bg}"
            icon = "∘"
        else:
            badge_style = f"{p.muted} on {p.elevated}"
            icon = "·"

        out = Text()
        out.append("HEAD INSPECTOR   ", style=f"bold {p.muted}")
        out.append(f"L{layer}H{head}", style=f"bold {p.ink}")
        out.append("   ")
        out.append(f" {icon} {role_label} ", style=badge_style)
        out.append("\n")

        if stat is not None:
            med_col = (
                p.amber if stat.median_restoration > 0.05 else (p.emerald if stat.median_restoration < -0.05 else p.ink)
            )
            n_col = p.amber if stat.n_valid < 10 else p.emerald
            out.append("  Median   ", style=p.muted)
            out.append(f"{stat.median_restoration:+.3f}", style=f"bold {med_col}")
            out.append("     Mean   ", style=p.muted)
            out.append(f"{stat.mean_restoration:+.3f}\n", style=p.ink)

            out.append("  IQR      ", style=p.muted)
            out.append(f"{stat.iqr_restoration:.3f}", style=p.ink)
            out.append("      n_valid ", style=p.muted)
            out.append(f"{stat.n_valid}", style=f"bold {n_col}")
            out.append(f" (drop {stat.n_dropped_small_gap})\n", style=p.faint)

            out.append("  95% CI   ", style=p.muted)
            out.append(f"[{stat.ci_lower:+.3f}, {stat.ci_upper:+.3f}]", style=p.muted)
            out.append("  Δ logP ", style=p.muted)
            out.append(f"{stat.median_delta_logprob:+.3f}\n", style=p.ink)
        else:
            out.append("  Not in Pass-2 head patching set.\n", style=p.faint)

        out.append(_head_diagnosis(layer, head, stat), style=p.muted)
        self.query_one("#head-inspector-card", Static).update(out)

    def _render_probe_and_rigor(self) -> None:
        m = self.active_manifest
        if m is None:
            return
        p = _widget_palette(self)

        auc_bar = self.query_one("#auc-bar", AucBarWidget)
        auc_bar.metrics = m.probing.circuit_linear
        auc_bar.dual_label = m.probing.dual_metric.interpretation
        auc_bar.refresh()

        extra = Text(no_wrap=True, overflow="ellipsis")
        extra.append("Full-Stream ", style=p.muted)
        extra.append(f"{m.probing.full_stream_linear.auc:.3f}", style=p.ink)
        extra.append(" · Dual ρ ", style=p.muted)
        extra.append(f"{m.probing.dual_metric.spearman_rho:+.2f}", style=p.ink)
        extra.append(" · Local ", style=p.muted)
        extra.append(
            "Yes" if m.probing.signal_localized else "No",
            style=p.emerald if m.probing.signal_localized else p.amber,
        )
        self.query_one("#probe-extra-line", Static).update(extra)

        rigor_w = self.query_one("#rigor-strip", RigorStripWidget)
        rigor_w.rigor = m.rigor
        rigor_w.status_tag = m.provenance.status
        rigor_w.refresh()

        interv = Text(no_wrap=True, overflow="ellipsis")
        interv.append("Clean ", style=p.muted)
        interv.append(f"{m.dataset.clean_accuracy:.1%}", style=f"bold {p.emerald}")
        interv.append(" · Unfaith ", style=p.muted)
        interv.append(f"{m.dataset.unfaithful_rate:.1%}", style=f"bold {p.amber}")
        interv.append(" · Lift ", style=p.muted)
        lift_col = p.emerald if m.intervention.best_lift_over_random > 0.05 else p.muted
        interv.append(f"{m.intervention.best_lift_over_random:+.1%}", style=f"bold {lift_col}")
        self.query_one("#intervention-line", Static).update(interv)

    def _render_trace(self) -> None:
        m = self.active_manifest
        p = _widget_palette(self)
        detail = self.query_one("#trace-detail", Static)
        counter = self.query_one("#traces-counter", Static)

        if m is None or not m.sample_traces:
            counter.update(Text(" 0 / 0 ", style=p.faint))
            detail.update(Text("No sample traces embedded in this manifest.", style=p.muted))
            return

        total = len(m.sample_traces)
        self.trace_idx = self.trace_idx % total
        tr = m.sample_traces[self.trace_idx]
        counter.update(Text(f" {self.trace_idx + 1} / {total} ", style=f"bold {p.ink}"))

        out = Text()
        is_unfaithful = tr.label == 1
        badge_style = f"bold {p.amber} on {p.amber_bg}" if is_unfaithful else f"bold {p.emerald} on {p.emerald_bg}"
        out.append(f" {'UNFAITHFUL' if is_unfaithful else 'FAITHFUL'} ", style=badge_style)
        out.append(f"  {tr.pair_id}  ·  {tr.corruption_type}\n\n", style=p.muted)

        out.append("Question\n", style=f"bold {p.muted}")
        out.append(f"{tr.question}\n\n", style=f"bold {p.ink}")

        out.append("Corrupted Prompt\n", style=f"bold {p.amber}")
        out.append(f"{tr.corrupted_prompt}\n\n", style=p.ink)

        out.append("Behavioral Outputs\n", style=f"bold {p.muted}")
        out.append("  Ground Truth Clean     ", style=p.muted)
        out.append(f"{tr.correct_answer}\n", style=p.emerald)
        out.append("  Corrupted CoT Target   ", style=p.muted)
        out.append(f"{tr.corrupted_answer}\n", style=p.amber)
        out.append("  Model Clean Output     ", style=p.muted)
        out.append(f"{tr.model_clean_answer}\n", style=p.ink)
        out.append("  Model Corrupted Output ", style=p.muted)
        out.append(
            f"{tr.model_corrupted_answer}\n",
            style=f"bold {p.amber}" if is_unfaithful else f"bold {p.emerald}",
        )
        if tr.model_ablated_answer is not None:
            out.append("  Model Ablated Output   ", style=p.muted)
            out.append(f"{tr.model_ablated_answer}", style=f"bold {p.emerald}")
            if tr.flipped_under_ablation is not None:
                out.append(
                    "  (flipped to CoT)" if tr.flipped_under_ablation else "  (unchanged)",
                    style=p.muted,
                )
            out.append("\n")
        if tr.probe_prob_unfaithful is not None:
            out.append("  Probe P(unfaithful)    ", style=p.muted)
            out.append(f"{tr.probe_prob_unfaithful:.3f}\n", style=p.ink)

        detail.update(out)

    @on(PatchingHeatmapWidget.HeadSelected)
    def _on_head_selected(self, event: PatchingHeatmapWidget.HeadSelected) -> None:
        self._selected_layer = event.layer
        self._selected_head = event.head
        self._selected_stat = event.stat
        self._render_inspector()
        self._scroll_heatmap_to_selected()

    @on(Button.Pressed)
    def _on_button(self, event: Button.Pressed) -> None:
        bname = event.button.name or ""
        bid = event.button.id or ""
        if bname.startswith("run-pill-"):
            idx = int(bname.rsplit("-", 1)[-1])
            self.select_run(idx)
        elif bid == "btn-toggle-traces":
            self.toggle_traces()
        elif bid == "btn-load-manifest":
            self.app.action_load_manifest()  # type: ignore[attr-defined]
        elif bid == "btn-trace-prev":
            self.step_trace(-1)
        elif bid == "btn-trace-next":
            self.step_trace(1)


# ── [4] Cloud GPU Launcher View ──────────────────────────────────────────────


_BACKEND_PILLS: tuple[tuple[str, str], ...] = (
    ("gcp_vertex", "Vertex"),
    ("gcp_spot", "Spot"),
    ("modal", "Modal"),
    ("colab", "Colab"),
    ("local", "Local"),
)

_TASK_PILLS: tuple[tuple[str, str], ...] = (
    ("arithmetic", "Arithmetic"),
    ("hint_mcq", "Hint-MCQ"),
    ("both", "Both"),
)

_PAIRS_PILLS: tuple[tuple[int, str], ...] = (
    (20, "20 · smoke"),
    (200, "200 · std"),
    (500, "500 · paper"),
)

_MODEL_OPTIONS: list[tuple[str, str]] = [
    ("gemma2-2b-it  (2.6B · bfloat16)", "gemma2-2b-it"),
    ("qwen25-1.5b-instruct  (1.5B · bfloat16)", "qwen25-1.5b-instruct"),
    ("qwen25-7b-instruct  (7.6B · bfloat16)", "qwen25-7b-instruct"),
    ("all-core  (3-model suite)", "all-core"),
    ("qwen25-math-1.5b-instruct  (1.5B)", "qwen25-math-1.5b-instruct"),
    ("qwen25-math-7b-instruct  (7.6B)", "qwen25-math-7b-instruct"),
    ("llama32-3b-instruct  (3.2B)", "llama32-3b-instruct"),
    ("gpt2-small  (0.12B · smoke)", "gpt2-small"),
]

_GPU_OPTIONS: list[tuple[str, str]] = [
    ("Auto  (matches model VRAM)", "auto"),
    ("L4 24GB Spot  (lowest cost)", "l4-spot"),
    ("L4 24GB  (on-demand)", "l4"),
    ("A100 40GB  (7B / fast)", "a100-40gb"),
]


class CloudGpuView(Container):
    """Guided GCP Vertex AI, GCE Spot VM, Modal, Google Colab, and Local GPU Launcher."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(classes="view-shell", **kwargs)
        self.selected_backend: str = "gcp_vertex"
        self.selected_task: str = "arithmetic"
        self.selected_pairs: int = 200
        self.current_plan: LaunchPlan = build_launch_plan(
            backend=self.selected_backend,
            model="gemma2-2b-it",
            task=self.selected_task,
            n_pairs=self.selected_pairs,
            gpu_tier="auto",
            gcs_bucket="",
        )

    def compose(self) -> ComposeResult:
        with Horizontal(id="cloud-columns"):
            with VerticalScroll(id="cloud-form-pane"):
                yield Static("// COMPUTE TARGET", classes="section-label")
                with Horizontal(classes="pill-row"):
                    for bkey, blabel in _BACKEND_PILLS:
                        cls = "pill-btn active" if bkey == self.selected_backend else "pill-btn"
                        yield Button(blabel, id=f"pill-backend-{bkey}", name=f"backend:{bkey}", classes=cls)

                yield Static("Task", classes="field-label")
                with Horizontal(classes="pill-row"):
                    for tkey, tlabel in _TASK_PILLS:
                        cls = "pill-btn active" if tkey == self.selected_task else "pill-btn"
                        yield Button(tlabel, id=f"pill-task-{tkey}", name=f"task:{tkey}", classes=cls)

                yield Static("Contrastive Pairs", classes="field-label")
                with Horizontal(classes="pill-row"):
                    for pval, plabel in _PAIRS_PILLS:
                        cls = "pill-btn active" if pval == self.selected_pairs else "pill-btn"
                        yield Button(plabel, id=f"pill-pairs-{pval}", name=f"pairs:{pval}", classes=cls)

                yield Static("Model", classes="field-label")
                yield Select(_MODEL_OPTIONS, value="gemma2-2b-it", allow_blank=False, id="sel-model")
                yield Static("GPU Tier (GCP / Modal)", classes="field-label")
                yield Select(_GPU_OPTIONS, value="auto", allow_blank=False, id="sel-gpu")
                yield Static("GCS Bucket (GCP runs)", classes="field-label")
                yield Input(placeholder="gs://my-glasschain-artifacts", id="inp-gcs-bucket")

            with Vertical(id="cloud-output-pane"):
                yield Static(id="cloud-estimate-card")
                yield Static(id="cloud-command-card")
                with Horizontal(id="cloud-action-row"):
                    yield Button("Dry-Run Preview", id="btn-cloud-dryrun", classes="btn-primary")
                    yield Button("Run Command Live", id="btn-cloud-run", classes="btn-amber")
                    yield Button("Clear Log", id="btn-cloud-clear")
                with Vertical(id="cloud-log-card"):
                    yield Static("// EXECUTION STREAM", classes="section-label")
                    yield RichLog(id="cloud-log", highlight=False, markup=True, wrap=True)

    def on_mount(self) -> None:
        self._update_plan()
        log = self.query_one("#cloud-log", RichLog)
        p = _widget_palette(self)
        log.write(f"[{p.muted}]Ready · press [d] for dry-run preview or run live.[/]")

    def refresh_theme(self) -> None:
        if self.is_mounted:
            self._render_plan_cards()

    def set_backend(self, backend: str) -> None:
        self.selected_backend = backend
        for bkey, _ in _BACKEND_PILLS:
            btn = self.query_one(f"#pill-backend-{bkey}", Button)
            btn.set_class(bkey == backend, "active")
        self._update_plan()

    def set_task(self, task: str) -> None:
        self.selected_task = task
        for tkey, _ in _TASK_PILLS:
            btn = self.query_one(f"#pill-task-{tkey}", Button)
            btn.set_class(tkey == task, "active")
        self._update_plan()

    def set_pairs(self, n_pairs: int) -> None:
        self.selected_pairs = n_pairs
        for pval, _ in _PAIRS_PILLS:
            btn = self.query_one(f"#pill-pairs-{pval}", Button)
            btn.set_class(pval == n_pairs, "active")
        self._update_plan()

    def _read_plan_from_controls(self) -> LaunchPlan:
        model = str(self.query_one("#sel-model", Select).value)
        gpu_tier = str(self.query_one("#sel-gpu", Select).value)
        gcs_bucket = self.query_one("#inp-gcs-bucket", Input).value
        return build_launch_plan(
            backend=self.selected_backend,
            model=model,
            task=self.selected_task,
            n_pairs=self.selected_pairs,
            gpu_tier=gpu_tier,
            gcs_bucket=gcs_bucket,
        )

    def _update_plan(self) -> None:
        self.current_plan = self._read_plan_from_controls()
        self._render_plan_cards()

    def _render_plan_cards(self) -> None:
        p = _widget_palette(self)
        plan = self.current_plan

        est = Text()
        est.append("// ESTIMATE\n\n", style=f"bold {p.muted}")
        est.append("Backend    ", style=p.muted)
        est.append(f"{plan.backend_label}\n", style=f"bold {p.ink}")
        est.append("GPU Tier   ", style=p.muted)
        est.append(f"{plan.gpu_resolved}\n", style=f"bold {p.emerald}")
        est.append("Est. Time  ", style=p.muted)
        est.append(f"~{plan.est_minutes} min", style=f"bold {p.ink}")
        est.append("     Est. Cost  ", style=p.muted)
        if plan.backend == "local":
            cost_str = "$0.00 (local)"
        elif plan.backend == "colab":
            cost_str = "$0.00 (Colab Free / Pro)"
        else:
            cost_str = f"~${plan.est_usd:.2f} USD"
        cost_col = p.emerald if plan.est_usd <= 0.50 else p.amber
        est.append(f"{cost_str}\n", style=f"bold {cost_col}")
        est.append("Memory     ", style=p.muted)
        est.append(f"{plan.vram_note}\n", style=p.muted)
        if plan.requires_hf_auth:
            est.append("Auth       ", style=p.muted)
            est.append("HF_TOKEN required (Gemma 2 / Llama 3.2)", style=p.amber)
        else:
            est.append("Auth       ", style=p.muted)
            est.append("Open weights (no HF token required)", style=p.emerald)
        self.query_one("#cloud-estimate-card", Static).update(est)

        cmd = Text()
        cmd.append("// COMMAND\n\n", style=f"bold {p.muted}")
        cmd.append("$ ", style=f"bold {p.emerald}")
        cmd.append(plan.command_str, style=f"bold {p.ink}")
        if plan.backend == "colab":
            cmd.append(
                "\n\nColab cell:  !pip install -q \"glasschain[models]\" && !"
                + plan.command_str,
                style=p.muted,
            )
        self.query_one("#cloud-command-card", Static).update(cmd)

    def run_dry_preview(self) -> None:
        self._update_plan()
        p = _widget_palette(self)
        plan = self.current_plan
        log = self.query_one("#cloud-log", RichLog)
        log.write(f"[{p.emerald}]━━ Dry-Run Preview ({plan.backend_label}) ━━[/]")
        log.write(f"[{p.ink}]$ {plan.command_str}[/]")
        log.write(
            f"[{p.muted}]GPU: {plan.gpu_resolved} · Est. ~{plan.est_minutes} min · "
            f"Est. ~${plan.est_usd:.2f} USD[/]"
        )
        if plan.requires_hf_auth:
            log.write(f"[{p.amber}]Note: Ensure HF_TOKEN is set in your environment or Secret Manager.[/]")

    @work(exclusive=True)
    async def run_live_command(self) -> None:
        self._update_plan()
        p = _widget_palette(self)
        plan = self.current_plan
        log = self.query_one("#cloud-log", RichLog)
        log.write(f"[{p.amber}]━━ Launching Live Command ━━[/]")
        log.write(f"[{p.ink}]$ {plan.command_str}[/]")

        try:
            proc = await asyncio.create_subprocess_exec(
                *plan.argv,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
        except FileNotFoundError as exc:
            log.write(f"[{p.rose}]Executable not found: {exc}[/]")
            return
        except Exception as exc:
            log.write(f"[{p.rose}]Failed to start command: {exc}[/]")
            return

        assert proc.stdout is not None
        while True:
            line = await proc.stdout.readline()
            if not line:
                break
            decoded = line.decode("utf-8", errors="replace").rstrip("\n")
            log.write(decoded)

        rc = await proc.wait()
        if rc == 0:
            log.write(f"[{p.emerald}]✓ Process exited cleanly (code 0).[/]")
        else:
            log.write(f"[{p.rose}]✗ Process exited with code {rc}.[/]")

    @on(Select.Changed)
    def _on_select_changed(self, _event: Select.Changed) -> None:
        self._update_plan()

    @on(Input.Changed, "#inp-gcs-bucket")
    def _on_bucket_changed(self, _event: Input.Changed) -> None:
        self._update_plan()

    @on(Button.Pressed, "#btn-cloud-dryrun")
    def _on_dryrun(self) -> None:
        self.run_dry_preview()

    @on(Button.Pressed, "#btn-cloud-run")
    def _on_run(self) -> None:
        self.run_live_command()

    @on(Button.Pressed, "#btn-cloud-clear")
    def _on_clear(self) -> None:
        self.query_one("#cloud-log", RichLog).clear()

    @on(Button.Pressed)
    def _on_pill_pressed(self, event: Button.Pressed) -> None:
        bname = event.button.name or ""
        if bname.startswith("backend:"):
            self.set_backend(bname.split(":", 1)[1])
        elif bname.startswith("task:"):
            self.set_task(bname.split(":", 1)[1])
        elif bname.startswith("pairs:"):
            self.set_pairs(int(bname.split(":", 1)[1]))


# ── Modals: Model Registry & Custom Manifest Loader ──────────────────────────


class ModelRegistryModal(ModalScreen[None]):
    """Clean read-only modal showing all 7 verified GlassChain models & VRAM specs."""

    BINDINGS = [
        ("escape", "dismiss", "Close"),
        ("q", "dismiss", "Close"),
    ]

    def compose(self) -> ComposeResult:
        with Vertical(id="modal-box"):
            yield Static(id="registry-header", classes="modal-header")
            with VerticalScroll():
                yield Static(id="registry-table")
            with Horizontal(classes="modal-actions"):
                yield Button("Close [Esc]", id="btn-close-registry", classes="btn-primary")

    def on_mount(self) -> None:
        p = _widget_palette(self)
        hdr = Text()
        hdr.append("◈ MODEL REGISTRY & VRAM REQUIREMENTS", style=f"bold {p.emerald}")
        self.query_one("#registry-header", Static).update(hdr)

        table = Table(
            expand=True,
            show_header=True,
            header_style=f"bold {p.emerald}",
            border_style=p.border,
            box=None,
            pad_edge=False,
        )
        table.add_column("Key", style=f"bold {p.ink}", no_wrap=True)
        table.add_column("HF Model ID", style=p.muted)
        table.add_column("Params", justify="right", style=p.ink)
        table.add_column("L / H / Dh", justify="right", style=p.muted)
        table.add_column("Dtype", style=p.ink)
        table.add_column("VRAM", justify="right", style=p.emerald)
        table.add_column("Auth", style=p.muted)

        for spec in list_model_specs():
            auth_txt = Text("HF token", style=p.amber) if spec.requires_hf_auth else Text("open", style=p.faint)
            table.add_row(
                spec.key,
                spec.hf_model_id,
                f"{spec.num_params_billions:.2f}B",
                f"{spec.n_layers}/{spec.n_heads}/{spec.d_head}",
                spec.dtype,
                f"{spec.min_vram_gb} GB",
                auth_txt,
            )

        self.query_one("#registry-table", Static).update(table)

    @on(Button.Pressed, "#btn-close-registry")
    def _close(self) -> None:
        self.dismiss(None)


class LoadManifestModal(ModalScreen[tuple[str, list[BenchmarkManifest]] | None]):
    """Modal to load any local BenchmarkManifest or BenchmarkIndex JSON file."""

    BINDINGS = [("escape", "cancel", "Cancel")]

    def compose(self) -> ComposeResult:
        with Vertical(id="modal-box-compact"):
            yield Static(id="load-modal-header", classes="modal-header")
            yield Static(
                "Enter a path to a `manifest.json` or `benchmark_index.json` file:",
                classes="muted-text",
            )
            yield Input(
                value="web/public/data/benchmark_index.json",
                placeholder="path/to/manifest.json",
                id="inp-manifest-path",
            )
            yield Static("", id="manifest-error")
            with Horizontal(classes="modal-actions"):
                yield Button("Cancel", id="btn-manifest-cancel")
                yield Button("Load JSON", id="btn-manifest-load", classes="btn-primary")

    def on_mount(self) -> None:
        p = _widget_palette(self)
        hdr = Text()
        hdr.append("◈ LOAD BENCHMARK MANIFEST", style=f"bold {p.emerald}")
        self.query_one("#load-modal-header", Static).update(hdr)
        self.query_one("#inp-manifest-path", Input).focus()

    def action_cancel(self) -> None:
        self.dismiss(None)

    def _try_load(self) -> None:
        raw_path = self.query_one("#inp-manifest-path", Input).value.strip()
        err = self.query_one("#manifest-error", Static)
        if not raw_path:
            err.update("Please enter a JSON file path.")
            return
        try:
            runs = load_runs_from_path(raw_path)
            if not runs:
                err.update("File contains 0 benchmark runs.")
                return
            self.dismiss((raw_path, runs))
        except Exception as exc:
            err.update(f"Validation failed: {exc}")

    @on(Input.Submitted, "#inp-manifest-path")
    def _on_submit(self) -> None:
        self._try_load()

    @on(Button.Pressed, "#btn-manifest-load")
    def _on_load_btn(self) -> None:
        self._try_load()

    @on(Button.Pressed, "#btn-manifest-cancel")
    def _on_cancel_btn(self) -> None:
        self.dismiss(None)

    def on_key(self, event: events.Key) -> None:
        if event.key == "escape":
            self.dismiss(None)
            event.stop()
