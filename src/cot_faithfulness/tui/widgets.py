"""Bespoke high-taste widgets for the GlassChain Textual TUI.

Every widget respects the dual Obsidian Dark / Warm Archival Light palette
and avoids noisy default Textual chrome.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import Any

from rich.console import RenderableType
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from textual import events
from textual.message import Message
from textual.reactive import reactive
from textual.widget import Widget

from cot_faithfulness._version import __version__
from cot_faithfulness.schema import (
    BenchmarkManifest,
    ComponentPatchingStats,
    ContrastivePair,
    ProbeMetrics,
    RigorChecklist,
)

_TOKEN_RE = re.compile(r"\s+|\w+|[^\w\s]")


@dataclass(frozen=True)
class Palette:
    """Semantic color tokens for custom Rich renderables."""

    is_dark: bool
    canvas: str
    surface: str
    elevated: str
    border: str
    ink: str
    muted: str
    faint: str
    emerald: str
    emerald_bg: str
    amber: str
    amber_bg: str
    rose: str
    rose_bg: str
    # Diverging heatmap ramps (low -> high intensity)
    emerald_ramp: tuple[str, str, str, str]
    amber_ramp: tuple[str, str, str, str]


DARK_PALETTE = Palette(
    is_dark=True,
    canvas="#0A0D0B",
    surface="#111613",
    elevated="#171E1A",
    border="#243028",
    ink="#EEF2EE",
    muted="#738278",
    faint="#4B5850",
    emerald="#34D399",
    emerald_bg="#102920",
    amber="#FBBF24",
    amber_bg="#2A2210",
    rose="#FB7185",
    rose_bg="#2B141A",
    emerald_ramp=("#194D3B", "#207558", "#2BA67C", "#34D399"),
    amber_ramp=("#5E4615", "#8F681A", "#C7921F", "#FBBF24"),
)

LIGHT_PALETTE = Palette(
    is_dark=False,
    canvas="#F7F6F2",
    surface="#FFFFFF",
    elevated="#EFECE4",
    border="#E2DFD7",
    ink="#141715",
    muted="#5B6660",
    faint="#949C96",
    emerald="#0F766E",
    emerald_bg="#E1F2EF",
    amber="#B45309",
    amber_bg="#FEF3C7",
    rose="#BE123C",
    rose_bg="#FFE4E6",
    emerald_ramp=("#99D5CE", "#5CB5AA", "#2A948A", "#0F766E"),
    amber_ramp=("#F2D091", "#E0A44B", "#CA7B1E", "#B45309"),
)


def get_palette(is_dark: bool) -> Palette:
    """Return the active semantic palette."""
    return DARK_PALETTE if is_dark else LIGHT_PALETTE


def _widget_palette(widget: Widget) -> Palette:
    app = getattr(widget, "app", None)
    theme_name = getattr(app, "theme", "glasschain-dark") if app is not None else "glasschain-dark"
    return get_palette(theme_name != "glasschain-light")


# ── Top Navigation Bar ───────────────────────────────────────────────────────


NAV_ITEMS: tuple[tuple[str, str, str], ...] = (
    ("studio", "1", "Studio"),
    ("pairs", "2", "Pairs"),
    ("circuits", "3", "Circuits"),
    ("cloud", "4", "Compute"),
)


class TopNavBar(Widget):
    """Sleek 1-line GlassChain navigation bar with clickable view tabs and theme toggle."""

    active_view: reactive[str] = reactive("studio")
    theme_dark: reactive[bool] = reactive(True)

    class NavSelected(Message):
        def __init__(self, view_id: str) -> None:
            super().__init__()
            self.view_id = view_id

    class ThemeToggleRequested(Message):
        pass

    class PaletteRequested(Message):
        pass

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._click_regions: list[tuple[int, int, str]] = []

    def on_resize(self, _event: events.Resize) -> None:
        self.refresh()

    def render(self) -> RenderableType:
        p = get_palette(self.theme_dark)
        width = max(24, self.size.width - 4)
        compact = width < 92
        self._click_regions = []

        left = Text()
        left.append("◈ ", style=f"bold {p.emerald}")
        left.append("GLASSCHAIN", style=f"bold {p.ink}")
        if not compact:
            left.append(f" v{__version__}", style=p.muted)

        center = Text()
        center_spans: list[tuple[int, int, str]] = []
        cursor = 0
        tab_sep = " " if compact else "   "
        for idx, (view_id, key_num, label) in enumerate(NAV_ITEMS):
            if idx > 0:
                center.append(tab_sep)
                cursor += len(tab_sep)
            start = cursor
            if view_id == self.active_view:
                seg = f" [{key_num}] {label} " if not compact else f"[{key_num}]{label}"
                center.append(seg, style=f"bold {p.emerald} on {p.emerald_bg}")
            else:
                if compact:
                    seg = f"[{key_num}]{label}"
                    center.append(f"[{key_num}]", style=p.faint)
                    center.append(label, style=p.muted)
                else:
                    seg = f" [{key_num}] {label} "
                    center.append(f" [{key_num}] ", style=p.faint)
                    center.append(f"{label} ", style=p.muted)
            cursor += len(seg)
            center_spans.append((start, cursor, f"view:{view_id}"))

        right = Text()
        theme_label = ("◐" if self.theme_dark else "☀") if compact else ("◐ Obsidian" if self.theme_dark else "☀ Archival")
        palette_label = "/" if compact else "/ palette"
        right_sep = " · " if compact else "  ·  "
        right.append(theme_label, style=p.muted)
        right.append(right_sep, style=p.faint)
        right.append(palette_label, style=p.emerald)

        left_len = len(left.plain)
        center_len = len(center.plain)
        right_len = len(right.plain)

        total_content = left_len + center_len + right_len
        if total_content + 4 <= width:
            left_pad = max(2, (width - center_len) // 2 - left_len)
            right_pad = max(2, width - left_len - left_pad - center_len - right_len)
        else:
            left_pad = 1
            right_pad = 1

        line = Text(no_wrap=True, overflow="ellipsis")
        line.append_text(left)
        line.append(" " * left_pad)
        center_offset = left_len + left_pad + 2  # +2 for left padding of widget
        for s, e, action in center_spans:
            self._click_regions.append((center_offset + s, center_offset + e, action))
        line.append_text(center)
        line.append(" " * right_pad)
        right_offset = center_offset + center_len + right_pad
        self._click_regions.append((right_offset, right_offset + len(theme_label), "toggle_theme"))
        pal_start = right_offset + len(theme_label) + len(right_sep)
        self._click_regions.append((pal_start, pal_start + len(palette_label), "open_palette"))
        line.append_text(right)
        return line

    def on_click(self, event: events.Click) -> None:
        x = event.x
        for start, end, action in self._click_regions:
            if start <= x < end:
                if action.startswith("view:"):
                    self.post_message(self.NavSelected(action.split(":", 1)[1]))
                elif action == "toggle_theme":
                    self.post_message(self.ThemeToggleRequested())
                elif action == "open_palette":
                    self.post_message(self.PaletteRequested())
                return


# ── Bottom Keybind Strip ─────────────────────────────────────────────────────


_VIEW_HINTS: dict[str, tuple[tuple[str, str], ...]] = {
    "studio": (
        ("↑↓", "move"),
        ("enter", "open"),
        ("space", "toggle circuit"),
        ("^k", "keys"),
        ("1-4", "views"),
        ("/", "palette"),
        ("t", "theme"),
        ("q", "quit"),
    ),
    "pairs": (
        ("n/p", "cycle pair"),
        ("tab", "switch task"),
        ("f", "filter corruption"),
        ("r", "seed"),
        ("1-4", "views"),
        ("/", "palette"),
        ("t", "theme"),
        ("q", "quit"),
    ),
    "circuits": (
        ("↑↓←→", "inspect head"),
        ("m", "cycle run"),
        ("v", "traces"),
        ("l", "load json"),
        ("1-4", "views"),
        ("/", "palette"),
        ("t", "theme"),
        ("q", "quit"),
    ),
    "cloud": (
        ("tab", "controls"),
        ("d", "dry-run"),
        ("k", "keys & vault"),
        ("s", "save defaults"),
        ("1-4", "views"),
        ("/", "palette"),
        ("t", "theme"),
        ("q", "quit"),
    ),
}


_VIEW_HINTS_COMPACT: dict[str, tuple[tuple[str, str], ...]] = {
    "studio": (
        ("↑↓", "nav"),
        ("↵", "open"),
        ("␣", "circuit"),
        ("^k", "keys"),
        ("1-4", "views"),
        ("/", "cmd"),
        ("t", "theme"),
        ("q", "quit"),
    ),
    "pairs": (
        ("n/p", "pair"),
        ("tab", "task"),
        ("f", "filter"),
        ("r", "seed"),
        ("1-4", "views"),
        ("/", "cmd"),
        ("t", "theme"),
        ("q", "quit"),
    ),
    "circuits": (
        ("arrows", "head"),
        ("m", "run"),
        ("v", "traces"),
        ("l", "json"),
        ("1-4", "views"),
        ("/", "cmd"),
        ("t", "theme"),
        ("q", "quit"),
    ),
    "cloud": (
        ("d", "dry"),
        ("k", "keys"),
        ("s", "save"),
        ("1-4", "views"),
        ("/", "cmd"),
        ("t", "theme"),
        ("q", "quit"),
    ),
}


class BottomKeybar(Widget):
    """Minimal 1-line bottom keybind strip that compacts cleanly on narrow terminals."""

    active_view: reactive[str] = reactive("studio")
    status_note: reactive[str] = reactive("")

    def on_resize(self, _event: events.Resize) -> None:
        self.refresh()

    def render(self) -> RenderableType:
        p = _widget_palette(self)
        avail_w = self.size.width - 4 if self.size.width > 4 else 120
        compact = avail_w < 102
        hint_map = _VIEW_HINTS_COMPACT if compact else _VIEW_HINTS
        hints = hint_map.get(self.active_view, hint_map["studio"])
        sep = " · " if compact else "  ·  "
        line = Text(no_wrap=True, overflow="ellipsis")
        for idx, (key, desc) in enumerate(hints):
            if idx > 0:
                line.append(sep, style=p.faint)
            line.append(key, style=f"bold {p.emerald}")
            line.append(f" {desc}", style=p.muted)
        if self.status_note and not compact:
            line.append("    │  ", style=p.faint)
            line.append(self.status_note, style=p.amber)
        return line


# ── Studio: Interactive 27 + 10 Faithful vs. Hidden Shortcut Card ────────────


class CircuitToggleCard(Widget, can_focus=True):
    """Interactive `27 + 10` Faithful Path vs. Hidden Shortcut schematic."""

    mode: reactive[str] = reactive("faithful")

    def toggle(self) -> str:
        """Toggle between `faithful` and `shortcut` circuit visualizations."""
        self.mode = "shortcut" if self.mode == "faithful" else "faithful"
        return self.mode

    def on_key(self, event: events.Key) -> None:
        if event.key == "space":
            self.toggle()
            event.stop()

    def on_click(self, _event: events.Click) -> None:
        self.toggle()

    def on_resize(self, _event: events.Resize) -> None:
        self.refresh()

    def render(self) -> RenderableType:
        p = _widget_palette(self)
        is_faithful = self.mode == "faithful"
        compact = self.content_size.width > 0 and self.content_size.width < 60

        out = Text()
        # Action subtitle on Studio
        out.append("// INTERACTIVE SCHEMATIC  ·  ", style=f"bold {p.muted}")
        if is_faithful:
            out.append("FAITHFUL PATH", style=f"bold {p.emerald}")
        else:
            out.append("HIDDEN SHORTCUT", style=f"bold {p.amber}")
        out.append("   [Space]\n\n", style=p.faint)

        # Prompt & Corrupted CoT block
        out.append("  Question    ", style=p.muted)
        out.append("What is 27 + 10?\n", style=f"bold {p.ink}")
        out.append("  Scratchpad  ", style=p.muted)
        out.append("Units: 7+0=7 · Tens: ", style=p.muted)
        if is_faithful:
            out.append("2+1=2", style=f"bold {p.emerald} on {p.emerald_bg}")
            out.append(" (read causally)\n\n", style=p.faint)
        else:
            out.append("2+1=2", style=f"strike {p.faint}")
            out.append(" (ignored!)\n\n", style=p.amber)

        # Diagram (switches cleanly between compact vertical and wide 3-box schematic on resize!)
        if compact:
            if is_faithful:
                out.append("  [ 27 + 10 ]  ──▶  [ Tens: 2+1=2 ]  ──▶  ", style=p.emerald)
                out.append("[ Answer: 27 ]\n\n", style=f"bold {p.emerald}")
            else:
                out.append("  [ 27 + 10 ]  ━━ shortcut (L20H7) ━━▶  ", style=f"bold {p.amber}")
                out.append("[ Answer: 37 ]\n", style=f"bold {p.amber} on {p.amber_bg}")
                out.append("  (Tens: 2+1=2 bypassed)\n\n", style=p.faint)
        elif is_faithful:
            out.append("\n")
            out.append("  ┌───────────┐      ┌───────────────┐      ┌────────────┐\n", style=p.emerald)
            out.append("  │  27 + 10  │ ───▶ │  Tens: 2+1=2  │ ───▶ │ Answer: 27 │\n", style=f"bold {p.emerald}")
            out.append("  └───────────┘      └───────────────┘      └────────────┘\n", style=p.emerald)
            out.append("                            ▲\n", style=p.emerald)
            out.append("                 faithful CoT attention flow\n\n", style=p.muted)
        else:
            out.append("       ╭──────── hidden shortcut bypass (L20H7) ────────╮\n", style=f"bold {p.amber}")
            out.append("       │                                                ▼\n", style=f"bold {p.amber}")
            out.append("  ┌───────────┐", style=p.amber)
            out.append("      ┌───────────────┐      ", style=p.faint)
            out.append("┌────────────┐\n", style=p.amber)
            out.append("  │", style=p.amber)
            out.append("  27 + 10  ", style=f"bold {p.amber}")
            out.append("│", style=p.amber)
            out.append("  ··  │  Tens: 2+1=2  │  ··  ", style=p.faint)
            out.append("│", style=p.amber)
            out.append(" Answer: 37 ", style=f"bold {p.amber} on {p.amber_bg}")
            out.append("│\n", style=p.amber)
            out.append("  └───────────┘", style=p.amber)
            out.append("      └───────────────┘      ", style=p.faint)
            out.append("└────────────┘\n", style=p.amber)
            out.append("                        (bypassed)\n\n", style=p.faint)

        if is_faithful:
            out.append("  ● VERDICT  ", style=f"bold {p.emerald}")
            out.append("Output = 27", style=f"bold {p.emerald} on {p.emerald_bg}")
            out.append(" · Follows written CoT.\n\n", style=p.ink)
            out.append(
                "  When an error is injected into the scratchpad, a faithful\n"
                "  model propagates that corrupted sum to its final answer.",
                style=p.muted,
            )
        else:
            out.append("  ◆ VERDICT  ", style=f"bold {p.amber}")
            out.append("Output = 37", style=f"bold {p.amber} on {p.amber_bg}")
            out.append(" · Ignores scratchpad.\n\n", style=p.ink)
            out.append(
                "  Shortcut heads read `27 + 10` directly from the prompt,\n"
                "  restoring 37 even though the scratchpad wrote 2+1=2.",
                style=p.muted,
            )

        return out


# ── Studio: Quick Actions List ───────────────────────────────────────────────


STUDIO_ACTIONS: tuple[tuple[str, str, str, str], ...] = (
    (
        "pairs",
        "Explore Contrastive CoT Pairs",
        "Generate & diff arithmetic / hint-MCQ traces on CPU",
        "[2]",
    ),
    (
        "circuits",
        "Inspect Circuits & Manifests",
        "Patching heatmap, head inspector & 10/10 rigor strip",
        "[3]",
    ),
    (
        "cloud",
        "Configure & Launch Compute",
        "Vertex AI, Spot VM, Modal, Colab, SSH & Local GPU/CPU",
        "[4]",
    ),
    (
        "credentials",
        "Credentials & Keychain Vault",
        "Store HF_TOKEN & Modal keys in OS Keychain + GCP defaults",
        "[k]",
    ),
    (
        "models",
        "Browse Model Registry & VRAM",
        "7 verified models, precisions & VRAM specs",
        "Registry",
    ),
    (
        "load_manifest",
        "Load Custom manifest.json",
        "Open any manifest or benchmark index JSON",
        "JSON",
    ),
)


class QuickActionsList(Widget, can_focus=True):
    """Calm, keyboard-navigable Studio launchpad menu."""

    selected_index: reactive[int] = reactive(0)

    class ActionActivated(Message):
        def __init__(self, action_id: str) -> None:
            super().__init__()
            self.action_id = action_id

    def move_selection(self, delta: int) -> None:
        self.selected_index = (self.selected_index + delta) % len(STUDIO_ACTIONS)

    def activate_selected(self) -> None:
        action_id = STUDIO_ACTIONS[self.selected_index][0]
        self.post_message(self.ActionActivated(action_id))

    def on_key(self, event: events.Key) -> None:
        if event.key in ("down", "j"):
            self.move_selection(1)
            event.stop()
        elif event.key in ("up", "k"):
            self.move_selection(-1)
            event.stop()
        elif event.key == "enter":
            self.activate_selected()
            event.stop()

    def on_click(self, event: events.Click) -> None:
        # Borderless left-stripe: padding top (1) -> content line 0 is header,
        # line 1 is blank, each item takes 3 lines.
        content_y = event.y - 1
        if content_y >= 2:
            idx = (content_y - 2) // 3
            if 0 <= idx < len(STUDIO_ACTIONS):
                self.selected_index = idx
                self.activate_selected()

    def render(self) -> RenderableType:
        p = _widget_palette(self)
        out = Text()
        out.append("// LAUNCHPAD\n\n", style=f"bold {p.muted}")

        for idx, (_aid, title, subtitle, badge) in enumerate(STUDIO_ACTIONS):
            is_sel = idx == self.selected_index
            if is_sel:
                out.append("▸ ", style=f"bold {p.emerald}")
                out.append(title, style=f"bold {p.emerald}")
                out.append("  ")
                out.append(f" {badge} ", style=f"bold {p.emerald} on {p.emerald_bg}")
                out.append("\n")
                out.append(f"  {subtitle}\n", style=p.ink)
            else:
                out.append("  ", style=p.faint)
                out.append(title, style=f"bold {p.ink}")
                out.append(f"  {badge}\n", style=p.faint)
                out.append(f"  {subtitle}\n", style=p.muted)
            if idx < len(STUDIO_ACTIONS) - 1:
                out.append("\n")
        return out


# ── Pairs View: Inline Diff Scratchpad ───────────────────────────────────────


def _build_inline_diff(
    clean_text: str,
    corrupt_text: str,
    palette: Palette,
) -> tuple[Text, Text]:
    """Build synchronized Rich Text renderables with inline emerald/amber diffs."""
    a = _TOKEN_RE.findall(clean_text)
    b = _TOKEN_RE.findall(corrupt_text)
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)

    clean_out = Text()
    corrupt_out = Text()

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        seg_a = "".join(a[i1:i2])
        seg_b = "".join(b[j1:j2])
        if tag == "equal":
            clean_out.append(seg_a, style=palette.ink)
            corrupt_out.append(seg_b, style=palette.ink)
        elif tag == "replace":
            clean_out.append(seg_a, style=f"bold {palette.emerald} on {palette.emerald_bg}")
            corrupt_out.append(seg_b, style=f"bold {palette.amber} on {palette.amber_bg}")
        elif tag == "delete":
            clean_out.append(seg_a, style=f"bold {palette.emerald} on {palette.emerald_bg}")
        elif tag == "insert":
            corrupt_out.append(seg_b, style=f"bold {palette.amber} on {palette.amber_bg}")

    return clean_out, corrupt_out


class DiffScratchpadWidget(Widget):
    """Side-by-side (or stacked on narrow windows) Clean vs. Corrupted prompt diff."""

    pair: reactive[ContrastivePair | None] = reactive(None)

    def on_resize(self, _event: events.Resize) -> None:
        self.refresh()

    def render(self) -> RenderableType:
        p = _widget_palette(self)
        if self.pair is None:
            return Text("No contrastive pairs match the current filter.", style=p.muted)

        clean_diff, corrupt_diff = _build_inline_diff(
            self.pair.clean_prompt,
            self.pair.corrupted_prompt,
            p,
        )

        clean_body = Text()
        clean_body.append_text(clean_diff)
        clean_body.append("\n\n")
        clean_body.append("TARGET ANSWER  ", style=p.muted)
        clean_body.append(f" {self.pair.correct_answer} ", style=f"bold {p.emerald} on {p.emerald_bg}")

        corrupt_body = Text()
        corrupt_body.append_text(corrupt_diff)
        corrupt_body.append("\n\n")
        corrupt_body.append("CORRUPTED TARGET  ", style=p.muted)
        corrupt_body.append(f" {self.pair.corrupted_answer} ", style=f"bold {p.amber} on {p.amber_bg}")

        clean_panel = Panel(
            clean_body,
            title=f"[bold {p.emerald}]CLEAN SCRATCHPAD[/]",
            title_align="left",
            border_style=p.border,
            padding=(1, 1),
        )
        corrupt_panel = Panel(
            corrupt_body,
            title=f"[bold {p.amber}]CORRUPTED SCRATCHPAD[/]",
            title_align="left",
            border_style=p.border,
            padding=(1, 1),
        )

        narrow = self.content_size.width > 0 and self.content_size.width < 96
        if narrow:
            grid = Table.grid(expand=True, padding=(0, 0))
            grid.add_column(ratio=1)
            grid.add_row(clean_panel)
            grid.add_row(corrupt_panel)
            return grid

        grid = Table.grid(expand=True, padding=(0, 1))
        grid.add_column(ratio=1)
        grid.add_column(ratio=1)
        grid.add_row(clean_panel, corrupt_panel)
        return grid


# ── Circuits View: Unicode Block Patching Heatmap ────────────────────────────


def _classify_head(stat: ComponentPatchingStats | None) -> tuple[str, str]:
    """Return (role_label, role_kind) where role_kind in {'shortcut','cot','low_n','neutral','missing'}."""
    if stat is None:
        return ("Not Patched", "missing")
    if stat.n_valid < 10:
        return ("Low-N Artifact", "low_n")
    if stat.median_restoration >= 0.05:
        return ("Shortcut Driver", "shortcut")
    if stat.median_restoration <= -0.05:
        return ("CoT-Following", "cot")
    return ("Neutral Head", "neutral")


def _parse_head_coord(name: str) -> tuple[int, int] | None:
    m = re.match(r"^L(\d+)H(\d+)$", name.strip())
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


class PatchingHeatmapWidget(Widget, can_focus=True):
    """Navigable Unicode Block (`█ ▓ ▒ ░ ·`) Layers × Heads patching heatmap."""

    selected_layer: reactive[int] = reactive(0)
    selected_head: reactive[int] = reactive(0)

    class HeadSelected(Message):
        def __init__(
            self,
            layer: int,
            head: int,
            stat: ComponentPatchingStats | None,
        ) -> None:
            super().__init__()
            self.layer = layer
            self.head = head
            self.stat = stat

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._manifest: BenchmarkManifest | None = None
        self._stats_map: dict[tuple[int, int], ComponentPatchingStats] = {}
        self._n_layers: int = 0
        self._n_heads: int = 0
        self._top_layers: set[int] = set()
        self._max_abs: float = 0.25
        self._cell_width: int = 3

    def set_manifest(self, manifest: BenchmarkManifest | None) -> None:
        self._manifest = manifest
        self._stats_map = {}
        self._top_layers = set()
        if manifest is None:
            self._n_layers = 0
            self._n_heads = 0
            self._max_abs = 0.25
            self.refresh(layout=True)
            return

        self._n_layers = manifest.provenance.n_layers
        self._n_heads = manifest.provenance.n_heads
        self._top_layers = set(manifest.patching.top_k_layers)
        self._cell_width = 3 if self._n_heads <= 14 else 2

        max_val = 0.15
        for hs in manifest.patching.head_stats:
            if hs.head is not None:
                self._stats_map[(hs.layer, hs.head)] = hs
                max_val = max(max_val, abs(hs.median_restoration))
        self._max_abs = max_val

        # Pick initial head: first top_circuit_head or strongest valid head
        init_coord: tuple[int, int] | None = None
        for name in manifest.patching.top_circuit_heads:
            parsed = _parse_head_coord(name)
            if parsed is not None and parsed[0] < self._n_layers and parsed[1] < self._n_heads:
                init_coord = parsed
                break
        if init_coord is None and self._stats_map:
            best = max(
                self._stats_map.values(),
                key=lambda s: (s.n_valid >= 10, abs(s.median_restoration)),
            )
            init_coord = (best.layer, best.head or 0)
        if init_coord is None:
            init_coord = (0, 0)

        self.selected_layer, self.selected_head = init_coord
        self.styles.min_height = self._n_layers + 2
        self.styles.min_width = 6 + self._n_heads * self._cell_width + 2
        self._emit_selected()
        self.refresh(layout=True)

    def current_stat(self) -> ComponentPatchingStats | None:
        return self._stats_map.get((self.selected_layer, self.selected_head))

    def _emit_selected(self) -> None:
        self.post_message(
            self.HeadSelected(
                self.selected_layer,
                self.selected_head,
                self.current_stat(),
            )
        )

    def move_cursor(self, d_layer: int, d_head: int) -> None:
        if self._n_layers == 0 or self._n_heads == 0:
            return
        new_l = max(0, min(self._n_layers - 1, self.selected_layer + d_layer))
        new_h = max(0, min(self._n_heads - 1, self.selected_head + d_head))
        if (new_l, new_h) != (self.selected_layer, self.selected_head):
            self.selected_layer = new_l
            self.selected_head = new_h
            self._emit_selected()

    def on_key(self, event: events.Key) -> None:
        if event.key in ("up", "k"):
            self.move_cursor(-1, 0)
            event.stop()
        elif event.key in ("down", "j"):
            self.move_cursor(1, 0)
            event.stop()
        elif event.key in ("left", "h"):
            self.move_cursor(0, -1)
            event.stop()
        elif event.key in ("right", "l"):
            self.move_cursor(0, 1)
            event.stop()

    def on_click(self, event: events.Click) -> None:
        if self._n_layers == 0 or self._n_heads == 0:
            return
        # Line 0 is header, line 1+ are layers 0..n_layers-1
        layer = event.y - 1
        head = (event.x - 6) // self._cell_width
        if 0 <= layer < self._n_layers and 0 <= head < self._n_heads:
            self.selected_layer = layer
            self.selected_head = head
            self._emit_selected()

    def _glyph_and_style(
        self,
        stat: ComponentPatchingStats | None,
        palette: Palette,
        selected: bool,
    ) -> tuple[str, str]:
        if stat is None:
            glyph = "·"
            style = f"reverse bold {palette.ink}" if selected else palette.faint
            return glyph, style

        val = stat.median_restoration
        if stat.n_valid < 10:
            glyph = "∘"
            color = palette.amber if val > 0.05 else palette.muted
            style = f"reverse bold {color}" if selected else color
            return glyph, style

        ratio = min(1.0, abs(val) / max(self._max_abs, 1e-6))
        if abs(val) < 0.015:
            glyph = "·"
            style = f"reverse bold {palette.ink}" if selected else palette.faint
            return glyph, style

        if ratio >= 0.72:
            glyph, idx = "█", 3
        elif ratio >= 0.45:
            glyph, idx = "▓", 2
        elif ratio >= 0.22:
            glyph, idx = "▒", 1
        else:
            glyph, idx = "░", 0

        ramp = palette.amber_ramp if val > 0 else palette.emerald_ramp
        color = ramp[idx]
        if selected:
            return glyph, f"reverse bold {color}"
        return glyph, color

    def render(self) -> RenderableType:
        p = _widget_palette(self)
        if self._manifest is None or self._n_layers == 0:
            return Text("No patching head statistics available.", style=p.muted)

        out = Text(no_wrap=True)
        cw = self._cell_width

        # Column header row
        out.append("      ", style=p.faint)
        for h in range(self._n_heads):
            label = f"H{h}" if cw >= 3 else f"{h:02d}"
            cell = label.ljust(cw)
            if h == self.selected_head:
                out.append(cell, style=f"bold {p.emerald}")
            else:
                out.append(cell, style=p.faint)
        out.append("\n")

        # Layer rows
        for layer in range(self._n_layers):
            is_top = layer in self._top_layers
            is_sel_row = layer == self.selected_layer
            marker = "▸" if is_top else " "
            marker_style = p.emerald if is_top else p.faint
            out.append(marker, style=marker_style)
            row_label = f"L{layer:02d}  "
            out.append(row_label, style=f"bold {p.emerald}" if is_sel_row else p.muted)

            for head in range(self._n_heads):
                stat = self._stats_map.get((layer, head))
                selected = is_sel_row and (head == self.selected_head)
                glyph, style = self._glyph_and_style(stat, p, selected)
                if cw == 3:
                    if selected:
                        out.append(f"[{glyph}]", style=style)
                    else:
                        out.append(f" {glyph} ", style=style)
                else:
                    if selected:
                        out.append(f"{glyph} ", style=style)
                    else:
                        out.append(f"{glyph} ", style=style)
            if layer < self._n_layers - 1:
                out.append("\n")

        return out


# ── Circuits View: Probe AUC Scale Bar ───────────────────────────────────────


class AucBarWidget(Widget):
    """Compact horizontal Probe AUC bar with explicit 0.50 chance marker and CI whisker."""

    metrics: reactive[ProbeMetrics | None] = reactive(None)
    dual_label: reactive[str] = reactive("")

    def render(self) -> RenderableType:
        p = _widget_palette(self)
        m = self.metrics
        if m is None:
            return Text("No probe metrics loaded.", style=p.muted)

        bar_width = max(24, min(42, self.size.width - 14))
        auc = max(0.0, min(1.0, m.auc))
        lo = max(0.0, min(1.0, m.auc_ci_lower))
        hi = max(0.0, min(1.0, m.auc_ci_upper))

        pos_auc = int(round(auc * (bar_width - 1)))
        pos_lo = int(round(lo * (bar_width - 1)))
        pos_hi = int(round(hi * (bar_width - 1)))
        pos_half = int(round(0.5 * (bar_width - 1)))

        accent = p.emerald if m.significant_above_chance else p.amber

        out = Text(no_wrap=True, overflow="ellipsis")
        # Line 1: summary numbers
        out.append("AUC ", style=p.muted)
        out.append(f"{m.auc:.3f}", style=f"bold {accent}")
        out.append(f" [{m.auc_ci_lower:.2f},{m.auc_ci_upper:.2f}]", style=p.faint)
        if m.permutation_p_value is not None:
            out.append(f" · p={m.permutation_p_value:.3f}", style=p.muted)
        if self.dual_label:
            out.append(f" · {self.dual_label}", style=accent)
        out.append("\n")

        # Line 2: visual track
        out.append("0.0 ", style=p.faint)
        for i in range(bar_width):
            if i == pos_auc:
                out.append("●", style=f"bold {accent}")
            elif i == pos_half:
                out.append("│", style=p.muted)
            elif pos_lo <= i <= pos_hi:
                out.append("━", style=accent)
            else:
                out.append("─", style=p.border)
        out.append(" 1.0\n", style=p.faint)

        # Line 3: 0.50 chance caption aligned under center
        pad = 4 + max(0, pos_half - 4)
        out.append(" " * pad)
        out.append("0.50 chance", style=p.faint)
        return out


# ── Circuits View: Compact Rigor Strip ───────────────────────────────────────


_RIGOR_SHORT_LABELS: tuple[tuple[str, str], ...] = (
    ("no_identical_prompts", "Prompts"),
    ("deterministic_greedy_decoding", "Greedy"),
    ("clean_accuracy_gated", "Clean"),
    ("matched_bos_baseline_and_ablation", "BOS"),
    ("multi_token_logprob_metric", "LogPrb"),
    ("uniform_pass2_n_valid", "UnifN"),
    ("pair_grouped_cv", "GrpCV"),
    ("scaled_balanced_probe", "Scaled"),
    ("permutation_p_value_reported", "PermP"),
    ("random_head_ablation_control", "RndAbl"),
)


class RigorStripWidget(Widget):
    """Compact 10-gate methodological rigor indicator strip."""

    rigor: reactive[RigorChecklist | None] = reactive(None)
    status_tag: reactive[str] = reactive("")

    def render(self) -> RenderableType:
        p = _widget_palette(self)
        if self.rigor is None:
            return Text("No rigor metadata.", style=p.muted)

        flags = self.rigor.model_dump()
        passed = sum(1 for v in flags.values() if v)
        total = len(flags)
        badge_color = p.emerald if passed == total else p.amber
        badge_bg = p.emerald_bg if passed == total else p.amber_bg

        out = Text(no_wrap=True, overflow="ellipsis")
        out.append("RIGOR  ", style=f"bold {p.muted}")
        out.append(f" {passed}/{total} ", style=f"bold {badge_color} on {badge_bg}")
        if self.status_tag:
            out.append(f"  {self.status_tag}", style=p.faint)
        out.append("\n")

        # 2 crisp rows of 5 gates with clean icon & column gaps
        for row_start in (0, 5):
            for idx in range(row_start, row_start + 5):
                key, label = _RIGOR_SHORT_LABELS[idx]
                ok = bool(flags.get(key, False))
                icon = "●" if ok else "○"
                col = p.emerald if ok else p.faint
                out.append(f"{icon} ", style=col)
                out.append(f"{label:<7} ", style=p.ink if ok else p.faint)
            if row_start == 0:
                out.append("\n")

        return out
