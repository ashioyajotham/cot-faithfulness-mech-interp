"""Main GlassChain Textual Application, bespoke themes, command palette, and entrypoint."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from textual import events, on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.command import DiscoveryHit, Hit, Hits, Provider
from textual.reactive import reactive
from textual.theme import Theme
from textual.widgets import ContentSwitcher, Input

from cot_faithfulness._version import __version__
from cot_faithfulness.schema import BenchmarkManifest
from cot_faithfulness.tui.screens import (
    CircuitsView,
    ComputeView,
    CredentialsModal,
    LoadManifestModal,
    ModelRegistryModal,
    PairsView,
    StudioView,
    discover_manifests,
)
from cot_faithfulness.tui.widgets import (
    BottomKeybar,
    CircuitToggleCard,
    PatchingHeatmapWidget,
    QuickActionsList,
    TopNavBar,
)

# ── Bespoke GlassChain Themes (Obsidian Dark & Warm Archival Light) ──────────

OBSIDIAN_THEME = Theme(
    name="glasschain-dark",
    primary="#34D399",
    secondary="#738278",
    accent="#34D399",
    success="#34D399",
    warning="#FBBF24",
    error="#FB7185",
    foreground="#EEF2EE",
    background="#0A0D0B",
    surface="#111613",
    panel="#171E1A",
    boost="#1E2722",
    dark=True,
    variables={
        "gc-canvas": "#0A0D0B",
        "gc-surface": "#111613",
        "gc-elevated": "#171E1A",
        "gc-border": "#243028",
        "gc-border-focus": "#34D399",
        "gc-ink": "#EEF2EE",
        "gc-muted": "#738278",
        "gc-faint": "#4B5850",
        "gc-emerald": "#34D399",
        "gc-emerald-bg": "#102920",
        "gc-amber": "#FBBF24",
        "gc-amber-bg": "#2A2210",
        "gc-rose": "#FB7185",
        "gc-rose-bg": "#2B141A",
        "scrollbar": "#243028",
        "scrollbar-hover": "#34D399",
        "scrollbar-active": "#34D399",
        "scrollbar-background": "#0A0D0B",
        "scrollbar-background-hover": "#0A0D0B",
        "scrollbar-background-active": "#0A0D0B",
        "input-cursor-background": "#34D399",
        "input-cursor-foreground": "#0A0D0B",
        "input-selection-background": "#102920",
        "button-color-foreground": "#0A0D0B",
    },
)

ARCHIVAL_THEME = Theme(
    name="glasschain-light",
    primary="#0F766E",
    secondary="#5B6660",
    accent="#0F766E",
    success="#0F766E",
    warning="#B45309",
    error="#BE123C",
    foreground="#141715",
    background="#F7F6F2",
    surface="#FFFFFF",
    panel="#EFECE4",
    boost="#E7E3D9",
    dark=False,
    variables={
        "gc-canvas": "#F7F6F2",
        "gc-surface": "#FFFFFF",
        "gc-elevated": "#EFECE4",
        "gc-border": "#E2DFD7",
        "gc-border-focus": "#0F766E",
        "gc-ink": "#141715",
        "gc-muted": "#5B6660",
        "gc-faint": "#949C96",
        "gc-emerald": "#0F766E",
        "gc-emerald-bg": "#E1F2EF",
        "gc-amber": "#B45309",
        "gc-amber-bg": "#FEF3C7",
        "gc-rose": "#BE123C",
        "gc-rose-bg": "#FFE4E6",
        "scrollbar": "#D5D1C7",
        "scrollbar-hover": "#0F766E",
        "scrollbar-active": "#0F766E",
        "scrollbar-background": "#F7F6F2",
        "scrollbar-background-hover": "#F7F6F2",
        "scrollbar-background-active": "#F7F6F2",
        "input-cursor-background": "#0F766E",
        "input-cursor-foreground": "#FFFFFF",
        "input-selection-background": "#E1F2EF",
        "button-color-foreground": "#FFFFFF",
    },
)


# ── Curated Command Palette Provider ─────────────────────────────────────────


class GlassChainCommandProvider(Provider):
    """Curated GlassChain command palette (`/` or `Ctrl+P`) without default clutter."""

    def _entries(self) -> list[tuple[str, str, Callable[[], Any]]]:
        app = self.app
        assert isinstance(app, GlassChainApp)
        return [
            ("Go to [1] Studio", "Home launchpad & 27+10 circuit schematic", lambda: app.switch_view("studio")),
            ("Go to [2] Pairs Explorer", "Generate & diff contrastive CoT pairs on CPU", lambda: app.switch_view("pairs")),
            ("Go to [3] Circuits Lab", "Unicode patching heatmap, head inspector & rigor", lambda: app.switch_view("circuits")),
            ("Go to [4] Compute", "Configure & launch GCP Vertex/Spot, Modal, Colab, SSH & Local", lambda: app.switch_view("cloud")),
            ("Manage Credentials & Keychain [k]", "Store HF_TOKEN & Modal keys in OS Keychain + import .env", app.action_open_credentials),
            ("Toggle Theme (Obsidian ↔ Archival)", "Switch between Obsidian Dark and Warm Archival Light", app.action_toggle_theme),
            ("Browse Model Registry & VRAM", "Open verified model specifications table", app.action_open_models),
            ("Load Custom manifest.json", "Load a BenchmarkManifest or BenchmarkIndex JSON file", app.action_load_manifest),
            ("Toggle 27+10 Circuit Path", "Switch Studio schematic between Faithful and Shortcut", app.action_toggle_circuit),
            ("Switch Contrastive Task", "Toggle Arithmetic CoT vs. Hint-MCQ in Pairs Explorer", app.action_pairs_switch_task),
            ("Quit GlassChain", "Exit the terminal workbench", app.exit),
        ]

    async def discover(self) -> Hits:
        for name, help_text, callback in self._entries():
            yield DiscoveryHit(display=name, command=callback, help=help_text)

    async def search(self, query: str) -> Hits:
        matcher = self.matcher(query)
        for name, help_text, callback in self._entries():
            score = matcher.match(f"{name} {help_text}")
            if score > 0:
                yield Hit(
                    score=score,
                    match_display=matcher.highlight(name),
                    command=callback,
                    help=help_text,
                )


# ── Main Textual Application ─────────────────────────────────────────────────


class GlassChainApp(App[None]):
    """Persistent, high-taste mechanistic interpretability terminal workbench."""

    TITLE = f"GlassChain v{__version__}"
    CSS_PATH = "theme.tcss"
    COMMANDS = {GlassChainCommandProvider}
    ENABLE_COMMAND_PALETTE = True

    BINDINGS = [
        Binding("1", "view_studio", "Studio", show=False),
        Binding("2", "view_pairs", "Pairs", show=False),
        Binding("3", "view_circuits", "Circuits", show=False),
        Binding("4", "view_cloud", "Compute", show=False),
        Binding("k", "open_credentials", "Keys & Vault", show=False),
        Binding("ctrl+k", "open_credentials_force", "Keys & Vault", show=False),
        Binding("t", "toggle_theme", "Theme", show=False),
        Binding("slash", "open_palette", "Palette", show=False),
        Binding("ctrl+p", "open_palette", "Palette", show=False),
        Binding("space", "toggle_circuit", "Toggle Circuit", show=False),
        Binding("o", "load_manifest", "Load Manifest", show=False),
        Binding("ctrl+o", "load_manifest", "Load Manifest", show=False),
        Binding("q", "quit", "Quit", show=False),
    ]

    active_view: reactive[str] = reactive("studio")

    def __init__(
        self,
        manifest_path: str | Path | None = None,
        initial_theme: Literal["dark", "light"] = "dark",
        base_dir: Path | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._initial_manifest_path = manifest_path
        self._initial_theme_mode: Literal["dark", "light"] = initial_theme
        self._base_dir = base_dir
        self._discovered_runs: list[tuple[str, BenchmarkManifest]] = []
        self._ui_ready = False
        self.register_theme(OBSIDIAN_THEME)
        self.register_theme(ARCHIVAL_THEME)
        self.theme = "glasschain-light" if self._initial_theme_mode == "light" else "glasschain-dark"

    def compose(self) -> ComposeResult:
        yield TopNavBar(id="top-nav")
        with ContentSwitcher(initial="view-studio", id="main-switcher"):
            yield StudioView(id="view-studio")
            yield PairsView(id="view-pairs")
            yield CircuitsView(id="view-circuits")
            yield ComputeView(id="view-cloud")
        yield BottomKeybar(id="bottom-keybar")

    def _apply_responsive_layout(self, width: int) -> None:
        """Toggle `.narrow` layout cleanly across small <-> fullscreen resizes."""
        if not self._ui_ready:
            return
        self.screen.set_class(width < 112, "narrow")
        self.screen.refresh(layout=True)
        self.query_one("#top-nav", TopNavBar).refresh()
        self.query_one("#bottom-keybar", BottomKeybar).refresh()
        self.query_one("#view-studio", StudioView)._render_hero()
        self.query_one("#view-studio", StudioView).refresh(layout=True)
        self.query_one("#view-pairs", PairsView).refresh(layout=True)
        self.query_one("#view-circuits", CircuitsView).refresh(layout=True)
        self.query_one("#view-cloud", ComputeView).refresh(layout=True)

    def on_resize(self, event: events.Resize) -> None:
        self._apply_responsive_layout(event.size.width)

    def on_mount(self) -> None:
        self._ui_ready = True
        nav = self.query_one("#top-nav", TopNavBar)
        nav.theme_dark = self.theme != "glasschain-light"

        # Auto-discover manifests (explicit -> runs/**/manifest.json -> web/public/data/benchmark_index.json)
        self._discovered_runs = discover_manifests(
            explicit_path=self._initial_manifest_path,
            base_dir=self._base_dir,
        )
        circuits = self.query_one("#view-circuits", CircuitsView)
        circuits.set_runs(self._discovered_runs)
        validated_n = sum(
            1 for _, m in self._discovered_runs if m.provenance.status == "validated_v2"
        )
        studio = self.query_one("#view-studio", StudioView)
        studio.set_run_count(len(self._discovered_runs), validated_count=validated_n)
        self._apply_responsive_layout(self.size.width)

        # If launched with explicit --manifest, jump directly into Circuits Lab!
        if self._initial_manifest_path is not None and self._discovered_runs:
            self.switch_view("circuits")
        else:
            self.switch_view("studio")

    def watch_theme(self, new_theme: str) -> None:
        if not self._ui_ready:
            return
        is_dark = new_theme != "glasschain-light"
        nav = self.query_one("#top-nav", TopNavBar)
        nav.theme_dark = is_dark
        nav.refresh()
        self.query_one("#bottom-keybar", BottomKeybar).refresh()
        self.query_one("#view-studio", StudioView).refresh_theme()
        self.query_one("#view-pairs", PairsView).refresh_theme()
        self.query_one("#view-circuits", CircuitsView).refresh_theme()
        self.query_one("#view-cloud", ComputeView).refresh_theme()

    def _is_typing_input(self) -> bool:
        return isinstance(self.focused, Input)

    def switch_view(self, view_id: str) -> None:
        if view_id not in ("studio", "pairs", "circuits", "cloud"):
            return
        self.active_view = view_id
        self.query_one("#main-switcher", ContentSwitcher).current = f"view-{view_id}"
        self.query_one("#top-nav", TopNavBar).active_view = view_id
        self.query_one("#bottom-keybar", BottomKeybar).active_view = view_id

        # Sensible keyboard focus per view (scroll_visible=False avoids yanking narrow views off top)
        if view_id == "studio":
            self.query_one("#quick-actions", QuickActionsList).focus(scroll_visible=False)
        elif view_id == "circuits":
            circuits = self.query_one("#view-circuits", CircuitsView)
            heatmap = self.query_one("#patching-heatmap", PatchingHeatmapWidget)
            if heatmap.display:
                heatmap.focus()
                self.call_after_refresh(circuits._scroll_heatmap_to_selected)

    # ── Top-level Actions ────────────────────────────────────────────────────

    def action_view_studio(self) -> None:
        if not self._is_typing_input():
            self.switch_view("studio")

    def action_view_pairs(self) -> None:
        if not self._is_typing_input():
            self.switch_view("pairs")

    def action_view_circuits(self) -> None:
        if not self._is_typing_input():
            self.switch_view("circuits")

    def action_view_cloud(self) -> None:
        if not self._is_typing_input():
            self.switch_view("cloud")

    def action_toggle_theme(self) -> None:
        if self._is_typing_input():
            return
        self.theme = "glasschain-light" if self.theme == "glasschain-dark" else "glasschain-dark"

    def action_open_palette(self) -> None:
        if not self._is_typing_input():
            self.action_command_palette()

    def action_toggle_circuit(self) -> None:
        if self._is_typing_input():
            return
        if self.active_view == "studio":
            self.query_one("#circuit-toggle-card", CircuitToggleCard).toggle()

    def action_open_models(self) -> None:
        self.push_screen(ModelRegistryModal())

    def action_open_credentials_force(self) -> None:
        if self._is_typing_input():
            return

        def _on_vault_closed(_changed: bool | None) -> None:
            self.query_one("#view-studio", StudioView)._render_hero()
            self.query_one("#view-cloud", ComputeView)._render_plan_cards()

        self.push_screen(CredentialsModal(), _on_vault_closed)

    def action_open_credentials(self) -> None:
        if self._is_typing_input():
            return
        # Allow `k` to keep vim-up behavior when navigating Launchpad or Heatmap
        if isinstance(self.focused, (QuickActionsList, PatchingHeatmapWidget)) and self.active_view != "cloud":
            return
        self.action_open_credentials_force()

    def action_load_manifest(self) -> None:
        if self._is_typing_input():
            return

        def _on_loaded(result: tuple[str, list[BenchmarkManifest]] | None) -> None:
            if result is None:
                return
            source, manifests = result
            circuits = self.query_one("#view-circuits", CircuitsView)
            circuits.add_runs(source, manifests)
            validated_n = sum(
                1 for _, m in circuits.runs if m.provenance.status == "validated_v2"
            )
            self.query_one("#view-studio", StudioView).set_run_count(
                len(circuits.runs), validated_count=validated_n
            )
            self.switch_view("circuits")

        self.push_screen(LoadManifestModal(), _on_loaded)

    def action_pairs_switch_task(self) -> None:
        self.query_one("#view-pairs", PairsView).switch_task()

    # ── View-Specific Keyboard Routing ───────────────────────────────────────

    def on_key(self, event: events.Key) -> None:
        # Don't intercept keys when a modal or command palette is open, or inside Input
        if len(self.screen_stack) > 1 or self._is_typing_input():
            return

        key = event.key
        if self.active_view == "pairs":
            pairs = self.query_one("#view-pairs", PairsView)
            if key in ("right", "n"):
                pairs.step_pair(1)
                event.stop()
            elif key in ("left", "p"):
                pairs.step_pair(-1)
                event.stop()
            elif key == "tab":
                pairs.switch_task()
                event.prevent_default()
                event.stop()
            elif key == "f":
                pairs.cycle_filter()
                event.stop()
            elif key == "r":
                pairs.cycle_seed()
                event.stop()
        elif self.active_view == "circuits":
            circuits = self.query_one("#view-circuits", CircuitsView)
            if key == "m":
                circuits.cycle_run()
                event.stop()
            elif key == "v":
                circuits.toggle_traces()
                event.stop()
            elif key == "l" and (not circuits.runs or not isinstance(self.focused, PatchingHeatmapWidget)):
                self.action_load_manifest()
                event.stop()
            elif key == "left_square_bracket" and circuits.show_traces:
                circuits.step_trace(-1)
                event.stop()
            elif key == "right_square_bracket" and circuits.show_traces:
                circuits.step_trace(1)
                event.stop()
        elif self.active_view == "cloud":
            if key == "d":
                self.query_one("#view-cloud", ComputeView).run_dry_preview()
                event.stop()
            elif key == "s":
                self.query_one("#view-cloud", ComputeView).save_defaults()
                event.stop()

    # ── Event Handlers ───────────────────────────────────────────────────────

    @on(TopNavBar.NavSelected)
    def _on_nav_selected(self, event: TopNavBar.NavSelected) -> None:
        self.switch_view(event.view_id)

    @on(TopNavBar.ThemeToggleRequested)
    def _on_nav_theme(self) -> None:
        self.action_toggle_theme()

    @on(TopNavBar.PaletteRequested)
    def _on_nav_palette(self) -> None:
        self.action_open_palette()

    @on(QuickActionsList.ActionActivated)
    def _on_studio_action(self, event: QuickActionsList.ActionActivated) -> None:
        aid = event.action_id
        if aid in ("pairs", "circuits", "cloud"):
            self.switch_view(aid)
        elif aid == "credentials":
            self.push_screen(
                CredentialsModal(),
                lambda _c: (
                    self.query_one("#view-studio", StudioView)._render_hero(),
                    self.query_one("#view-cloud", ComputeView)._render_plan_cards(),
                ),
            )
        elif aid == "models":
            self.action_open_models()
        elif aid == "load_manifest":
            self.action_load_manifest()


def launch_tui(
    manifest_path: str | Path | None = None,
    theme: Literal["dark", "light"] = "dark",
) -> None:
    """Launch the persistent full-screen GlassChain Textual TUI."""
    app = GlassChainApp(manifest_path=manifest_path, initial_theme=theme)
    app.run()
