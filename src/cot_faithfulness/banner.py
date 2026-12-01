"""Bold, TTY-aware ASCII terminal banner for the GlassChain CLI."""

from __future__ import annotations

import os
import sys
from typing import TextIO

from cot_faithfulness._version import __version__

DOCS_URL = "https://ashioyajotham.github.io/cot-faithfulness-mech-interp/"

_ANSI_EMERALD = "\033[1;38;5;42m"
_ANSI_AMBER = "\033[1;38;5;214m"
_ANSI_DIM = "\033[2m"
_ANSI_RESET = "\033[0m"

_WORDMARK_LINES: tuple[str, ...] = (
    " ██████╗ ██╗      █████╗ ███████╗███████╗ ██████╗██╗  ██╗ █████╗ ██╗███╗   ██╗",
    "██╔════╝ ██║     ██╔══██╗██╔════╝██╔════╝██╔════╝██║  ██║██╔══██╗██║████╗  ██║",
    "██║  ███╗██║     ███████║███████╗███████╗██║     ███████║███████║██║██╔██╗ ██║",
    "██║   ██║██║     ██╔══██║╚════██║╚════██║██║     ██╔══██║██╔══██║██║██║╚██╗██║",
    "╚██████╔╝███████╗██║  ██║███████║███████║╚██████╗██║  ██║██║  ██║██║██║ ╚████║",
    " ╚═════╝ ╚══════╝╚═╝  ╚═╝╚══════╝╚══════╝ ╚═════╝╚═╝  ╚═╝╚═╝  ╚═╝╚═╝╚═╝  ╚═══╝",
)


def _is_tty(stream: TextIO | None) -> bool:
    target = sys.stdout if stream is None else stream
    isatty = getattr(target, "isatty", None)
    return bool(isatty()) if callable(isatty) else False


def should_use_color(stream: TextIO | None = None) -> bool:
    """Return True iff `stream` is a TTY and `NO_COLOR` is unset."""
    if os.environ.get("NO_COLOR") is not None:
        return False
    return _is_tty(stream)


def render_banner(color: bool | None = None, stream: TextIO | None = None) -> str:
    """Render the GlassChain ASCII wordmark and faithful-vs-shortcut circuit visual."""
    use_color = should_use_color(stream) if color is None else bool(color)

    if use_color:
        wordmark = "\n".join(f"{_ANSI_EMERALD}{line}{_ANSI_RESET}" for line in _WORDMARK_LINES)
        faithful_line = (
            f"  {_ANSI_EMERALD}[STEP 1] ──▶ [STEP 2] ──▶ [ANSWER]{_ANSI_RESET}"
            f"  {_ANSI_DIM}·  CoT Faithfulness Mechanistic Workbench{_ANSI_RESET}"
        )
        shortcut_line = (
            f"     {_ANSI_AMBER}╰── hidden shortcut? ──╯{_ANSI_RESET}"
            f"        {_ANSI_DIM}·  v{__version__}  ·  {DOCS_URL}{_ANSI_RESET}"
        )
    else:
        wordmark = "\n".join(_WORDMARK_LINES)
        faithful_line = (
            "  [STEP 1] ──▶ [STEP 2] ──▶ [ANSWER]"
            "  ·  CoT Faithfulness Mechanistic Workbench"
        )
        shortcut_line = (
            "     ╰── hidden shortcut? ──╯"
            f"        ·  v{__version__}  ·  {DOCS_URL}"
        )

    return f"{wordmark}\n\n{faithful_line}\n{shortcut_line}\n"


def maybe_print_banner(
    no_banner: bool = False,
    stream: TextIO | None = None,
    *,
    force: bool = False,
    color: bool | None = None,
) -> bool:
    """Print the GlassChain banner when interactive, unless suppressed.

    Auto-suppressed when `no_banner=True`, `GLASSCHAIN_NO_BANNER=1`, or
    `not stream.isatty()` (unless `force=True`, e.g. for `glasschain banner`).
    """
    target = sys.stdout if stream is None else stream
    if not force:
        if no_banner or os.environ.get("GLASSCHAIN_NO_BANNER") == "1":
            return False
        if not _is_tty(target):
            return False

    target.write(render_banner(color=color, stream=target))
    target.flush()
    return True
