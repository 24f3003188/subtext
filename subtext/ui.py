"""Terminal presentation for the subtext CLI: banner, home screen, coloured status lines and tables.

Uses `rich`; when output is not a terminal (pipes, CI, tests) rich prints plain text without colour codes.
Set NO_COLOR=1 to disable colour everywhere.
"""

from __future__ import annotations

import os
import sys

from rich.console import Console
from rich.table import Table
from rich.text import Text

if sys.platform == "win32":  # make box-drawing banner characters safe on Windows consoles
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass

# FORCE_COLOR=1 keeps colours when output is piped (e.g. recording the README GIFs); NO_COLOR still wins
console = (
    Console(highlight=False, force_terminal=True, color_system="truecolor", legacy_windows=False)
    if os.environ.get("FORCE_COLOR") and not os.environ.get("NO_COLOR")
    else Console(highlight=False)
)

VERSION = "0.1.0"

BANNER = r"""
 ███████╗██╗   ██╗██████╗ ████████╗███████╗██╗  ██╗████████╗
 ██╔════╝██║   ██║██╔══██╗╚══██╔══╝██╔════╝╚██╗██╔╝╚══██╔══╝
 ███████╗██║   ██║██████╔╝   ██║   █████╗   ╚███╔╝    ██║
 ╚════██║██║   ██║██╔══██╗   ██║   ██╔══╝   ██╔██╗    ██║
 ███████║╚██████╔╝██████╔╝   ██║   ███████╗██╔╝ ██╗   ██║
 ╚══════╝ ╚═════╝ ╚═════╝    ╚═╝   ╚══════╝╚═╝  ╚═╝   ╚═╝
"""
TAGLINE = "visual task factory · does AI read the ink that decides the money?"

COMMAND_GROUPS = [
    (
        "BUILD",
        [
            ("generate", "build a validated task package (claim files, questions, answers)"),
            ("preview", "render one claim file with any options"),
            ("validate", "re-check a package: schema, re-solved answers, leaks"),
        ],
    ),
    (
        "EVALUATE",
        [
            ("models", "list, add, remove, switch models on/off"),
            ("probe", "check model access with a tiny, near-free call"),
            ("eval", "ask models the questions (batched, cached, capped)"),
            ("score", "accuracy, worst-case, and why answers were wrong"),
            ("budget", "money spent so far against the cap"),
            ("audit", "human check: answer a blind sample, score agreement"),
        ],
    ),
    (
        "SHARE",
        [
            ("snapshot", "save a run's answers and results (no images) for git"),
        ],
    ),
    (
        "SETUP",
        [
            ("doctor", "check fonts, keys (never printed), git safety, access"),
        ],
    ),
]

QUICKSTART = [
    ("subtext doctor", "check your setup"),
    ("subtext preview --capture phone", "look at one claim file"),
    ("subtext generate --preset dev", "build 16 claim files"),
    ("subtext eval runs/dev16 --limit-docs 2", "smoke-test models"),
    ("subtext score runs/dev16", "scores + failure modes"),
    ("subtext score showcase", "re-score saved showcase, free"),
]


def banner() -> None:
    console.print(Text(BANNER.rstrip("\n"), style="bold cyan"))
    console.print(f"  [dim]{TAGLINE}[/dim]   [cyan]v{VERSION}[/cyan]\n")


def home() -> None:
    """What `subtext` with no arguments shows."""
    banner()
    for group, cmds in COMMAND_GROUPS:
        console.print(f"  [bold yellow]{group}[/bold yellow]")
        for name, desc in cmds:
            console.print(f"    [bold green]{name:<10}[/bold green] {desc}")
        console.print()
    console.print("  [bold yellow]QUICK START[/bold yellow]")
    for cmd, what in QUICKSTART:
        console.print(f"    [cyan]{cmd:<42}[/cyan] [dim]{what}[/dim]")
    console.print(
        "\n  [dim]Details for any command:[/dim] [cyan]subtext <command> --help[/cyan]   "
        "[dim]or[/dim] [cyan]subtext help <command>[/cyan]\n"
    )


def ok(msg: str) -> None:
    console.print(f"[bold green]✔[/bold green] {msg}")


def warn(msg: str) -> None:
    console.print(f"[bold yellow]![/bold yellow] {msg}")


def fail(msg: str) -> None:
    console.print(f"[bold red]✘[/bold red] {msg}")


def info(msg: str) -> None:
    console.print(f"[cyan]›[/cyan] {msg}")


def table(title: str, columns: list[tuple[str, str]], rows: list[list]) -> None:
    """columns: [(header, justify)] with justify in left/right/center."""
    t = Table(title=title, title_style="bold", header_style="bold cyan", show_lines=False, pad_edge=False)
    for head, justify in columns:
        t.add_column(head, justify=justify)
    for r in rows:
        t.add_row(*[str(x) for x in r])
    console.print(t)


def pct(x) -> str:
    if x is None:
        return "-"
    colour = "green" if x >= 0.85 else "yellow" if x >= 0.6 else "red"
    return f"[{colour}]{x * 100:5.1f}%[/{colour}]"
