"""Command-line interface for gpu-gate."""

from __future__ import annotations

import json
import sys

import typer
from rich.console import Console
from rich.table import Table

from gpu_gate import __version__
from gpu_gate.models import GpuStatus, Requirements
from gpu_gate.probe import NvmlProbe, Probe, ProbeError
from gpu_gate.runner import (
    WaitConfig,
    WaitTimeout,
    run_with_gpus,
    wait_for_selection,
)
from gpu_gate.selector import NotEnoughGPUs

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Wait for a free GPU, claim it, and run a command on it.",
)
_err = Console(stderr=True)
_out = Console()

EXIT_OK = 0
EXIT_TIMEOUT = 124
EXIT_NO_GPU = 3
EXIT_PROBE = 4


def _requirements(
    count: int,
    min_free_mb: int,
    max_util: int,
    exclude: str | None,
    only: str | None,
) -> Requirements:
    return Requirements(
        count=count,
        min_free_mb=min_free_mb,
        max_utilization_pct=max_util,
        exclude=_parse_indices(exclude),
        include=_parse_indices(only) if only else None,
    )


def _parse_indices(value: str | None) -> frozenset[int]:
    if not value:
        return frozenset()
    out: set[int] = set()
    for chunk in value.split(","):
        chunk = chunk.strip()
        if chunk:
            out.add(int(chunk))
    return frozenset(out)


def _make_probe() -> Probe:
    return NvmlProbe()


def _status_rows(statuses: list[GpuStatus]) -> Table:
    table = Table(box=None, pad_edge=False)
    table.add_column("idx", justify="right")
    table.add_column("name")
    table.add_column("free", justify="right")
    table.add_column("total", justify="right")
    table.add_column("util", justify="right")
    for s in statuses:
        table.add_row(
            str(s.index),
            s.name,
            f"{s.memory_free_mb} MiB",
            f"{s.memory_total_mb} MiB",
            f"{s.utilization_pct}%",
        )
    return table


def _version_callback(value: bool) -> None:
    if value:
        _out.print(f"gpu-gate {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    _version: bool = typer.Option(
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show the version and exit.",
    ),
) -> None:
    """gpu-gate command-line interface."""


@app.command("status")
def status(
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
) -> None:
    """Show the current state of every visible GPU."""

    try:
        statuses = _make_probe().query()
    except ProbeError as exc:
        _err.print(f"gpu-gate: {exc}")
        raise typer.Exit(EXIT_PROBE) from exc
    if as_json:
        payload = [
            {
                "index": s.index,
                "name": s.name,
                "uuid": s.uuid,
                "memory_total_mb": s.memory_total_mb,
                "memory_used_mb": s.memory_used_mb,
                "memory_free_mb": s.memory_free_mb,
                "utilization_pct": s.utilization_pct,
            }
            for s in statuses
        ]
        _out.print_json(json.dumps(payload))
    else:
        _out.print(_status_rows(statuses))


@app.command("wait")
def wait(
    count: int = typer.Option(1, "-n", "--count", help="Number of GPUs to wait for."),
    min_free_mb: int = typer.Option(0, "--min-free-mb", help="Minimum free memory."),
    max_util: int = typer.Option(100, "--max-util", help="Maximum utilization percent."),
    exclude: str | None = typer.Option(None, "--exclude", help="Indices to skip, e.g. 0,1."),
    only: str | None = typer.Option(None, "--only", help="Restrict to these indices."),
    poll: float = typer.Option(5.0, "--poll", help="Seconds between polls."),
    timeout: float | None = typer.Option(None, "--timeout", help="Give up after N seconds."),
    as_json: bool = typer.Option(False, "--json", help="Print the chosen indices as JSON."),
) -> None:
    """Block until enough GPUs are free, then print the chosen indices."""

    req = _requirements(count, min_free_mb, max_util, exclude, only)
    config = WaitConfig(requirements=req, poll_interval=poll, timeout=timeout)
    try:
        selection = wait_for_selection(_make_probe(), config)
    except WaitTimeout as exc:
        _err.print(f"gpu-gate: {exc}")
        raise typer.Exit(EXIT_TIMEOUT) from exc
    except ProbeError as exc:
        _err.print(f"gpu-gate: {exc}")
        raise typer.Exit(EXIT_PROBE) from exc
    if as_json:
        _out.print_json(json.dumps({"indices": list(selection.indices)}))
    else:
        _out.print(selection.cuda_visible_devices)


@app.command(
    "run",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def run(
    ctx: typer.Context,
    count: int = typer.Option(1, "-n", "--count", help="Number of GPUs to claim."),
    min_free_mb: int = typer.Option(0, "--min-free-mb", help="Minimum free memory."),
    max_util: int = typer.Option(100, "--max-util", help="Maximum utilization percent."),
    exclude: str | None = typer.Option(None, "--exclude", help="Indices to skip."),
    only: str | None = typer.Option(None, "--only", help="Restrict to these indices."),
    poll: float = typer.Option(5.0, "--poll", help="Seconds between polls."),
    timeout: float | None = typer.Option(None, "--timeout", help="Give up after N seconds."),
    quiet: bool = typer.Option(False, "--quiet", help="Do not announce the choice."),
) -> None:
    """Wait for GPUs, set CUDA_VISIBLE_DEVICES, and run COMMAND.

    Put the command after a literal ``--``, for example:

        gpu-gate run -n 1 --min-free-mb 8000 -- python train.py
    """

    command = list(ctx.args)
    if not command:
        _err.print("gpu-gate: no command given; pass it after --")
        raise typer.Exit(2)

    req = _requirements(count, min_free_mb, max_util, exclude, only)
    config = WaitConfig(requirements=req, poll_interval=poll, timeout=timeout)

    def announce(_exc: NotEnoughGPUs) -> None:
        if not quiet:
            _err.print("gpu-gate: waiting for a free GPU ...")

    try:
        code = run_with_gpus(_make_probe(), config, command, on_wait=announce)
    except WaitTimeout as exc:
        _err.print(f"gpu-gate: {exc}")
        raise typer.Exit(EXIT_TIMEOUT) from exc
    except ProbeError as exc:
        _err.print(f"gpu-gate: {exc}")
        raise typer.Exit(EXIT_PROBE) from exc
    raise typer.Exit(code)


def entrypoint() -> None:
    try:
        app()
    except KeyboardInterrupt:  # pragma: no cover - interactive only
        print("gpu-gate: interrupted", file=sys.stderr)
        raise SystemExit(130) from None
