from __future__ import annotations

import json

import pytest
from tests.conftest import FakeProbe, gpu
from typer.testing import CliRunner

from gpu_gate import __version__
from gpu_gate import cli as cli_module

runner = CliRunner()


@pytest.fixture
def patch_probe(monkeypatch):
    def install(snapshots):
        probe = FakeProbe(snapshots)
        monkeypatch.setattr(cli_module, "_make_probe", lambda: probe)
        return probe

    return install


def test_version():
    result = runner.invoke(cli_module.app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_status_table(patch_probe):
    patch_probe([[gpu(0, used=1000), gpu(1, used=2000)]])
    result = runner.invoke(cli_module.app, ["status"])
    assert result.exit_code == 0
    assert "Fake RTX" in result.stdout


def test_status_json(patch_probe):
    patch_probe([[gpu(0, used=1000, total=24000)]])
    result = runner.invoke(cli_module.app, ["status", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload[0]["index"] == 0
    assert payload[0]["memory_free_mb"] == 23000


def test_wait_prints_indices(patch_probe):
    patch_probe([[gpu(0, used=0)]])
    result = runner.invoke(cli_module.app, ["wait", "--json"])
    assert result.exit_code == 0
    assert json.loads(result.stdout) == {"indices": [0]}


def test_wait_times_out_exit_code(patch_probe):
    patch_probe([[gpu(0, used=24000)]])
    result = runner.invoke(
        cli_module.app,
        ["wait", "--min-free-mb", "8000", "--timeout", "0", "--poll", "0"],
    )
    assert result.exit_code == cli_module.EXIT_TIMEOUT


def test_run_executes_command_with_env(patch_probe, isolated_lock_dir):
    patch_probe([[gpu(0, used=0)]])
    result = runner.invoke(
        cli_module.app,
        ["run", "--", "sh", "-c", 'test "$CUDA_VISIBLE_DEVICES" = 0'],
    )
    assert result.exit_code == 0


def test_run_propagates_command_exit_code(patch_probe, isolated_lock_dir):
    patch_probe([[gpu(0, used=0)]])
    result = runner.invoke(cli_module.app, ["run", "--", "sh", "-c", "exit 7"])
    assert result.exit_code == 7


def test_run_without_command_errors(patch_probe):
    patch_probe([[gpu(0, used=0)]])
    result = runner.invoke(cli_module.app, ["run"])
    assert result.exit_code == 2
