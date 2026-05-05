from __future__ import annotations

from gpu_gate.lock import GpuClaim, is_locked


def test_unclaimed_gpu_is_not_locked(isolated_lock_dir):
    assert is_locked(0) is False


def test_claim_marks_gpu_locked_for_others(isolated_lock_dir):
    with GpuClaim((0,)):
        assert is_locked(0) is True
    assert is_locked(0) is False


def test_claim_releases_on_exit(isolated_lock_dir):
    claim = GpuClaim((1, 2))
    with claim:
        assert is_locked(1) is True
        assert is_locked(2) is True
    assert is_locked(1) is False
    assert is_locked(2) is False


def test_independent_indices_do_not_interfere(isolated_lock_dir):
    with GpuClaim((0,)):
        assert is_locked(0) is True
        assert is_locked(3) is False
