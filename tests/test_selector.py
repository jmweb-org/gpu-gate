from __future__ import annotations

import pytest
from tests.conftest import gpu

from gpu_gate.models import Requirements
from gpu_gate.selector import NotEnoughGPUs, eligible, rank, select


def test_eligible_respects_min_free_memory():
    req = Requirements(min_free_mb=8000)
    assert eligible(gpu(0, total=24000, used=10000), req) is True
    assert eligible(gpu(0, total=24000, used=20000), req) is False


def test_eligible_respects_max_utilization():
    req = Requirements(max_utilization_pct=30)
    assert eligible(gpu(0, util=10), req) is True
    assert eligible(gpu(0, util=80), req) is False


def test_eligible_respects_exclude_and_include():
    assert eligible(gpu(2), Requirements(exclude=frozenset({2}))) is False
    assert eligible(gpu(2), Requirements(include=frozenset({0, 1}))) is False
    assert eligible(gpu(1), Requirements(include=frozenset({0, 1}))) is True


def test_rank_orders_by_free_memory_then_util_then_index():
    ranked = rank(
        [
            gpu(0, total=24000, used=12000, util=0),  # 12000 free
            gpu(1, total=24000, used=0, util=50),  # 24000 free, busy
            gpu(2, total=24000, used=0, util=10),  # 24000 free, idle
        ]
    )
    assert [g.index for g in ranked] == [2, 1, 0]


def test_select_returns_best_gpu():
    selection = select(
        [gpu(0, used=12000), gpu(1, used=0)],
        Requirements(count=1),
    )
    assert selection.indices == (1,)
    assert selection.cuda_visible_devices == "1"


def test_select_multiple_gpus_indices_are_sorted():
    selection = select(
        [gpu(0, used=0), gpu(1, used=6000), gpu(2, used=0)],
        Requirements(count=2),
    )
    assert selection.indices == (0, 2)
    assert selection.cuda_visible_devices == "0,2"


def test_select_raises_when_not_enough():
    with pytest.raises(NotEnoughGPUs) as info:
        select([gpu(0, used=20000)], Requirements(count=1, min_free_mb=8000))
    assert info.value.requested == 1
    assert info.value.available == 0


def test_requirements_validation():
    with pytest.raises(ValueError):
        Requirements(count=0)
    with pytest.raises(ValueError):
        Requirements(max_utilization_pct=120)
    with pytest.raises(ValueError):
        Requirements(min_free_mb=-1)
