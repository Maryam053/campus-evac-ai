"""Tests for congestion and the baseline evacuation run."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from src.simulator import congestion_delay, run_evacuation, spawn_classrooms

MAP_PATH = Path(__file__).resolve().parents[1] / "configs" / "campus_map.json"


def test_congestion_delay_is_zero_at_capacity() -> None:
    """An edge at its capacity adds no extra delay."""
    assert congestion_delay(base_time=4.0, occupancy=5, max_capacity=5) == 0.0


def test_congestion_delay_scales_with_overflow() -> None:
    """One person over capacity adds a fraction of the free-flow time."""
    delay = congestion_delay(base_time=4.0, occupancy=6, max_capacity=5)
    assert delay == pytest.approx(0.8)


def test_spawn_classrooms_uses_only_classrooms() -> None:
    """Every student is placed in one of the supplied classrooms."""
    classrooms = ["C101", "C201"]
    assigned = spawn_classrooms(classrooms, student_count=20, rng=random.Random(1))
    assert len(assigned) == 20
    assert set(assigned) <= set(classrooms)


def test_evacuation_finishes_for_one_hundred_students() -> None:
    """One hundred students all reach an exit, and the clock advances."""
    total_time = run_evacuation(MAP_PATH, student_count=100, seed=7)
    assert total_time > 0.0


def test_overcrowding_increases_evacuation_time() -> None:
    """More students on the same doors take longer than a single student."""
    alone = run_evacuation(MAP_PATH, student_count=1, seed=1)
    crowded = run_evacuation(MAP_PATH, student_count=100, seed=1)
    assert crowded > alone
