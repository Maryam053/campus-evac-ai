"""Integration tests for the full AI simulator (CSP + A* + Hazards + SimPy Resources)."""

from __future__ import annotations

from pathlib import Path

from src.ai_simulator import run_full_ai_evacuation


def map_path() -> Path:
    """Return path to configs/campus_map.json."""
    return Path(__file__).resolve().parents[1] / "configs" / "campus_map.json"


def test_full_ai_evacuation_runs_end_to_end() -> None:
    """Full AI pipeline (CSP + A* + Hazards) must complete cleanly for 100 students."""
    result = run_full_ai_evacuation(
        config_path=map_path(),
        student_count=100,
        seed=42,
        hazard_time=10.0,
    )
    assert result.total_students == 100
    assert result.evacuated_count + result.stuck_count == 100
    assert result.evacuated_count > 0
    assert result.blocked_hallway in {"H1", "H2", "H3", "H4"}
    assert result.total_evacuation_time > 0.0


def test_full_ai_is_reproducible_with_same_seed() -> None:
    """Identical random seeds must yield identical evacuation metrics."""
    r1 = run_full_ai_evacuation(config_path=map_path(), student_count=50, seed=7)
    r2 = run_full_ai_evacuation(config_path=map_path(), student_count=50, seed=7)

    assert r1.evacuated_count == r2.evacuated_count
    assert r1.stuck_count == r2.stuck_count
    assert r1.blocked_hallway == r2.blocked_hallway
    assert r1.total_evacuation_time == r2.total_evacuation_time