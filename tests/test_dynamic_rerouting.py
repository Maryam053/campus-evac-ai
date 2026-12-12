"""Integration tests verifying dynamic A* rerouting during a SimPy simulation."""

from __future__ import annotations

from pathlib import Path

from src.ai_simulator import run_dynamic_astar_evacuation


def map_path() -> Path:
    """Return path to configs/campus_map.json."""
    return Path(__file__).resolve().parents[1] / "configs" / "campus_map.json"


def test_dynamic_astar_evacuation_completes_with_hazard() -> None:
    """Dynamic A* simulation must run end-to-end with hazard activation at t=10s."""
    result = run_dynamic_astar_evacuation(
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


def test_dynamic_rerouting_triggers_during_simpy_run() -> None:
    """Students must actively recalculate routes during a live simulation when transit hallways block."""
    total_reroutes = 0
    for seed in range(10):
        result = run_dynamic_astar_evacuation(
            config_path=map_path(),
            student_count=100,
            seed=seed,
            hazard_time=2.0,
            replan_on_congestion=True,
        )
        total_reroutes += result.reroute_events

    assert total_reroutes > 0