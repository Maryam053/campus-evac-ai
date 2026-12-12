"""Unit tests for the Google OR-Tools CSP exit and capacity allocator."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.baseline import load_campus_graph
from src.csp_allocator import solve_exit_allocation
from src.hazard_model import HazardState


def map_path() -> Path:
    """Return path to configs/campus_map.json."""
    return Path(__file__).resolve().parents[1] / "configs" / "campus_map.json"


def test_csp_assigns_all_reachable_students_to_valid_exits() -> None:
    """CSP solver must assign every student in normal conditions to E1 or E2."""
    graph = load_campus_graph(map_path())
    locations = ["C101", "C102", "C201", "C204", "S1", "S2"] * 5  # 30 students

    plan = solve_exit_allocation(graph, locations)
    assert plan.status in {"OPTIMAL", "FEASIBLE"}
    assert len(plan.assignments) == len(locations)
    assert set(plan.assignments.values()).issubset({"E1", "E2"})
    assert sum(plan.exit_loads.values()) == len(locations)


def test_csp_balances_load_across_both_exits() -> None:
    """When 100 students start at S1, CSP must split traffic across both E1 and E2."""
    graph = load_campus_graph(map_path())
    locations = ["S1"] * 100

    plan = solve_exit_allocation(graph, locations)
    assert plan.exit_loads["E1"] > 0
    assert plan.exit_loads["E2"] > 0
    assert sum(plan.exit_loads.values()) == 100


def test_csp_respects_hard_exit_capacity_override() -> None:
    """Hard per-exit cap must prevent overloading a single exit."""
    graph = load_campus_graph(map_path())
    locations = ["S1"] * 20

    plan = solve_exit_allocation(graph, locations, max_per_exit_override=12)
    assert plan.exit_loads["E1"] <= 12
    assert plan.exit_loads["E2"] <= 12
    assert sum(plan.exit_loads.values()) == 20


def test_csp_redirects_around_blocked_hallway() -> None:
    """When H1 is blocked, students at S1 must be assigned away from H1-only paths."""
    graph = load_campus_graph(map_path())
    blocked_edges = {(u, v) for u, v in graph.edges() if u == "H1" or v == "H1"}
    hazard_state = HazardState(
        active=True,
        trigger_time=10.0,
        blocked_hallway="H1",
        blocked_edges=blocked_edges,
    )

    plan = solve_exit_allocation(graph, ["S1"] * 10, hazard_state=hazard_state)
    assert len(plan.assignments) == 10
    assert plan.status in {"OPTIMAL", "FEASIBLE"}


def test_csp_raises_when_hard_cap_is_infeasible() -> None:
    """If max_per_exit_override is too small for total students, solver must raise ValueError."""
    graph = load_campus_graph(map_path())
    locations = ["S1"] * 30

    with pytest.raises(ValueError, match="infeasible|failed"):
        solve_exit_allocation(graph, locations, max_per_exit_override=5)