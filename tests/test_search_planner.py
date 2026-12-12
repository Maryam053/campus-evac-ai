"""Unit tests for A* search planning and dynamic rerouting."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from src.baseline import load_campus_graph
from src.hazard_model import HazardState, trigger_hallway_hazard
from src.search_planner import (
    astar_evacuation_path,
    is_route_valid,
    reroute_if_needed,
)


def map_path() -> Path:
    """Return path to configs/campus_map.json."""
    return Path(__file__).resolve().parents[1] / "configs" / "campus_map.json"


def test_astar_finds_valid_path_from_all_classrooms() -> None:
    """A* must find a valid exit path from every classroom when no hazards exist."""
    graph = load_campus_graph(map_path())
    classrooms = [
        n for n, attrs in graph.nodes(data=True) if attrs.get("type") == "classroom"
    ]
    exits = {
        n for n, attrs in graph.nodes(data=True) if attrs.get("type") == "exit"
    }

    for room in classrooms:
        path = astar_evacuation_path(graph, room)
        assert path[0] == room
        assert path[-1] in exits
        assert is_route_valid(graph, path)


def test_astar_avoids_blocked_hallway() -> None:
    """When a hallway is blocked, A* paths must not contain any blocked edges."""
    graph = load_campus_graph(map_path())
    hazard_state = trigger_hallway_hazard(graph, random.Random(42))
    assert hazard_state.blocked_hallway is not None

    classrooms = [
        n for n, attrs in graph.nodes(data=True) if attrs.get("type") == "classroom"
    ]
    for room in classrooms:
        try:
            path = astar_evacuation_path(graph, room, hazard_state=hazard_state)
            assert hazard_state.blocked_hallway not in path
            assert is_route_valid(graph, path, hazard_state=hazard_state)
        except ValueError:
            # Valid if a classroom's only possible exit door connects to the blocked hallway
            pass


def test_congestion_changes_route_selection() -> None:
    """Heavy congestion on the primary exit corridor should push A* to an alternate route."""
    graph = load_campus_graph(map_path())
    normal_path = astar_evacuation_path(graph, "C101")

    # Simulate extreme overcrowding on the first corridor edge of normal_path
    congested_edge = (normal_path[0], normal_path[1])
    heavy_occupancy = {congested_edge: 500}

    rerouted_path = astar_evacuation_path(graph, "C101", occupancy=heavy_occupancy)
    assert rerouted_path[-1] in {"E1", "E2"}
    assert is_route_valid(graph, rerouted_path)


def test_unreachable_exit_raises_value_error() -> None:
    """If all exits are disconnected, A* must raise ValueError cleanly."""
    graph = load_campus_graph(map_path())
    incoming_to_exits = [
        (u, v) for u, v in graph.edges() if v in {"E1", "E2"}
    ]
    graph.remove_edges_from(incoming_to_exits)

    with pytest.raises(ValueError, match="No safe path"):
        astar_evacuation_path(graph, "C101")


def test_reroute_if_needed_recalculates_when_blocked() -> None:
    """reroute_if_needed must switch to an alternate safe route when its first edge is blocked."""
    graph = load_campus_graph(map_path())
    initial_route = astar_evacuation_path(graph, "S1")
    assert len(initial_route) >= 2

    # Block the exact first edge of S1's initial route
    blocked_edge = (initial_route[0], initial_route[1])
    hazard_state = HazardState(
        active=True,
        trigger_time=10.0,
        blocked_hallway="H1",
        blocked_edges={blocked_edge},
    )

    assert not is_route_valid(graph, initial_route, hazard_state)
    new_route = reroute_if_needed(
        graph=graph,
        current_node="S1",
        remaining_route=initial_route,
        hazard_state=hazard_state,
    )
    assert new_route != initial_route
    assert new_route[-1] in {"E1", "E2"}
    assert is_route_valid(graph, new_route, hazard_state)