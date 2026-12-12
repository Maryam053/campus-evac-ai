"""Unit tests for the probabilistic hazard model."""

from __future__ import annotations

import math
import random
from pathlib import Path

import pytest
import simpy

from src.baseline import load_campus_graph
from src.hazard_model import (
    HazardState,
    adjacent_hallways,
    get_effective_edge_time,
    hallway_ids,
    hazard_process,
    trigger_hallway_hazard,
)


def map_path() -> Path:
    """Return path to configs/campus_map.json."""
    return Path(__file__).resolve().parents[1] / "configs" / "campus_map.json"


def test_hallway_ids_found() -> None:
    """Campus graph should expose H1, H2, H3, and H4 as hallway nodes."""
    graph = load_campus_graph(map_path())
    assert hallway_ids(graph) == ["H1", "H2", "H3", "H4"]


def test_hazard_blocks_one_hallway_reproducibly() -> None:
    """Same random seed must block the exact same hallway and edges."""
    g1 = load_campus_graph(map_path())
    g2 = load_campus_graph(map_path())

    state1 = trigger_hallway_hazard(g1, random.Random(123))
    state2 = trigger_hallway_hazard(g2, random.Random(123))

    assert state1.active is True
    assert state1.blocked_hallway in {"H1", "H2", "H3", "H4"}
    assert state1.blocked_hallway == state2.blocked_hallway
    assert state1.blocked_edges == state2.blocked_edges
    assert len(state1.blocked_edges) > 0

    for u, v in state1.blocked_edges:
        assert state1.is_edge_blocked(u, v) is True
        assert math.isinf(get_effective_edge_time(g1, u, v, state1))


def test_smoke_probability_on_adjacent_hallways() -> None:
    """Smoke probability 1.0 must affect adjacent hallways; 0.0 must affect none."""
    g_full_smoke = load_campus_graph(map_path())
    state_smoke = trigger_hallway_hazard(
        g_full_smoke, random.Random(7), smoke_probability=1.0, smoke_multiplier=1.5
    )
    neighbors = adjacent_hallways(g_full_smoke, state_smoke.blocked_hallway or "")
    assert state_smoke.smoky_hallways == set(neighbors)

    for u, v in state_smoke.smoky_edges:
        base_t = float(g_full_smoke.edges[u, v]["base_time"])
        eff_t = get_effective_edge_time(g_full_smoke, u, v, state_smoke)
        assert eff_t == pytest.approx(base_t * 1.5)

    g_no_smoke = load_campus_graph(map_path())
    state_clear = trigger_hallway_hazard(
        g_no_smoke, random.Random(7), smoke_probability=0.0
    )
    assert len(state_clear.smoky_hallways) == 0
    assert len(state_clear.smoky_edges) == 0


def test_hazard_simpy_process_triggers_at_10_seconds() -> None:
    """SimPy process must leave paths clear before t=10s and block at t=10s."""
    graph = load_campus_graph(map_path())
    state = HazardState()
    env = simpy.Environment()
    env.process(hazard_process(env, graph, state, seed=42, trigger_time=10.0))

    env.run(until=9.9)
    assert state.active is False
    assert len(state.blocked_edges) == 0

    env.run(until=10.1)
    assert state.active is True
    assert state.blocked_hallway in {"H1", "H2", "H3", "H4"}
    assert len(state.blocked_edges) > 0