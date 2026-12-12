"""Probabilistic hazard model for fire blockages and smoke delays.

At a configured trigger time (default t = 10.0s), this module randomly selects
one main hallway to block completely and applies probabilistic smoke delays
(default 20% chance) to adjacent hallways.
"""

from __future__ import annotations

import logging
import random
from collections.abc import Generator
from dataclasses import dataclass, field
from typing import Optional

import networkx as nx
import simpy

logger = logging.getLogger(__name__)

DEFAULT_HAZARD_TIME: float = 10.0
DEFAULT_SMOKE_PROBABILITY: float = 0.20
DEFAULT_SMOKE_MULTIPLIER: float = 1.5


@dataclass
class HazardState:
    """Tracks active blockages and smoke delays on the campus graph."""

    active: bool = False
    trigger_time: float = DEFAULT_HAZARD_TIME
    blocked_hallway: Optional[str] = None
    blocked_edges: set[tuple[str, str]] = field(default_factory=set)
    smoky_hallways: set[str] = field(default_factory=set)
    smoky_edges: set[tuple[str, str]] = field(default_factory=set)
    smoke_multiplier: float = DEFAULT_SMOKE_MULTIPLIER

    def is_edge_blocked(self, u: str, v: str) -> bool:
        """Return True if the directed edge (u, v) is blocked by a hazard."""
        return (u, v) in self.blocked_edges

    def edge_time_multiplier(self, u: str, v: str) -> float:
        """Return the travel-time multiplier for edge (u, v) due to smoke."""
        if (u, v) in self.smoky_edges:
            return self.smoke_multiplier
        return 1.0


def hallway_ids(graph: nx.DiGraph) -> list[str]:
    """Return sorted node IDs whose type is 'hallway'."""
    return sorted(
        node
        for node, attrs in graph.nodes(data=True)
        if attrs.get("type") == "hallway"
    )


def adjacent_hallways(graph: nx.DiGraph, target_hallway: str) -> list[str]:
    """Return sorted hallway node IDs directly connected to target_hallway."""
    all_hallways = set(hallway_ids(graph))
    neighbors: set[str] = set()

    for neighbor in graph.successors(target_hallway):
        if neighbor in all_hallways and neighbor != target_hallway:
            neighbors.add(neighbor)

    for neighbor in graph.predecessors(target_hallway):
        if neighbor in all_hallways and neighbor != target_hallway:
            neighbors.add(neighbor)

    return sorted(neighbors)


def initialize_graph_hazard_attributes(graph: nx.DiGraph) -> None:
    """Set default hazard attributes on all edges of the graph."""
    for u, v in graph.edges():
        graph.edges[u, v]["blocked"] = False
        graph.edges[u, v]["smoke_multiplier"] = 1.0


def trigger_hallway_hazard(
    graph: nx.DiGraph,
    rng: random.Random,
    trigger_time: float = DEFAULT_HAZARD_TIME,
    smoke_probability: float = DEFAULT_SMOKE_PROBABILITY,
    smoke_multiplier: float = DEFAULT_SMOKE_MULTIPLIER,
) -> HazardState:
    """Activate a random hallway blockage and probabilistic adjacent smoke.

    Args:
        graph: Directed campus graph loaded by load_campus_graph().
        rng: Reproducible random.Random instance.
        trigger_time: Simulation timestamp when the hazard occurs.
        smoke_probability: Probability (0.0 to 1.0) that each adjacent hallway
            experiences smoke slowdown.
        smoke_multiplier: Factor multiplying base_time on smoky edges.

    Returns:
        A populated HazardState describing blocked and smoky edges.

    Raises:
        ValueError: If no hallway nodes exist or probabilities are invalid.
    """
    if not (0.0 <= smoke_probability <= 1.0):
        raise ValueError("smoke_probability must be between 0.0 and 1.0")
    if smoke_multiplier < 1.0:
        raise ValueError("smoke_multiplier must be at least 1.0")

    hallways = hallway_ids(graph)
    if not hallways:
        raise ValueError("Campus graph has no hallway nodes to block")

    initialize_graph_hazard_attributes(graph)

    chosen_hallway = rng.choice(hallways)
    blocked_edges: set[tuple[str, str]] = set()

    # Block every incoming and outgoing edge connected to the chosen hallway
    for u, v in graph.edges():
        if u == chosen_hallway or v == chosen_hallway:
            blocked_edges.add((u, v))
            graph.edges[u, v]["blocked"] = True

    # Apply 20% probability of smoke to each adjacent hallway
    smoky_hallways: set[str] = set()
    smoky_edges: set[tuple[str, str]] = set()
    for adj in adjacent_hallways(graph, chosen_hallway):
        if rng.random() < smoke_probability:
            smoky_hallways.add(adj)
            for u, v in graph.edges():
                if (u == adj or v == adj) and (u, v) not in blocked_edges:
                    smoky_edges.add((u, v))
                    graph.edges[u, v]["smoke_multiplier"] = smoke_multiplier

    state = HazardState(
        active=True,
        trigger_time=trigger_time,
        blocked_hallway=chosen_hallway,
        blocked_edges=blocked_edges,
        smoky_hallways=smoky_hallways,
        smoky_edges=smoky_edges,
        smoke_multiplier=smoke_multiplier,
    )
    logger.info(
        "Hazard triggered at t=%.1fs: blocked hallway %s (%d edges), smoky hallways=%s",
        trigger_time,
        chosen_hallway,
        len(blocked_edges),
        sorted(smoky_hallways),
    )
    return state


def hazard_process(
    env: simpy.Environment,
    graph: nx.DiGraph,
    state: HazardState,
    seed: int | None = None,
    trigger_time: float = DEFAULT_HAZARD_TIME,
    smoke_probability: float = DEFAULT_SMOKE_PROBABILITY,
    smoke_multiplier: float = DEFAULT_SMOKE_MULTIPLIER,
) -> Generator[simpy.Event, None, None]:
    """SimPy process that waits until trigger_time and activates the hazard."""
    initialize_graph_hazard_attributes(graph)
    if trigger_time > 0:
        yield env.timeout(trigger_time)

    rng = random.Random(seed)
    new_state = trigger_hallway_hazard(
        graph=graph,
        rng=rng,
        trigger_time=float(env.now),
        smoke_probability=smoke_probability,
        smoke_multiplier=smoke_multiplier,
    )
    state.active = new_state.active
    state.trigger_time = new_state.trigger_time
    state.blocked_hallway = new_state.blocked_hallway
    state.blocked_edges = new_state.blocked_edges
    state.smoky_hallways = new_state.smoky_hallways
    state.smoky_edges = new_state.smoky_edges
    state.smoke_multiplier = new_state.smoke_multiplier


def get_effective_edge_time(
    graph: nx.DiGraph,
    u: str,
    v: str,
    state: Optional[HazardState] = None,
) -> float:
    """Return effective base travel time for (u, v), or inf if blocked.

    Raises:
        KeyError: If edge (u, v) is not in the graph.
    """
    edge = graph.edges[u, v]
    if state is not None and state.is_edge_blocked(u, v):
        return float("inf")
    if edge.get("blocked", False):
        return float("inf")

    base_time = float(edge["base_time"])
    multiplier = (
        state.edge_time_multiplier(u, v)
        if state is not None
        else float(edge.get("smoke_multiplier", 1.0))
    )
    return base_time * multiplier