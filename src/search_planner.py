"""Informed A* search and dynamic route recalculation for campus evacuation.

Combines hazard awareness (blocked hallways and smoke multipliers) with live
congestion estimates to compute optimal evacuation routes and replan when
hazards activate mid-simulation.
"""

from __future__ import annotations

import logging
from typing import Optional

import networkx as nx

try:
    from src.hazard_model import HazardState, get_effective_edge_time
    from src.simulator import congestion_delay
except ImportError:  # Support running scripts directly from src/
    from hazard_model import HazardState, get_effective_edge_time
    from simulator import congestion_delay

logger = logging.getLogger(__name__)


def exit_nodes(graph: nx.DiGraph) -> list[str]:
    """Return sorted node IDs whose type is 'exit'."""
    return sorted(
        node
        for node, attrs in graph.nodes(data=True)
        if attrs.get("type") == "exit"
    )


def edge_traversal_cost(
    graph: nx.DiGraph,
    u: str,
    v: str,
    hazard_state: Optional[HazardState] = None,
    occupancy: Optional[dict[tuple[str, str], int]] = None,
) -> float:
    """Compute estimated traversal time for directed edge (u, v).

    Combines effective hazard travel time (infinite if blocked, scaled if
    smoky) with predicted congestion delay based on current occupancy.
    """
    effective_time = get_effective_edge_time(graph, u, v, hazard_state)
    if effective_time == float("inf"):
        return float("inf")

    if occupancy is None:
        return effective_time

    current_people = occupancy.get((u, v), 0)
    max_capacity = int(graph.edges[u, v]["max_capacity"])
    predicted_delay = congestion_delay(
        base_time=effective_time,
        occupancy=current_people + 1,
        max_capacity=max_capacity,
    )
    return effective_time + predicted_delay


def _min_stairwell_cost(graph: nx.DiGraph) -> float:
    """Return the lowest base_time among edges connecting Floor 2 to Floor 1."""
    min_cost = float("inf")
    for u, v, attrs in graph.edges(data=True):
        u_floor = int(graph.nodes[u].get("floor", 1))
        v_floor = int(graph.nodes[v].get("floor", 1))
        if u_floor > v_floor:
            base_t = float(attrs["base_time"])
            if base_t < min_cost:
                min_cost = base_t
    return 0.0 if min_cost == float("inf") else min_cost


def admissible_heuristic(
    graph: nx.DiGraph,
    node: str,
    goal_exit: str,
    min_floor_drop_cost: float,
) -> float:
    """Admissible A* heuristic estimating minimum remaining travel time."""
    if node == goal_exit:
        return 0.0
    node_floor = int(graph.nodes[node].get("floor", 1))
    goal_floor = int(graph.nodes[goal_exit].get("floor", 1))
    if node_floor > goal_floor:
        return min_floor_drop_cost * (node_floor - goal_floor)
    return 0.0


def build_routable_subgraph(
    graph: nx.DiGraph,
    hazard_state: Optional[HazardState] = None,
    occupancy: Optional[dict[tuple[str, str], int]] = None,
) -> nx.DiGraph:
    """Create a graph containing only passable edges with 'cost' weights."""
    routable = nx.DiGraph()
    for node, attrs in graph.nodes(data=True):
        routable.add_node(node, **attrs)

    for u, v in graph.edges():
        cost = edge_traversal_cost(graph, u, v, hazard_state, occupancy)
        if cost < float("inf"):
            routable.add_edge(u, v, cost=cost)

    return routable


def astar_path_to_target_exit(
    graph: nx.DiGraph,
    source: str,
    target_exit: str,
    hazard_state: Optional[HazardState] = None,
    occupancy: Optional[dict[tuple[str, str], int]] = None,
) -> list[str]:
    """Find the lowest-cost safe path from source to a specific target_exit using A*."""
    if source not in graph:
        raise KeyError(source)
    if target_exit not in graph:
        raise KeyError(target_exit)
    if source == target_exit:
        return [source]

    routable = build_routable_subgraph(graph, hazard_state, occupancy)
    min_drop = _min_stairwell_cost(graph)

    try:
        return list(
            nx.astar_path(
                routable,
                source=source,
                target=target_exit,
                heuristic=lambda n, g: admissible_heuristic(
                    routable, n, target_exit, min_drop
                ),
                weight="cost",
            )
        )
    except nx.NetworkXNoPath as exc:
        raise ValueError(f"No safe path from {source} to exit {target_exit}") from exc


def astar_evacuation_path(
    graph: nx.DiGraph,
    source: str,
    hazard_state: Optional[HazardState] = None,
    occupancy: Optional[dict[tuple[str, str], int]] = None,
) -> list[str]:
    """Find the lowest-cost safe path from source to any reachable exit using A*."""
    if source not in graph:
        raise KeyError(source)

    exits = exit_nodes(graph)
    if not exits:
        raise ValueError("Campus graph has no exit nodes")

    if source in exits:
        return [source]

    routable = build_routable_subgraph(graph, hazard_state, occupancy)
    min_drop = _min_stairwell_cost(graph)

    best_path: Optional[list[str]] = None
    best_cost: float = float("inf")

    for target_exit in exits:
        if target_exit not in routable:
            continue
        try:
            path = nx.astar_path(
                routable,
                source=source,
                target=target_exit,
                heuristic=lambda n, g, exit_id=target_exit: admissible_heuristic(
                    routable, n, exit_id, min_drop
                ),
                weight="cost",
            )
            total_cost = nx.path_weight(routable, path, weight="cost")
            if (total_cost, target_exit) < (best_cost, best_path[-1] if best_path else ""):
                best_cost = total_cost
                best_path = list(path)
        except nx.NetworkXNoPath:
            logger.debug("A* found no passable path from %s to %s", source, target_exit)

    if best_path is None:
        raise ValueError(f"No safe path from {source} to any exit")

    return best_path


def is_route_valid(
    graph: nx.DiGraph,
    route: list[str],
    hazard_state: Optional[HazardState] = None,
) -> bool:
    """Return True if every edge in route exists and is not blocked by a hazard."""
    if len(route) < 2:
        return len(route) == 1 and graph.nodes.get(route[0], {}).get("type") == "exit"

    for u, v in zip(route, route[1:]):
        if not graph.has_edge(u, v):
            return False
        if get_effective_edge_time(graph, u, v, hazard_state) == float("inf"):
            return False
    return True


def reroute_if_needed(
    graph: nx.DiGraph,
    current_node: str,
    remaining_route: list[str],
    hazard_state: Optional[HazardState] = None,
    occupancy: Optional[dict[tuple[str, str], int]] = None,
    force_replan: bool = False,
    preferred_exit: Optional[str] = None,
) -> list[str]:
    """Recalculate an A* evacuation path if blocked or replanning is forced."""
    if not force_replan and remaining_route and remaining_route[0] == current_node:
        if is_route_valid(graph, remaining_route, hazard_state):
            return remaining_route

    if preferred_exit is not None:
        try:
            return astar_path_to_target_exit(
                graph=graph,
                source=current_node,
                target_exit=preferred_exit,
                hazard_state=hazard_state,
                occupancy=occupancy,
            )
        except ValueError:
            logger.debug(
                "Preferred exit %s unreachable from %s; falling back to any reachable exit",
                preferred_exit,
                current_node,
            )

    return astar_evacuation_path(
        graph=graph,
        source=current_node,
        hazard_state=hazard_state,
        occupancy=occupancy,
    )