"""Constraint Satisfaction Problem (CSP) exit and corridor allocator using Google OR-Tools.

Models student exit assignment and bottleneck flow allocation as a Constraint
Programming (CP-SAT) problem so that:
1. Every evacuable student is assigned to exactly one safe, reachable exit.
2. Corridor/exit edge flow respects strict max_capacity wave limits.
3. Load is balanced across exits (E1 and E2) to minimize maximum congestion time.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import networkx as nx
from ortools.sat.python import cp_model

try:
    from src.hazard_model import HazardState, get_effective_edge_time
    from src.search_planner import exit_nodes
except ImportError:
    from hazard_model import HazardState, get_effective_edge_time
    from search_planner import exit_nodes

logger = logging.getLogger(__name__)


@dataclass
class AllocationPlan:
    """Result of solving the CSP exit allocation problem."""

    status: str
    assignments: dict[int, str]
    exit_loads: dict[str, int]
    max_exit_waves: int


def _safe_shortest_path_to_exit(
    graph: nx.DiGraph,
    source: str,
    target_exit: str,
    hazard_state: Optional[HazardState] = None,
) -> Optional[list[str]]:
    """Return the lowest-time safe path from source to a specific exit, or None."""
    if source not in graph or target_exit not in graph:
        return None
    if source == target_exit:
        return [source]

    safe_graph = nx.DiGraph()
    for node, attrs in graph.nodes(data=True):
        safe_graph.add_node(node, **attrs)

    for u, v in graph.edges():
        eff_time = get_effective_edge_time(graph, u, v, hazard_state)
        if eff_time < float("inf"):
            safe_graph.add_edge(u, v, weight=eff_time)

    try:
        return list(
            nx.dijkstra_path(safe_graph, source=source, target=target_exit, weight="weight")
        )
    except nx.NetworkXNoPath:
        return None


def _exit_entry_capacity(
    graph: nx.DiGraph,
    target_exit: str,
    hazard_state: Optional[HazardState] = None,
) -> int:
    """Return total safe incoming edge max_capacity leading directly into target_exit."""
    total_cap = 0
    for u, _ in graph.in_edges(target_exit):
        if get_effective_edge_time(graph, u, target_exit, hazard_state) < float("inf"):
            total_cap += int(graph.edges[u, target_exit]["max_capacity"])
    return max(1, total_cap)


def solve_exit_allocation(
    graph: nx.DiGraph,
    student_locations: list[str],
    hazard_state: Optional[HazardState] = None,
    current_exit_occupancy: Optional[dict[str, int]] = None,
    max_per_exit_override: Optional[int] = None,
) -> AllocationPlan:
    """Assign each student to an exit using OR-Tools CP-SAT subject to capacity constraints.

    Decision Variables:
        x[i, e] in {0, 1}: 1 if student i is assigned to exit e, else 0.

    Hard Constraints:
        1. Reachability: x[i, e] == 0 if no hazard-free path exists from student i's
           current location to exit e.
        2. Single Assignment: For every evacuable student i, sum_e x[i, e] == 1.
        3. Optional Hard Cap: If max_per_exit_override is given, total students
           assigned to exit e cannot exceed max_per_exit_override.

    Objective (Minimax Load Balancing):
        Minimize the maximum capacity-normalized congestion load across all exits:
        ceil((assigned_to_e + existing_occupancy_e) / entry_capacity_e) * 100 + travel_cost
        so students automatically split between E1 and E2 instead of overcrowding one exit.

    Args:
        graph: Directed campus graph.
        student_locations: Current node ID for each student (index 0..N-1).
        hazard_state: Optional active HazardState.
        current_exit_occupancy: Optional count of students already queued at each exit.
        max_per_exit_override: Optional strict cap on students assigned per exit.

    Returns:
        AllocationPlan mapping student index -> chosen exit ID.
    """
    exits = exit_nodes(graph)
    if not exits:
        raise ValueError("Campus graph has no exit nodes")

    num_students = len(student_locations)
    if num_students == 0:
        return AllocationPlan(
            status="OPTIMAL",
            assignments={},
            exit_loads={e: 0 for e in exits},
            max_exit_waves=0,
        )

    existing_occ = current_exit_occupancy or {}
    exit_caps = {e: _exit_entry_capacity(graph, e, hazard_state) for e in exits}

    # Precompute reachability and base travel time from each unique node to each exit
    unique_nodes = set(student_locations)
    reach_cost: dict[tuple[str, str], Optional[int]] = {}
    for node in unique_nodes:
        for e in exits:
            path = _safe_shortest_path_to_exit(graph, node, e, hazard_state)
            if path is None:
                reach_cost[(node, e)] = None
            else:
                cost_sec = sum(
                    get_effective_edge_time(graph, u, v, hazard_state)
                    for u, v in zip(path, path[1:])
                )
                reach_cost[(node, e)] = max(1, int(round(cost_sec)))

    model = cp_model.CpModel()

    # Decision variables x[i, e]
    x: dict[tuple[int, str], cp_model.IntVar] = {}
    evacuable_indices: list[int] = []

    for i, loc in enumerate(student_locations):
        valid_exits_for_student: list[cp_model.IntVar] = []
        for e in exits:
            var = model.NewBoolVar(f"x_{i}_{e}")
            x[(i, e)] = var
            if reach_cost[(loc, e)] is None:
                # Hard constraint: cannot assign student to unreachable exit
                model.Add(var == 0)
            else:
                valid_exits_for_student.append(var)

        if valid_exits_for_student:
            # Hard constraint: each reachable student gets exactly 1 exit
            model.Add(sum(valid_exits_for_student) == 1)
            evacuable_indices.append(i)

    # Exit load variables and wave-balancing constraints
    exit_load_vars: dict[str, cp_model.IntVar] = {}
    wave_vars: list[cp_model.IntVar] = []
    max_possible = num_students + sum(existing_occ.values()) + 1

    for e in exits:
        occ_offset = int(existing_occ.get(e, 0))
        load_var = model.NewIntVar(0, max_possible, f"load_{e}")
        model.Add(
            load_var == occ_offset + sum(x[(i, e)] for i in evacuable_indices)
        )
        exit_load_vars[e] = load_var

        if max_per_exit_override is not None:
            model.Add(load_var <= max_per_exit_override)

        # Waves needed to clear exit e at entry capacity: waves * cap >= load
        cap = exit_caps[e]
        waves_var = model.NewIntVar(0, max_possible, f"waves_{e}")
        model.Add(waves_var * cap >= load_var)
        wave_vars.append(waves_var)

    # Minimax objective variable: peak waves across all exits
    peak_waves = model.NewIntVar(0, max_possible, "peak_waves")
    for w_var in wave_vars:
        model.Add(peak_waves >= w_var)

    # Secondary objective: total travel time across all assigned students
    total_travel_terms = []
    for i in evacuable_indices:
        loc = student_locations[i]
        for e in exits:
            cost = reach_cost[(loc, e)]
            if cost is not None:
                total_travel_terms.append(cost * x[(i, e)])

    # Prioritize minimizing peak exit congestion waves, then total travel seconds
    model.Minimize(peak_waves * 1000 + sum(total_travel_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 5.0
    status_code = solver.Solve(model)
    status_name = solver.StatusName(status_code)

    if status_code not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise ValueError(f"CSP solver failed to find feasible exit allocation: {status_name}")

    assignments: dict[int, str] = {}
    for i in evacuable_indices:
        for e in exits:
            if solver.Value(x[(i, e)]) == 1:
                assignments[i] = e
                break

    exit_loads = {
        e: int(sum(1 for assigned_e in assignments.values() if assigned_e == e))
        for e in exits
    }

    logger.info(
        "CSP exit allocation (%s): assigned %d/%d students -> loads=%s, peak_waves=%d",
        status_name,
        len(assignments),
        num_students,
        exit_loads,
        solver.Value(peak_waves),
    )

    return AllocationPlan(
        status=status_name,
        assignments=assignments,
        exit_loads=exit_loads,
        max_exit_waves=int(solver.Value(peak_waves)),
    )