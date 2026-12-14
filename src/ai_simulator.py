"""SimPy discrete-event evacuation simulator with A*, CSP, and Probabilistic Hazards.

Provides:
1. run_dynamic_astar_evacuation(): A* + dynamic rerouting under mid-run hazards.
2. run_full_ai_evacuation(): Full AI pipeline combining Google OR-Tools CSP
   exit allocation, SimPy Resource capacity gates on bottlenecks, and dynamic A*
   rerouting when hazards activate.
"""

from __future__ import annotations

import logging
import random
from collections.abc import Generator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import networkx as nx
import simpy

try:
    from src.baseline import load_campus_graph
    from src.csp_allocator import solve_exit_allocation
    from src.hazard_model import (
        DEFAULT_HAZARD_TIME,
        DEFAULT_SMOKE_MULTIPLIER,
        DEFAULT_SMOKE_PROBABILITY,
        HazardState,
        get_effective_edge_time,
        hazard_process,
    )
    from src.search_planner import (
        astar_evacuation_path,
        astar_path_to_target_exit,
        reroute_if_needed,
    )
    from src.simulator import (
        DEFAULT_STUDENT_COUNT,
        classroom_ids,
        congestion_delay,
        spawn_classrooms,
    )
except ImportError:
    from baseline import load_campus_graph
    from csp_allocator import solve_exit_allocation
    from hazard_model import (
        DEFAULT_HAZARD_TIME,
        DEFAULT_SMOKE_MULTIPLIER,
        DEFAULT_SMOKE_PROBABILITY,
        HazardState,
        get_effective_edge_time,
        hazard_process,
    )
    from search_planner import (
        astar_evacuation_path,
        astar_path_to_target_exit,
        reroute_if_needed,
    )
    from simulator import (
        DEFAULT_STUDENT_COUNT,
        classroom_ids,
        congestion_delay,
        spawn_classrooms,
    )

logger = logging.getLogger(__name__)


@dataclass
class DynamicEvacuationResult:
    """Summary metrics from an AI evacuation simulation."""

    total_students: int
    evacuated_count: int
    stuck_count: int
    reroute_events: int
    total_evacuation_time: float
    average_evacuation_time: float
    blocked_hallway: Optional[str] = None
    smoky_hallways: list[str] = field(default_factory=list)
    max_observed_edge_overflow: int = 0


def _dynamic_walk_to_exit(
    env: simpy.Environment,
    graph: nx.DiGraph,
    origin: str,
    hazard_state: HazardState,
    occupancy: dict[tuple[str, str], int],
    completion_times: list[float],
    stuck_students: list[str],
    reroute_counter: list[int],
    replan_on_congestion: bool = True,
    preferred_exit: Optional[str] = None,
    edge_resources: Optional[dict[tuple[str, str], simpy.Resource]] = None,
    max_overflow_tracker: Optional[list[int]] = None,
) -> Generator[simpy.Event, None, None]:
    """SimPy process moving one student with node-by-node A* replanning and optional CSP/Resource gates."""
    current_node = origin
    try:
        if preferred_exit is not None:
            try:
                route = astar_path_to_target_exit(
                    graph=graph,
                    source=current_node,
                    target_exit=preferred_exit,
                    hazard_state=hazard_state,
                    occupancy=occupancy,
                )
            except ValueError:
                route = astar_evacuation_path(
                    graph=graph,
                    source=current_node,
                    hazard_state=hazard_state,
                    occupancy=occupancy,
                )
        else:
            route = astar_evacuation_path(
                graph=graph,
                source=current_node,
                hazard_state=hazard_state,
                occupancy=occupancy,
            )
    except ValueError:
        stuck_students.append(origin)
        yield env.timeout(0)
        return

    while len(route) >= 2:
        old_route = list(route)
        try:
            route = reroute_if_needed(
                graph=graph,
                current_node=current_node,
                remaining_route=route,
                hazard_state=hazard_state,
                occupancy=occupancy,
                force_replan=replan_on_congestion,
                preferred_exit=preferred_exit,
            )
        except ValueError:
            logger.debug("Student at %s trapped with no safe exit path", current_node)
            stuck_students.append(current_node)
            return

        if route != old_route:
            reroute_counter[0] += 1

        if len(route) < 2:
            break

        next_node = route[1]
        key = (current_node, next_node)
        effective_base = get_effective_edge_time(
            graph, current_node, next_node, hazard_state
        )

        if effective_base == float("inf"):
            continue

        capacity = int(graph.edges[current_node, next_node]["max_capacity"])

        if edge_resources is not None and key in edge_resources:
            # Enforce strict runtime capacity via SimPy Resource gate
            with edge_resources[key].request() as req:
                yield req
                # Re-verify edge did not become blocked while waiting in queue
                effective_base = get_effective_edge_time(
                    graph, current_node, next_node, hazard_state
                )
                if effective_base == float("inf"):
                    continue

                occupancy[key] = occupancy.get(key, 0) + 1
                if max_overflow_tracker is not None:
                    overflow = max(0, occupancy[key] - capacity)
                    if overflow > max_overflow_tracker[0]:
                        max_overflow_tracker[0] = overflow

                delay = congestion_delay(effective_base, occupancy[key], capacity)
                try:
                    yield env.timeout(effective_base + delay)
                finally:
                    occupancy[key] = max(0, occupancy[key] - 1)
        else:
            occupancy[key] = occupancy.get(key, 0) + 1
            if max_overflow_tracker is not None:
                overflow = max(0, occupancy[key] - capacity)
                if overflow > max_overflow_tracker[0]:
                    max_overflow_tracker[0] = overflow

            delay = congestion_delay(effective_base, occupancy[key], capacity)
            try:
                yield env.timeout(effective_base + delay)
            finally:
                occupancy[key] = max(0, occupancy[key] - 1)

        current_node = next_node
        route = route[1:]

    completion_times.append(float(env.now))


def run_dynamic_astar_evacuation(
    config_path: Path,
    student_count: int = DEFAULT_STUDENT_COUNT,
    seed: int | None = None,
    hazard_time: float = DEFAULT_HAZARD_TIME,
    smoke_probability: float = DEFAULT_SMOKE_PROBABILITY,
    smoke_multiplier: float = DEFAULT_SMOKE_MULTIPLIER,
    replan_on_congestion: bool = True,
) -> DynamicEvacuationResult:
    """Run a SimPy evacuation with mid-run hazards and dynamic A* rerouting."""
    graph = load_campus_graph(config_path)
    classrooms = classroom_ids(graph)
    rng = random.Random(seed)
    origins = spawn_classrooms(classrooms, student_count, rng)

    env = simpy.Environment()
    hazard_state = HazardState(trigger_time=hazard_time)
    hazard_seed = None if seed is None else seed + 1000

    env.process(
        hazard_process(
            env=env,
            graph=graph,
            state=hazard_state,
            seed=hazard_seed,
            trigger_time=hazard_time,
            smoke_probability=smoke_probability,
            smoke_multiplier=smoke_multiplier,
        )
    )

    occupancy: dict[tuple[str, str], int] = {}
    completion_times: list[float] = []
    stuck_students: list[str] = []
    reroute_counter: list[int] = [0]
    max_overflow_tracker: list[int] = [0]

    for origin in origins:
        env.process(
            _dynamic_walk_to_exit(
                env=env,
                graph=graph,
                origin=origin,
                hazard_state=hazard_state,
                occupancy=occupancy,
                completion_times=completion_times,
                stuck_students=stuck_students,
                reroute_counter=reroute_counter,
                replan_on_congestion=replan_on_congestion,
                max_overflow_tracker=max_overflow_tracker,
            )
        )

    env.run()

    evacuated = len(completion_times)
    stuck = len(stuck_students)
    total_time = max(completion_times) if completion_times else 0.0
    avg_time = sum(completion_times) / evacuated if evacuated > 0 else 0.0

    return DynamicEvacuationResult(
        total_students=student_count,
        evacuated_count=evacuated,
        stuck_count=stuck,
        reroute_events=reroute_counter[0],
        total_evacuation_time=total_time,
        average_evacuation_time=avg_time,
        blocked_hallway=hazard_state.blocked_hallway,
        smoky_hallways=sorted(hazard_state.smoky_hallways),
        max_observed_edge_overflow=max_overflow_tracker[0],
    )


def run_full_ai_evacuation(
    config_path: Path,
    student_count: int = DEFAULT_STUDENT_COUNT,
    seed: int | None = None,
    hazard_time: float = DEFAULT_HAZARD_TIME,
    smoke_probability: float = DEFAULT_SMOKE_PROBABILITY,
    smoke_multiplier: float = DEFAULT_SMOKE_MULTIPLIER,
) -> DynamicEvacuationResult:
    """Run the complete AI evacuation combining OR-Tools CSP, A* rerouting, and SimPy capacity gates."""
    graph = load_campus_graph(config_path)
    classrooms = classroom_ids(graph)
    rng = random.Random(seed)
    origins = spawn_classrooms(classrooms, student_count, rng)

    # Step 1: Solve global CSP exit assignment to balance load across E1 and E2
    csp_plan = solve_exit_allocation(graph=graph, student_locations=origins)

    env = simpy.Environment()
    hazard_state = HazardState(trigger_time=hazard_time)
    hazard_seed = None if seed is None else seed + 1000

    env.process(
        hazard_process(
            env=env,
            graph=graph,
            state=hazard_state,
            seed=hazard_seed,
            trigger_time=hazard_time,
            smoke_probability=smoke_probability,
            smoke_multiplier=smoke_multiplier,
        )
    )

    # Step 2: Create SimPy Resource capacity gates on bottleneck edges (stairwells & exit corridors)
    edge_resources: dict[tuple[str, str], simpy.Resource] = {}
    for u, v, attrs in graph.edges(data=True):
        u_type = graph.nodes[u].get("type")
        v_type = graph.nodes[v].get("type")
        if u_type == "stairwell" or v_type in {"stairwell", "exit"}:
            cap = max(1, int(attrs["max_capacity"]))
            edge_resources[(u, v)] = simpy.Resource(env, capacity=cap)

    occupancy: dict[tuple[str, str], int] = {}
    completion_times: list[float] = []
    stuck_students: list[str] = []
    reroute_counter: list[int] = [0]
    max_overflow_tracker: list[int] = [0]

    for idx, origin in enumerate(origins):
        assigned_exit = csp_plan.assignments.get(idx)
        env.process(
            _dynamic_walk_to_exit(
                env=env,
                graph=graph,
                origin=origin,
                hazard_state=hazard_state,
                occupancy=occupancy,
                completion_times=completion_times,
                stuck_students=stuck_students,
                reroute_counter=reroute_counter,
                replan_on_congestion=True,
                preferred_exit=assigned_exit,
                edge_resources=edge_resources,
                max_overflow_tracker=max_overflow_tracker,
            )
        )

    env.run()

    evacuated = len(completion_times)
    stuck = len(stuck_students)
    total_time = max(completion_times) if completion_times else 0.0
    avg_time = sum(completion_times) / evacuated if evacuated > 0 else 0.0

    return DynamicEvacuationResult(
        total_students=student_count,
        evacuated_count=evacuated,
        stuck_count=stuck,
        reroute_events=reroute_counter[0],
        total_evacuation_time=total_time,
        average_evacuation_time=avg_time,
        blocked_hallway=hazard_state.blocked_hallway,
        smoky_hallways=sorted(hazard_state.smoky_hallways),
        max_observed_edge_overflow=max_overflow_tracker[0],
    )