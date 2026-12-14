"""Interactive 2-floor Matplotlib visualization for Campus Emergency Evacuation.

Runs the full AI evacuation simulator (OR-Tools CSP exit balancing + dynamic
A* rerouting + probabilistic hallway hazards) while recording second-by-second
agent coordinates so Matplotlib FuncAnimation renders a live evacuation replay.

Usage:
    python main.py                  # Opens live 2-floor evacuation window
    python main.py --students 80    # Customize student count
    python main.py --seed 42        # Reproduce a specific hazard scenario
    python main.py --speed 2.0      # Run playback 2x faster
    python main.py --headless       # Run simulation without GUI popup
"""

from __future__ import annotations

import argparse
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib.animation as animation
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import simpy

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
from src.simulator import classroom_ids, congestion_delay, spawn_classrooms

logger = logging.getLogger(__name__)

# Clean 2D coordinates (x, y) per floor for the 20-node campus map
NODE_POSITIONS: dict[str, tuple[float, float]] = {
    # Floor 1 (Ground Floor)
    "C101": (1.0, 4.0),
    "C102": (3.0, 4.0),
    "C103": (5.0, 4.0),
    "C104": (1.0, 1.0),
    "C105": (3.0, 1.0),
    "C106": (5.0, 1.0),
    "H1": (2.0, 2.5),
    "H2": (4.0, 2.5),
    "S1": (6.2, 2.5),
    "E1": (2.0, 0.2),
    "E2": (4.0, 0.2),
    # Floor 2 (Upper Floor)
    "C201": (1.0, 4.0),
    "C202": (3.0, 4.0),
    "C203": (5.0, 4.0),
    "C204": (1.0, 1.0),
    "C205": (3.0, 1.0),
    "C206": (5.0, 1.0),
    "H3": (2.0, 2.5),
    "H4": (4.0, 2.5),
    "S2": (6.2, 2.5),
}


@dataclass
class SimulationFrame:
    """Snapshot of simulation state at a discrete timestamp for animation."""

    time: float
    student_positions: list[tuple[int, float, float, str]]  # (floor, x, y, status)
    blocked_hallway: Optional[str]
    smoky_hallways: set[str]
    evacuated: int
    stuck: int
    reroutes: int


def _node_xy(graph: nx.DiGraph, node: str) -> tuple[int, float, float]:
    """Return (floor, x, y) for any node in the campus graph."""
    floor = int(graph.nodes[node].get("floor", 1))
    if node in NODE_POSITIONS:
        x, y = NODE_POSITIONS[node]
    else:
        idx = abs(hash(node)) % 10
        x, y = float(idx), float((idx * 3) % 5)
    return floor, x, y


def record_evacuation_frames(
    config_path: Path,
    student_count: int = 80,
    seed: int = 42,
    hazard_time: float = DEFAULT_HAZARD_TIME,
    dt: float = 0.5,
) -> tuple[nx.DiGraph, list[SimulationFrame]]:
    """Run the full AI simulation and sample student positions every `dt` seconds."""
    graph = load_campus_graph(config_path)
    classrooms = classroom_ids(graph)
    rng = random.Random(seed)
    origins = spawn_classrooms(classrooms, student_count, rng)

    csp_plan = solve_exit_allocation(graph=graph, student_locations=origins)

    env = simpy.Environment()
    hazard_state = HazardState(trigger_time=hazard_time)
    env.process(
        hazard_process(
            env=env,
            graph=graph,
            state=hazard_state,
            seed=seed + 1000,
            trigger_time=hazard_time,
            smoke_probability=DEFAULT_SMOKE_PROBABILITY,
            smoke_multiplier=DEFAULT_SMOKE_MULTIPLIER,
        )
    )

    edge_resources: dict[tuple[str, str], simpy.Resource] = {}
    for u, v, attrs in graph.edges(data=True):
        if graph.nodes[u].get("type") == "stairwell" or graph.nodes[v].get("type") in {
            "stairwell",
            "exit",
        }:
            edge_resources[(u, v)] = simpy.Resource(
                env, capacity=max(1, int(attrs["max_capacity"]))
            )

    agent_state: dict[int, tuple[str, str, float, float, str]] = {
        i: (origin, origin, 0.0, 0.0, "active") for i, origin in enumerate(origins)
    }

    occupancy: dict[tuple[str, str], int] = {}
    evacuated_count = [0]
    stuck_count = [0]
    reroute_count = [0]

    def student_agent(idx: int, origin: str, preferred_exit: Optional[str]):
        current_node = origin
        try:
            if preferred_exit is not None and not hazard_state.active:
                try:
                    route = astar_path_to_target_exit(
                        graph, current_node, preferred_exit, hazard_state, occupancy
                    )
                except ValueError:
                    route = astar_evacuation_path(
                        graph, current_node, hazard_state, occupancy
                    )
            else:
                route = astar_evacuation_path(
                    graph, current_node, hazard_state, occupancy
                )
        except ValueError:
            agent_state[idx] = (origin, origin, float(env.now), float(env.now), "stuck")
            stuck_count[0] += 1
            return

        while len(route) >= 2:
            old_route = list(route)
            active_target = None if hazard_state.active else preferred_exit
            try:
                route = reroute_if_needed(
                    graph=graph,
                    current_node=current_node,
                    remaining_route=route,
                    hazard_state=hazard_state,
                    occupancy=occupancy,
                    force_replan=True,
                    preferred_exit=active_target,
                )
            except ValueError:
                agent_state[idx] = (
                    current_node,
                    current_node,
                    float(env.now),
                    float(env.now),
                    "stuck",
                )
                stuck_count[0] += 1
                return

            if route != old_route:
                reroute_count[0] += 1

            if len(route) < 2:
                break

            next_node = route[1]
            key = (current_node, next_node)
            eff_base = get_effective_edge_time(
                graph, current_node, next_node, hazard_state
            )
            if eff_base == float("inf"):
                continue

            cap = int(graph.edges[current_node, next_node]["max_capacity"])

            if key in edge_resources:
                with edge_resources[key].request() as req:
                    yield req
                    eff_base = get_effective_edge_time(
                        graph, current_node, next_node, hazard_state
                    )
                    if eff_base == float("inf"):
                        continue
                    occupancy[key] = occupancy.get(key, 0) + 1
                    delay = congestion_delay(eff_base, occupancy[key], cap)
                    duration = eff_base + delay
                    t0 = float(env.now)
                    agent_state[idx] = (current_node, next_node, t0, t0 + duration, "active")
                    try:
                        yield env.timeout(duration)
                    finally:
                        occupancy[key] = max(0, occupancy[key] - 1)
            else:
                occupancy[key] = occupancy.get(key, 0) + 1
                delay = congestion_delay(eff_base, occupancy[key], cap)
                duration = eff_base + delay
                t0 = float(env.now)
                agent_state[idx] = (current_node, next_node, t0, t0 + duration, "active")
                try:
                    yield env.timeout(duration)
                finally:
                    occupancy[key] = max(0, occupancy[key] - 1)

            current_node = next_node
            route = route[1:]

        agent_state[idx] = (
            current_node,
            current_node,
            float(env.now),
            float(env.now),
            "evacuated",
        )
        evacuated_count[0] += 1

    for idx, origin in enumerate(origins):
        env.process(student_agent(idx, origin, csp_plan.assignments.get(idx)))

    frames: list[SimulationFrame] = []

    def recorder():
        while True:
            now = float(env.now)
            positions: list[tuple[int, float, float, str]] = []
            for idx in range(student_count):
                u, v, t0, t1, status = agent_state[idx]
                f_u, x_u, y_u = _node_xy(graph, u)
                f_v, x_v, y_v = _node_xy(graph, v)
                if t1 > t0 and status == "active":
                    alpha = min(1.0, max(0.0, (now - t0) / (t1 - t0)))
                else:
                    alpha = 0.0
                floor = f_u if alpha < 0.5 else f_v
                x = x_u + alpha * (x_v - x_u)
                y = y_u + alpha * (y_v - y_u)
                positions.append((floor, x, y, status))

            frames.append(
                SimulationFrame(
                    time=now,
                    student_positions=positions,
                    blocked_hallway=hazard_state.blocked_hallway,
                    smoky_hallways=set(hazard_state.smoky_hallways),
                    evacuated=evacuated_count[0],
                    stuck=stuck_count[0],
                    reroutes=reroute_count[0],
                )
            )
            if evacuated_count[0] + stuck_count[0] >= student_count:
                break
            yield env.timeout(dt)

    env.process(recorder())
    env.run()
    return graph, frames


def animate_evacuation(
    graph: nx.DiGraph,
    frames: list[SimulationFrame],
    interval_ms: int = 120,
) -> None:
    """Render a side-by-side 2-floor Matplotlib FuncAnimation with legend."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4))
    floor_titles = {1: "Floor 1 (Ground Floor & Exits)", 2: "Floor 2 (Upper Classrooms)"}

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Student", markerfacecolor="#007bff", markersize=7),
        Line2D([0], [0], marker="^", color="w", label="Safe Exit", markerfacecolor="#2ecc71", markersize=9),
        Line2D([0], [0], marker="D", color="w", label="Stairwell", markerfacecolor="#9b59b6", markersize=8),
        Line2D([0], [0], marker="s", color="w", label="Smoky Hallway", markerfacecolor="#f0ad4e", markersize=8),
        Line2D([0], [0], marker="X", color="w", label="Blocked Hallway", markerfacecolor="#d9534f", markersize=9),
    ]

    def draw_floor_base(ax, floor_num: int, frame: SimulationFrame) -> None:
        ax.clear()
        ax.set_title(floor_titles[floor_num], fontsize=12, fontweight="bold")
        ax.set_xlim(0.2, 7.0)
        ax.set_ylim(-0.4, 4.8)
        ax.set_xticks([])
        ax.set_yticks([])

        seen_pairs: set[tuple[str, str]] = set()
        for u, v in graph.edges():
            pair = tuple(sorted((u, v)))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)

            f_u, x_u, y_u = _node_xy(graph, u)
            f_v, x_v, y_v = _node_xy(graph, v)
            if f_u != floor_num or f_v != floor_num:
                continue

            is_blocked = frame.blocked_hallway in {u, v}
            is_smoky = u in frame.smoky_hallways or v in frame.smoky_hallways

            if is_blocked:
                color, lw, ls = "#d9534f", 3.5, "--"
            elif is_smoky:
                color, lw, ls = "#f0ad4e", 3.0, "-"
            else:
                color, lw, ls = "#b0bec5", 2.0, "-"

            ax.plot([x_u, x_v], [y_u, y_v], color=color, linewidth=lw, linestyle=ls, zorder=1)

        for node, attrs in graph.nodes(data=True):
            f_n, x_n, y_n = _node_xy(graph, node)
            if f_n != floor_num:
                continue
            ntype = attrs.get("type", "classroom")
            if node == frame.blocked_hallway:
                ncolor, marker, size = "#d9534f", "X", 260
            elif node in frame.smoky_hallways:
                ncolor, marker, size = "#f0ad4e", "s", 220
            elif ntype == "exit":
                ncolor, marker, size = "#2ecc71", "^", 280
            elif ntype == "stairwell":
                ncolor, marker, size = "#9b59b6", "D", 220
            elif ntype == "hallway":
                ncolor, marker, size = "#34495e", "o", 200
            else:
                ncolor, marker, size = "#ecf0f1", "s", 220

            edge_c = "#2c3e50" if ntype == "classroom" else "white"
            ax.scatter([x_n], [y_n], c=ncolor, marker=marker, s=size, edgecolors=edge_c, zorder=3)
            ax.text(
                x_n,
                y_n + 0.25,
                node,
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                zorder=4,
            )

        active_pts = []
        stuck_pts = []
        for idx, (fl, x_s, y_s, status) in enumerate(frame.student_positions):
            if fl != floor_num or status == "evacuated":
                continue
            jx = ((idx % 5) - 2) * 0.045
            jy = (((idx // 5) % 5) - 2) * 0.045
            if status == "stuck":
                stuck_pts.append((x_s + jx, y_s + jy))
            else:
                active_pts.append((x_s + jx, y_s + jy))

        if active_pts:
            pts = np.array(active_pts)
            ax.scatter(
                pts[:, 0],
                pts[:, 1],
                c="#007bff",
                s=35,
                alpha=0.85,
                zorder=5,
            )
        if stuck_pts:
            pts_s = np.array(stuck_pts)
            ax.scatter(
                pts_s[:, 0],
                pts_s[:, 1],
                c="#c0392b",
                marker="x",
                s=45,
                zorder=6,
            )

    def update(frame_idx: int):
        frame = frames[frame_idx]
        draw_floor_base(axes[0], 1, frame)
        draw_floor_base(axes[1], 2, frame)
        hazard_label = (
            f"BLOCKED: {frame.blocked_hallway} | SMOKE: {sorted(frame.smoky_hallways)}"
            if frame.blocked_hallway
            else "ALL CORRIDORS CLEAR"
        )
        fig.suptitle(
            f"Multi-Agent Campus Evacuation AI  |  t = {frame.time:5.1f}s  |  "
            f"Evacuated: {frame.evacuated}/{len(frame.student_positions)}  |  "
            f"Reroutes: {frame.reroutes}\n{hazard_label}",
            fontsize=11,
            fontweight="bold",
        )

    ani = animation.FuncAnimation(
        fig,
        update,
        frames=len(frames),
        interval=interval_ms,
        repeat=False,
    )
    fig._ani = ani  # type: ignore[attr-defined]
    fig.legend(handles=legend_handles, loc="lower center", ncol=5, frameon=True, fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 0.90))
    plt.show()


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for the campus evacuation simulator."""
    parser = argparse.ArgumentParser(
        description="Multi-Agent Campus Emergency Routing Simulator (CSP + A* + Hazards)"
    )
    parser.add_argument(
        "--map",
        type=Path,
        default=Path(__file__).resolve().parent / "configs" / "campus_map.json",
        help="Path to campus_map.json configuration file",
    )
    parser.add_argument(
        "--students",
        type=int,
        default=80,
        help="Number of students to simulate (default: 80)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible spawning and hazard events (default: 42)",
    )
    parser.add_argument(
        "--hazard-time",
        type=float,
        default=DEFAULT_HAZARD_TIME,
        help="Simulation timestamp (seconds) when hallway hazard triggers (default: 10.0)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Animation playback speed multiplier (default: 1.0)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run simulation and print summary without opening Matplotlib GUI window",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    """Entry point for CLI execution and live Matplotlib animation."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)

    graph, frames = record_evacuation_frames(
        config_path=args.map,
        student_count=args.students,
        seed=args.seed,
        hazard_time=args.hazard_time,
    )
    final = frames[-1]
    print(
        f"Simulation complete at t={final.time:.1f}s | "
        f"Evacuated: {final.evacuated}/{args.students} | "
        f"Stuck: {final.stuck} | Reroutes: {final.reroutes} | "
        f"Blocked Hallway: {final.blocked_hallway}"
    )

    if not args.headless:
        interval_ms = max(20, int(120 / max(0.1, args.speed)))
        animate_evacuation(graph, frames, interval_ms=interval_ms)


if __name__ == "__main__":
    main()