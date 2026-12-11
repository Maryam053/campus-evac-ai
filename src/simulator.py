"""Discrete-event evacuation of students along baseline shortest paths.

Students walk each directed edge in base_time seconds. When more people are
on an edge than max_capacity, each extra person adds a congestion delay.
"""

from __future__ import annotations

import argparse
import logging
import random
from collections.abc import Generator
from pathlib import Path

import networkx as nx
import simpy

try:
    from src.baseline import load_campus_graph, nearest_exit_path
except ImportError:  # python src/simulator.py puts src/ on sys.path
    from baseline import load_campus_graph, nearest_exit_path

logger = logging.getLogger(__name__)

DEFAULT_STUDENT_COUNT: int = 100


def project_root() -> Path:
    """Return the repository root that contains configs/ and src/.

    Returns:
        Absolute path to the project root.
    """
    return Path(__file__).resolve().parents[1]


def default_map_path() -> Path:
    """Return the campus map path resolved from the project root.

    Returns:
        Path to configs/campus_map.json.
    """
    return project_root() / "configs" / "campus_map.json"


def congestion_delay(base_time: float, occupancy: int, max_capacity: int) -> float:
    """Return extra seconds charged when an edge is over capacity.

    At or below max_capacity the delay is zero. Above capacity the delay grows
    in proportion to the overflow, using base_time as the scale.

    Args:
        base_time: Free-flow traversal time of the edge, in seconds.
        occupancy: People on the edge, including the traveler just counted.
        max_capacity: Maximum people who can use the edge without delay.

    Returns:
        Extra delay in seconds.

    Raises:
        ValueError: If max_capacity is not positive or occupancy is negative.
    """
    if max_capacity <= 0:
        raise ValueError("max_capacity must be positive")
    if occupancy < 0:
        raise ValueError("occupancy cannot be negative")
    if occupancy <= max_capacity:
        return 0.0
    overflow = occupancy - max_capacity
    return base_time * (overflow / max_capacity)


def classroom_ids(graph: nx.DiGraph) -> list[str]:
    """List classroom node ids on the campus graph.

    Args:
        graph: Directed campus graph with a type attribute on each node.

    Returns:
        Classroom ids sorted by id.
    """
    return sorted(
        node
        for node, attrs in graph.nodes(data=True)
        if attrs.get("type") == "classroom"
    )


def spawn_classrooms(
    classrooms: list[str],
    student_count: int,
    rng: random.Random,
) -> list[str]:
    """Assign each student to a classroom chosen uniformly at random.

    Args:
        classrooms: Classroom node ids that can hold students.
        student_count: Number of students to place.
        rng: Random generator used for placement.

    Returns:
        One classroom id per student. Classrooms may repeat.

    Raises:
        ValueError: If student_count is negative or classrooms is empty.
    """
    if student_count < 0:
        raise ValueError("student_count cannot be negative")
    if student_count > 0 and not classrooms:
        raise ValueError("Cannot spawn students without classrooms")
    return [rng.choice(classrooms) for _ in range(student_count)]


def _walk_to_exit(
    env: simpy.Environment,
    graph: nx.DiGraph,
    origin: str,
    occupancy: dict[tuple[str, str], int],
    completion_times: list[float],
) -> Generator[simpy.Event, None, None]:
    """Move one student along the nearest-exit path.

    Args:
        env: SimPy environment clock.
        graph: Campus graph with distance, base_time, and max_capacity.
        origin: Classroom where this student starts.
        occupancy: Live count of people traversing each directed edge.
        completion_times: Collector updated when the student reaches an exit.

    Yields:
        A timeout for each edge, including any congestion delay.
    """
    route = nearest_exit_path(graph, origin)
    for start, end in zip(route, route[1:]):
        edge = graph.edges[start, end]
        key = (start, end)
        occupancy[key] = occupancy.get(key, 0) + 1
        base_time = float(edge["base_time"])
        capacity = int(edge["max_capacity"])
        delay = congestion_delay(base_time, occupancy[key], capacity)
        if delay > 0.0:
            logger.debug(
                "Congestion on %s -> %s: occupancy %d exceeds capacity %d",
                start,
                end,
                occupancy[key],
                capacity,
            )
        try:
            yield env.timeout(base_time + delay)
        finally:
            occupancy[key] -= 1
    completion_times.append(float(env.now))


def run_evacuation(
    config_path: Path,
    student_count: int = DEFAULT_STUDENT_COUNT,
    seed: int | None = None,
) -> float:
    """Evacuate students from random classrooms to the nearest exit.

    Args:
        config_path: Path to the campus map JSON file.
        student_count: Number of students to spawn. Defaults to 100.
        seed: Optional seed for classroom assignment. None uses system entropy.

    Returns:
        Simulation time, in seconds, when the last student reaches an exit.
        Zero when no students are spawned.

    Raises:
        FileNotFoundError: If config_path does not exist.
        ValueError: If student_count is negative or a student cannot reach an exit.
    """
    graph = load_campus_graph(config_path)
    classrooms = classroom_ids(graph)
    rng = random.Random(seed)
    origins = spawn_classrooms(classrooms, student_count, rng)
    logger.info("Spawned %d students across %d classrooms", student_count, len(classrooms))

    env = simpy.Environment()
    occupancy: dict[tuple[str, str], int] = {}
    completion_times: list[float] = []
    for origin in origins:
        env.process(_walk_to_exit(env, graph, origin, occupancy, completion_times))
    env.run()

    if not completion_times:
        return 0.0
    total_time = max(completion_times)
    logger.info("All students exited at t=%.3f", total_time)
    return total_time


def main(argv: list[str] | None = None) -> None:
    """Run the baseline evacuation and print the total time.

    Args:
        argv: Optional argument list. None reads process arguments.
    """
    parser = argparse.ArgumentParser(description="Baseline campus evacuation")
    parser.add_argument(
        "--map",
        type=Path,
        default=default_map_path(),
        help="Path to the campus map JSON file",
    )
    parser.add_argument(
        "--students",
        type=int,
        default=DEFAULT_STUDENT_COUNT,
        help="Number of students to spawn in random classrooms",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed for classroom assignment",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    total_time = run_evacuation(args.map, student_count=args.students, seed=args.seed)
    print(f"Total evacuation time: {total_time:.2f}")


if __name__ == "__main__":
    main()
