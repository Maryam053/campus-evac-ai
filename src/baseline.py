"""Shortest-path evacuation routing on the campus graph.

Routes each evacuee to the nearest exit by Dijkstra distance. Travel time and
congestion are applied later by the simulator; this module only chooses paths.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import networkx as nx

logger = logging.getLogger(__name__)


def load_campus_graph(config_path: Path) -> nx.DiGraph:
    """Load a directed campus network from a JSON map.

    Args:
        config_path: Path to a campus map JSON file under configs/.

    Returns:
        A directed graph whose edges store distance, base_time, and
        max_capacity.

    Raises:
        FileNotFoundError: If config_path does not exist.
        KeyError: If a node or edge is missing a required field.
        json.JSONDecodeError: If the file is not valid JSON.
    """
    if not config_path.is_file():
        raise FileNotFoundError(f"Campus map not found: {config_path}")

    logger.info("Loading campus config from %s", config_path)
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    graph: nx.DiGraph = nx.DiGraph()
    for node in payload["nodes"]:
        graph.add_node(
            str(node["id"]),
            type=str(node["type"]),
            floor=int(node["floor"]),
        )
    for edge in payload["edges"]:
        graph.add_edge(
            str(edge["from"]),
            str(edge["to"]),
            distance=float(edge["distance"]),
            base_time=float(edge["base_time"]),
            max_capacity=int(edge["max_capacity"]),
        )
    logger.info("Loaded %d nodes and %d edges", graph.number_of_nodes(), graph.number_of_edges())
    return graph


def nearest_exit_path(graph: nx.DiGraph, source: str) -> list[str]:
    """Route one node to the nearest exit by total edge distance.

    Args:
        graph: Directed campus graph with a numeric distance on every edge.
        source: Node id where the evacuee starts.

    Returns:
        The node sequence from source to the chosen exit, inclusive.

    Raises:
        ValueError: If the graph has no exits or source cannot reach one.
        KeyError: If source is not in the graph.
    """
    if source not in graph:
        raise KeyError(source)

    exits = [
        node
        for node, attrs in graph.nodes(data=True)
        if attrs.get("type") == "exit"
    ]
    if not exits:
        raise ValueError("Campus graph has no exit nodes")

    lengths, paths = nx.single_source_dijkstra(graph, source, weight="distance")
    reachable = [exit_id for exit_id in exits if exit_id in lengths]
    if not reachable:
        raise ValueError(f"No path from {source} to an exit")

    chosen = min(reachable, key=lambda exit_id: (lengths[exit_id], exit_id))
    route = list(paths[chosen])
    logger.debug("Nearest exit from %s is %s via %s", source, chosen, route)
    return route
