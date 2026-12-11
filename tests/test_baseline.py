"""Tests for nearest-exit routing on the campus map."""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import pytest

from src.baseline import load_campus_graph, nearest_exit_path

MAP_PATH = Path(__file__).resolve().parents[1] / "configs" / "campus_map.json"


def test_load_campus_graph_reads_edge_attributes() -> None:
    """The map loads as a directed graph with the required edge fields."""
    graph = load_campus_graph(MAP_PATH)
    assert graph.number_of_nodes() == 20
    distance = graph.edges["C101", "H1"]["distance"]
    base_time = graph.edges["C101", "H1"]["base_time"]
    capacity = graph.edges["C101", "H1"]["max_capacity"]
    assert distance == 6
    assert base_time == 4
    assert capacity == 5


def test_nearest_exit_path_minimizes_distance() -> None:
    """C101 uses the shorter hallway exit rather than the far exit."""
    graph = load_campus_graph(MAP_PATH)
    route = nearest_exit_path(graph, "C101")
    assert route[0] == "C101"
    assert route[-1] == "E1"
    assert route == ["C101", "H1", "E1"]


def test_every_classroom_reaches_an_exit() -> None:
    """Dijkstra returns a path that ends at an exit for every classroom."""
    graph = load_campus_graph(MAP_PATH)
    exits = {node for node, attrs in graph.nodes(data=True) if attrs["type"] == "exit"}
    classrooms = [
        node for node, attrs in graph.nodes(data=True) if attrs["type"] == "classroom"
    ]
    for classroom in classrooms:
        route = nearest_exit_path(graph, classroom)
        length = nx.path_weight(graph, route, weight="distance")
        other_lengths = [
            nx.shortest_path_length(graph, classroom, exit_id, weight="distance")
            for exit_id in exits
        ]
        assert route[-1] in exits
        assert length == min(other_lengths)


def test_missing_map_raises() -> None:
    """A missing config path is reported as FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_campus_graph(MAP_PATH.with_name("missing_map.json"))
