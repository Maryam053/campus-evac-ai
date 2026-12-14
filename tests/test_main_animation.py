"""Tests for the main CLI entry point and evacuation frame recorder."""

from __future__ import annotations

from pathlib import Path

from main import main, parse_args, record_evacuation_frames


def map_path() -> Path:
    """Return path to configs/campus_map.json."""
    return Path(__file__).resolve().parents[1] / "configs" / "campus_map.json"


def test_record_evacuation_frames_captures_full_timeline() -> None:
    """Frame recorder must capture timestamps from t=0 until evacuation finishes."""
    graph, frames = record_evacuation_frames(
        config_path=map_path(),
        student_count=40,
        seed=42,
        hazard_time=10.0,
        dt=1.0,
    )
    assert len(graph.nodes) == 20
    assert len(frames) >= 2
    assert frames[0].time == 0.0
    assert frames[0].blocked_hallway is None
    assert frames[-1].blocked_hallway in {"H1", "H2", "H3", "H4"}
    assert frames[-1].evacuated + frames[-1].stuck == 40


def test_main_headless_cli_runs_cleanly(capsys) -> None:
    """Running main.py with --headless and --speed must complete without GUI errors."""
    args = parse_args(["--students", "30", "--seed", "7", "--speed", "2.0", "--headless"])
    assert args.speed == 2.0

    main(["--students", "30", "--seed", "7", "--speed", "2.0", "--headless"])
    captured = capsys.readouterr()
    assert "Simulation complete" in captured.out
    assert "Evacuated:" in captured.out