"""Tests for the comparative evaluation benchmark script."""

from __future__ import annotations

from pathlib import Path

from evaluation.benchmark import run_benchmark


def map_path() -> Path:
    """Return path to configs/campus_map.json."""
    return Path(__file__).resolve().parents[1] / "configs" / "campus_map.json"


def test_benchmark_generates_csv_and_chart(tmp_path: Path) -> None:
    """Benchmark must compare all three strategies and output CSV + PNG chart."""
    summaries = run_benchmark(
        config_path=map_path(),
        student_counts=[30],
        seeds=[1, 2],
        output_dir=tmp_path,
    )
    assert len(summaries) == 3
    assert (tmp_path / "benchmark_results.csv").is_file()
    assert (tmp_path / "comparison_chart.png").is_file()

    by_name = {s.strategy: s for s in summaries}
    assert by_name["Dynamic A*"].mean_evacuated_pct >= by_name["Baseline (Dijkstra)"].mean_evacuated_pct
    assert by_name["Full AI (CSP + A*)"].mean_evacuated_pct >= by_name["Baseline (Dijkstra)"].mean_evacuated_pct