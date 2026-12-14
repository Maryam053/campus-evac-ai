"""Comparative evaluation benchmark: Baseline vs. Dynamic A* vs. Full AI (CSP + A*).

Runs multi-seed evacuation trials across different student crowd sizes
(default: 50, 100, 150 students) under identical hazard scenarios, exports
metrics to CSV, and saves an annotated Matplotlib comparison chart.
"""

from __future__ import annotations

import csv
import logging
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import simpy

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ai_simulator import (
    run_dynamic_astar_evacuation,
    run_full_ai_evacuation,
)
from src.baseline import load_campus_graph, nearest_exit_path
from src.hazard_model import (
    DEFAULT_HAZARD_TIME,
    DEFAULT_SMOKE_MULTIPLIER,
    DEFAULT_SMOKE_PROBABILITY,
    HazardState,
    get_effective_edge_time,
    hazard_process,
)
from src.simulator import classroom_ids, congestion_delay, spawn_classrooms

logger = logging.getLogger(__name__)


@dataclass
class TrialSummary:
    """Aggregated evaluation metrics for one algorithm and crowd size."""

    strategy: str
    student_count: int
    trials: int
    mean_evac_time: float
    std_evac_time: float
    time_saved_vs_baseline: float
    mean_evacuated_pct: float
    mean_stuck_count: float
    mean_reroutes: float


def _run_baseline_under_hazard(
    config_path: Path,
    student_count: int,
    seed: int,
    hazard_time: float = DEFAULT_HAZARD_TIME,
    smoke_probability: float = DEFAULT_SMOKE_PROBABILITY,
    smoke_multiplier: float = DEFAULT_SMOKE_MULTIPLIER,
) -> tuple[int, int, float]:
    """Simulate blind Dijkstra baseline routes when the exact same hazard occurs."""
    graph = load_campus_graph(config_path)
    classrooms = classroom_ids(graph)
    rng = random.Random(seed)
    origins = spawn_classrooms(classrooms, student_count, rng)

    env = simpy.Environment()
    hazard_state = HazardState(trigger_time=hazard_time)
    env.process(
        hazard_process(
            env=env,
            graph=graph,
            state=hazard_state,
            seed=seed + 1000,
            trigger_time=hazard_time,
            smoke_probability=smoke_probability,
            smoke_multiplier=smoke_multiplier,
        )
    )

    occupancy: dict[tuple[str, str], int] = {}
    completion_times: list[float] = []
    stuck_count = [0]

    def walk_blind(origin: str):
        route = nearest_exit_path(graph, origin)
        for u, v in zip(route, route[1:]):
            eff_time = get_effective_edge_time(graph, u, v, hazard_state)
            if eff_time == float("inf"):
                stuck_count[0] += 1
                return
            key = (u, v)
            occupancy[key] = occupancy.get(key, 0) + 1
            cap = int(graph.edges[u, v]["max_capacity"])
            delay = congestion_delay(eff_time, occupancy[key], cap)
            try:
                yield env.timeout(eff_time + delay)
            finally:
                occupancy[key] = max(0, occupancy[key] - 1)
        completion_times.append(float(env.now))

    for origin in origins:
        env.process(walk_blind(origin))

    env.run()
    total_time = max(completion_times) if completion_times else 0.0
    return len(completion_times), stuck_count[0], total_time


def run_benchmark(
    config_path: Path,
    student_counts: list[int] | None = None,
    seeds: list[int] | None = None,
    output_dir: Path | None = None,
) -> list[TrialSummary]:
    """Execute 10-trial multi-seed comparison across Baseline, Dynamic A*, and Full AI."""
    counts = student_counts or [50, 100, 150]
    trial_seeds = seeds or list(range(1, 11))
    out_dir = output_dir or (PROJECT_ROOT / "evaluation")
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[TrialSummary] = []

    for count in counts:
        base_times, base_evac_pcts, base_stuck = [], [], []
        astar_times, astar_evac_pcts, astar_stuck, astar_reroutes = [], [], [], []
        full_times, full_evac_pcts, full_stuck, full_reroutes = [], [], [], []

        for s in trial_seeds:
            b_evac, b_st, b_t = _run_baseline_under_hazard(config_path, count, s)
            base_times.append(b_t)
            base_evac_pcts.append(100.0 * b_evac / count)
            base_stuck.append(float(b_st))

            a_res = run_dynamic_astar_evacuation(config_path, student_count=count, seed=s)
            astar_times.append(a_res.total_evacuation_time)
            astar_evac_pcts.append(100.0 * a_res.evacuated_count / count)
            astar_stuck.append(float(a_res.stuck_count))
            astar_reroutes.append(float(a_res.reroute_events))

            f_res = run_full_ai_evacuation(config_path, student_count=count, seed=s)
            full_times.append(f_res.total_evacuation_time)
            full_evac_pcts.append(100.0 * f_res.evacuated_count / count)
            full_stuck.append(float(f_res.stuck_count))
            full_reroutes.append(float(f_res.reroute_events))

        mean_base_t = float(np.mean(base_times))
        mean_astar_t = float(np.mean(astar_times))
        mean_full_t = float(np.mean(full_times))

        summaries.extend(
            [
                TrialSummary(
                    strategy="Baseline (Dijkstra)",
                    student_count=count,
                    trials=len(trial_seeds),
                    mean_evac_time=mean_base_t,
                    std_evac_time=float(np.std(base_times)),
                    time_saved_vs_baseline=0.0,
                    mean_evacuated_pct=float(np.mean(base_evac_pcts)),
                    mean_stuck_count=float(np.mean(base_stuck)),
                    mean_reroutes=0.0,
                ),
                TrialSummary(
                    strategy="Dynamic A*",
                    student_count=count,
                    trials=len(trial_seeds),
                    mean_evac_time=mean_astar_t,
                    std_evac_time=float(np.std(astar_times)),
                    time_saved_vs_baseline=mean_base_t - mean_astar_t,
                    mean_evacuated_pct=float(np.mean(astar_evac_pcts)),
                    mean_stuck_count=float(np.mean(astar_stuck)),
                    mean_reroutes=float(np.mean(astar_reroutes)),
                ),
                TrialSummary(
                    strategy="Full AI (CSP + A*)",
                    student_count=count,
                    trials=len(trial_seeds),
                    mean_evac_time=mean_full_t,
                    std_evac_time=float(np.std(full_times)),
                    time_saved_vs_baseline=mean_base_t - mean_full_t,
                    mean_evacuated_pct=float(np.mean(full_evac_pcts)),
                    mean_stuck_count=float(np.mean(full_stuck)),
                    mean_reroutes=float(np.mean(full_reroutes)),
                ),
            ]
        )

    csv_path = out_dir / "benchmark_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Strategy",
                "Students",
                "Trials",
                "Mean_Evac_Time_s",
                "Std_Evac_Time_s",
                "Time_Saved_vs_Baseline_s",
                "Mean_Evacuated_Pct",
                "Mean_Stuck_Students",
                "Mean_Reroute_Events",
            ]
        )
        for row in summaries:
            writer.writerow(
                [
                    row.strategy,
                    row.student_count,
                    row.trials,
                    f"{row.mean_evac_time:.2f}",
                    f"{row.std_evac_time:.2f}",
                    f"{row.time_saved_vs_baseline:.2f}",
                    f"{row.mean_evacuated_pct:.1f}",
                    f"{row.mean_stuck_count:.1f}",
                    f"{row.mean_reroutes:.1f}",
                ]
            )

    _save_comparison_chart(summaries, counts, out_dir / "comparison_chart.png")
    return summaries


def _save_comparison_chart(
    summaries: list[TrialSummary],
    counts: list[int],
    chart_path: Path,
) -> None:
    """Save side-by-side Matplotlib bar charts with data labels."""
    strategies = ["Baseline (Dijkstra)", "Dynamic A*", "Full AI (CSP + A*)"]
    colors = ["#d9534f", "#f0ad4e", "#5cb85c"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    x = np.arange(len(counts))
    width = 0.26

    for idx, (strat, color) in enumerate(zip(strategies, colors)):
        evac_pcts = [
            next(
                s.mean_evacuated_pct
                for s in summaries
                if s.strategy == strat and s.student_count == c
            )
            for c in counts
        ]
        evac_times = [
            next(
                s.mean_evac_time
                for s in summaries
                if s.strategy == strat and s.student_count == c
            )
            for c in counts
        ]
        offset = (idx - 1) * width
        bars_pct = axes[0].bar(x + offset, evac_pcts, width, label=strat, color=color)
        bars_time = axes[1].bar(x + offset, evac_times, width, label=strat, color=color)

        for bar in bars_pct:
            h = bar.get_height()
            axes[0].annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        for bar in bars_time:
            h = bar.get_height()
            axes[1].annotate(
                f"{h:.1f}s",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    axes[0].set_title("Students Safely Evacuated (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{c} Students" for c in counts])
    axes[0].set_ylim(0, 115)
    axes[0].set_ylabel("Evacuated (%)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend(loc="lower left")

    axes[1].set_title("Mean Evacuation Time (seconds)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{c} Students" for c in counts])
    axes[1].set_ylim(0, max(s.mean_evac_time for s in summaries) * 1.18)
    axes[1].set_ylabel("Time (s)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].legend(loc="upper left")

    fig.suptitle("Campus Emergency Evacuation Benchmark (10 Trials, t=10s Hallway Hazard)")
    fig.tight_layout()
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Run the benchmark from the command line and print a formatted table."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    map_file = PROJECT_ROOT / "configs" / "campus_map.json"
    results = run_benchmark(map_file)

    print("\n=== CAMPUS EVACUATION BENCHMARK RESULTS (10 TRIALS) ===")
    print(
        f"{'Strategy':<22} | {'Students':>8} | {'Time (s)':>9} | {'Saved (s)':>9} | {'Evac %':>7} | {'Stuck':>6} | {'Reroutes':>8}"
    )
    print("-" * 86)
    for r in results:
        print(
            f"{r.strategy:<22} | {r.student_count:>8} | {r.mean_evac_time:>9.2f} | "
            f"{r.time_saved_vs_baseline:>9.2f} | {r.mean_evacuated_pct:>6.1f}% | "
            f"{r.mean_stuck_count:>6.1f} | {r.mean_reroutes:>8.1f}"
        )
    print("\nSaved CSV to evaluation/benchmark_results.csv")
    print("Saved chart to evaluation/comparison_chart.png")


if __name__ == "__main__":
    main()