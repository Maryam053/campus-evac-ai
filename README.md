# Multi-Agent Campus Emergency Routing Simulator (`campus-evac-ai`)

An AI-driven discrete-event evacuation simulator built with **Python, NetworkX, SimPy, Google OR-Tools, and Matplotlib**. It models a 2-floor university building with dynamic mid-evacuation hallway blockages, smoke propagation, congestion delays, informed A* replanning, and Constraint Satisfaction (CSP) exit load balancing.

---

## Problem Statement

During a campus building emergency (such as a sudden fire or smoke event), traditional static evacuation plans direct all occupants toward their geographically nearest exit. Under real-world crowd loads, this causes severe stairwell and exit bottlenecks, and leaves evacuees vulnerable when a primary corridor suddenly becomes impassable. **Campus Emergency Routing Simulator (`campus-evac-ai`)** solves this by combining global Constraint Satisfaction (CSP) load balancing with real-time, hazard- and congestion-aware A* dynamic rerouting.

---

## Key AI & Simulation Features

1. **Graph & Discrete-Event Simulation (`src/baseline.py`, `src/simulator.py`)**
   - Models a 20-node, 2-floor campus map (`configs/campus_map.json`) with 12 classrooms, 4 hallways (`H1`–`H4`), 2 stairwells (`S1`, `S2`), and 2 ground-floor exits (`E1`, `E2`).
   - Simulates student movement using **SimPy** processes with dynamic edge congestion delays when corridor occupancy exceeds `max_capacity`.

2. **Probabilistic Mid-Run Hazard Model (`src/hazard_model.py`)**
   - Triggers an emergency at $t = 10.0\text{s}$ that completely blocks one hallway (`base_time = inf`) and spreads smoke to adjacent hallways with probability $p = 0.5$, multiplying traversal time by $1.5\times$.

3. **Informed A* Search & Dynamic Rerouting (`src/search_planner.py`, `src/ai_simulator.py`)**
   - Uses a floor-aware admissible heuristic and live congestion/hazard edge costs to compute optimal safe paths.
   - Re-evaluates routes at every node intersection so students dynamically reroute away from newly blocked or smoky hallways.

4. **Constraint Satisfaction / Resource Allocation (`src/csp_allocator.py`)**
   - Uses **Google OR-Tools CP-SAT** to assign students to exits (`E1` vs. `E2`) under reachability and capacity constraints, minimizing peak exit congestion waves (`minimax` load balancing).
   - Enforces runtime bottleneck capacity limits using **SimPy `Resource` gates** on stairwells and exit corridors.

5. **Comparative Evaluation & Live Visualization (`evaluation/benchmark.py`, `main.py`)**
   - Benchmarks **Baseline (Dijkstra)** vs. **Dynamic A*** vs. **Full AI (CSP + A*)** across 50, 100, and 150 students over 10 randomized hazard seeds.
   - Provides a live 2-floor Matplotlib animation (`main.py`) with real-time HUD metrics and map legend.

---

## Project Documentation & Structure

- [`AGENTS.md`](AGENTS.md) — Repository conventions, architecture rules, and AI agent guidelines
- [`DECISIONS.md`](DECISIONS.md) — Key architectural decisions, alternatives considered, and trade-offs
- [`FLOW.md`](FLOW.md) — End-to-end system workflow, data-flow diagram, and course concept mapping
- [`AI_USAGE.md`](AI_USAGE.md) — AI-assisted development workflow, prompts, and validation log
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — Team roles and module ownership breakdown
- [`REFLECTION.md`](REFLECTION.md) — Engineering challenges, system limitations, and future improvements

```text
campus-evac-ai/
├── configs/
│   └── campus_map.json          # 20-node, 2-floor building graph configuration
├── src/
│   ├── baseline.py              # Graph loader & static Dijkstra shortest-exit baseline
│   ├── simulator.py             # SimPy baseline simulator with congestion delays
│   ├── hazard_model.py          # Probabilistic hallway blockage & smoke SimPy process
│   ├── search_planner.py        # Congestion- & hazard-aware A* planner + rerouting
│   ├── csp_allocator.py         # Google OR-Tools CP-SAT exit & capacity allocator
│   └── ai_simulator.py          # Full AI SimPy runner (CSP + A* + Resource gates)
├── evaluation/
│   ├── benchmark.py             # 10-trial comparative evaluation script
│   ├── benchmark_results.csv    # Exported benchmark metrics
│   └── comparison_chart.png     # Side-by-side performance comparison chart
├── tests/                       # 30 automated pytest unit & integration tests
├── main.py                      # Live 2-floor Matplotlib evacuation animation & CLI
├── requirements.txt             # Python dependencies
└── .env.example                 # Environment configuration template