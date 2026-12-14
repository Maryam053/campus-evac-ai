# System Workflow and Data Flow (`FLOW.md`)

This document explains how data flows through **Campus Emergency Routing Simulator (`campus-evac-ai`)**, from JSON map ingestion and CSP optimization to SimPy discrete-event execution, dynamic A* rerouting, and visualization/benchmarking outputs.

---

## 1. End-to-End Architecture Diagram

```text
+-------------------------------------------------------------------------+
|                        1. INPUT & CONFIGURATION                         |
|  configs/campus_map.json  (20 Nodes, 32 Directed Edges, Capacities)     |
|  CLI / Benchmark Params   (student_count, seed, hazard_time=10.0s)      |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|                    2. GRAPH CONSTRUCTION & SPAWNING                     |
|  src/baseline.py -> load_campus_graph() builds NetworkX DiGraph         |
|  src/simulator.py -> spawn_classrooms() assigns students to rooms       |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|               3. AI STAGE 1: CSP EXIT LOAD BALANCING                    |
|  src/csp_allocator.py -> solve_exit_allocation() (OR-Tools CP-SAT)      |
|  • Variables: x[i, e] in {0, 1} (student i -> exit E1 or E2)            |
|  • Constraints: Reachability, Single Assignment, Entry Wave Capacity    |
|  • Output: Balanced target exit assignments per student at t = 0.0s     |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|            4. DISCRETE-EVENT SIMULATION LOOP (SimPy Engine)             |
|  src/ai_simulator.py / main.py                                          |
|                                                                         |
|  [Concurrent Process A: Hazard Generator] (src/hazard_model.py)         |
|   • Waits until t = 10.0s -> blocks 1 random hallway (cost = inf)       |
|   • Spreads smoke (p = 0.5) to neighbor hallways (time *= 1.5x)         |
|                                                                         |
|  [Concurrent Process B: Student Agents] (src/search_planner.py)         |
|   • At each node intersection: reroute_if_needed() runs Informed A*     |
|   • Edge cost = effective_hazard_time + congestion_delay(occupancy)     |
|   • Acquires SimPy Resource capacity gate at stairwells & exits         |
+------------------------------------+------------------------------------+
                                     |
                 +-------------------+-------------------+
                 |                                       |
                 v                                       v
+---------------------------------+     +---------------------------------+
|   5A. LIVE VISUALIZATION        |     |   5B. EMPIRICAL BENCHMARKING      |
|   main.py (FuncAnimation)       |     |   evaluation/benchmark.py       |
|   • Samples frames every 0.5s   |     |   • Runs 10 seeds x 3 loads     |
|   • Renders Floor 1 & Floor 2   |     |   • Compares Baseline vs AI     |
|   • Shows red blockages & HUD   |     |   • Saves CSV & PNG bar chart   |
+---------------------------------+     +---------------------------------+