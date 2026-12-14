# Project Ownership and Technical Contributions (`CONTRIBUTING.md`)

- **Developer:** Maryam Jamshed (`F2024376217`)
- **Project Mode:** Individual / Solo Implementation (100% Contribution)
- **Repository Branch:** `cursor/add-agents-md`

---

## Solo Implementation & Subsystem Breakdown

All architecture design, algorithm implementation, discrete-event simulation modeling, automated unit/integration testing, benchmarking, and documentation were completed individually across the following subsystems:

| Subsystem | Implemented Files | Technical Responsibilities & Contributions (100% Individual) |
| :--- | :--- | :--- |
| **1. Campus Graph & Baseline Routing** | `configs/campus_map.json`, `src/baseline.py`, `tests/test_baseline.py` | Designed the 20-node, 2-floor directed campus topology (12 classrooms, 4 hallways, 2 stairwells, 2 exits) with traversal times and capacities; implemented static Dijkstra shortest-exit baseline routing and graph validation tests. |
| **2. SimPy Crowd & Congestion Engine** | `src/simulator.py`, `tests/test_simulator.py` | Built the discrete-event SimPy movement simulation with randomized classroom spawning and nonlinear overflow congestion delays when corridor occupancy exceeds `max_capacity`. |
| **3. Probabilistic Hazard & Smoke Model** | `src/hazard_model.py`, `tests/test_hazard_model.py` | Modeled mid-evacuation emergency triggers ($t = 10.0\text{s}$) that block one random hallway (`base_time = inf`) and probabilistically propagate smoke ($p = 0.5$, $1.5\times$ traversal slowdown) to neighboring corridors. |
| **4. Informed A* Search & Dynamic Rerouting** | `src/search_planner.py`, `src/ai_simulator.py`, `tests/test_search_planner.py`, `tests/test_dynamic_rerouting.py` | Designed a floor-aware admissible A* heuristic and dynamic edge cost function; implemented live node-by-node route recalculation so evacuating agents dynamically bypass blocked or congested hallways. |
| **5. Constraint Satisfaction (CSP) Allocator** | `src/csp_allocator.py`, `tests/test_csp_allocator.py`, `tests/test_full_ai_simulator.py` | Formulated exit load balancing (`E1` vs. `E2`) as a Google OR-Tools CP-SAT minimax wave-optimization problem and enforced runtime bottleneck capacity limits using `simpy.Resource` gates. |
| **6. Comparative Evaluation & Live Visualization** | `evaluation/benchmark.py`, `main.py`, `tests/test_benchmark.py`, `tests/test_main_animation.py` | Built a 10-trial multi-seed evaluation suite comparing Baseline, Dynamic A*, and Full AI strategies (exporting CSV and Matplotlib charts) and developed the live 2-floor Matplotlib evacuation animation. |
| **7. Documentation & Reproducibility** | `README.md`, `AGENTS.md`, `DECISIONS.md`, `FLOW.md`, `AI_USAGE.md`, `REFLECTION.md`, `requirements.txt`, `.env.example` | Authored complete architectural documentation, data-flow diagrams, AI-assisted development logs, dependency specifications, and verified all 30 automated `pytest` cases. |

---

## Verification & Quality Assurance
- Every module was developed incrementally with clean, atomic Git commits and verified via `python -m pytest tests/ -v` (**30/30 passing tests**).