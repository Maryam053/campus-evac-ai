This file documents the AI coding tools, prompting strategies, verification workflows, and debugging iterations used to build **Campus Emergency Routing Simulator (`campus-evac-ai`)**.

---

## 1. AI Tools Used
- **Cursor IDE (with Agent / LLM Assistant):** Used for workspace scaffolding, modular Python implementation, test generation, and iterative debugging on Windows.
- **Gemini:** Used as an architectural thought partner to design the CSP minimax wave-balancing formulation, verify A* heuristic admissibility, and analyze multi-trial benchmark outputs.

---

## 2. Development Strategy
1. **Contract-First Modular Scaffolding:** Established repository rules and module boundaries (`AGENTS.md`) before writing code so baseline routing, hazard modeling, A* search, CSP allocation, and evaluation remained cleanly decoupled.
2. **Incremental Checkpoint Verification:** Built and verified one module at a time, running `python -m pytest tests/ -v` after every file change before committing to Git.
3. **Empirical Refinement Loop:** Used multi-seed benchmark metrics (`evaluation/benchmark.py`) to detect subtle runtime bottlenecks and refine agent behavior.

---

## 3. Representative Prompts Used
- *"Create `configs/campus_map.json` representing a 2-floor campus building with 12 classrooms, 4 hallways, 2 stairwells, and 2 exits, including `base_time` and `max_capacity` on every directed edge."*
- *"Implement a probabilistic SimPy hazard process in `src/hazard_model.py` that triggers at `t = 10.0s`, blocks one random hallway completely, and spreads smoke to adjacent hallways with probability 0.5."*
- *"Build an informed A* evacuation planner in `src/search_planner.py` using a floor-aware admissible heuristic and dynamic edge costs combining smoke multipliers and congestion delay."*
- *"Formulate exit load balancing in `src/csp_allocator.py` using Google OR-Tools CP-SAT to minimize peak exit congestion waves while respecting reachability and capacity constraints."*

---

## 4. Challenges Encountered & Validation of AI-Generated Code
Every AI-generated module was validated with automated `pytest` suites (30 unit and integration tests) and live simulation runs, catching and resolving several real issues:
1. **Single-Door Classroom Isolation During Hazard Tests:** In `tests/test_search_planner.py`, testing rerouting from classroom `C201` failed when `H3` was blocked because `C201` only connects to `H3` (making it physically trapped). We updated the test to evaluate rerouting from multi-path junction nodes (`S1`) and gracefully count trapped single-door rooms in full-building simulations.
2. **Post-Hazard Exit Lock-In (`src/ai_simulator.py`):** Initial 5-trial benchmarks revealed that keeping students locked to their $t = 0$ CSP-assigned exit (`preferred_exit`) after a hazard triggered at $t = 10\text{s}$ increased stuck counts when that exit's corridor became blocked. Updating `_dynamic_walk_to_exit` to release `preferred_exit` once `hazard_state.active` became `True` enabled true dynamic exit-switching and improved evacuation performance.
3. **Environment Dependency Verification:** Validated missing packages (`ortools`, `matplotlib`) in the local Python 3.12 environment and pinned all required libraries in `requirements.txt`.
