# Architectural and Technical Decisions (`DECISIONS.md`)

This document records the core engineering and AI design decisions made during the development of **Campus Emergency Routing Simulator (`campus-evac-ai`)**, including alternatives considered and trade-offs.

---

## 1. Directed Multi-Floor Graph Representation (`NetworkX DiGraph`)
- **Decision:** Model the 2-floor campus as a directed weighted graph (`nx.DiGraph`) configured via `configs/campus_map.json` with 20 nodes (12 classrooms, 4 hallways, 2 stairwells, 2 exits) and 32 directed edges.
- **Alternatives Considered:**
  - *2D Grid / Cellular Automata:* Rejected because university buildings consist of discrete rooms, corridors, and stairwells with explicit width/capacity limits rather than uniform grid cells.
  - *Undirected Graph (`nx.Graph`):* Rejected because directional flow rules (e.g., descending stairwells `S2 -> S1` during evacuation vs. ascending against crowd flow) require asymmetric traversal costs and capacities.
- **Trade-offs:** A topological graph abstracts away fine-grained wall collisions inside a single room, but enables exact capacity modeling and fast A* / CP-SAT optimization across hundreds of agents.

## 2. Discrete-Event Simulation Engine (`SimPy`)
- **Decision:** Use **SimPy** process-based discrete-event simulation (`simpy.Environment` and `simpy.Resource`) rather than a fixed-step `for`-loop tick engine.
- **Alternatives Considered:**
  - *Fixed Time-Step Loop (`dt = 1s`):* Rejected because asynchronous events (hazard ignition at $t = 10.0\text{s}$, variable congestion delays, and stairwell queue releases) are cleaner and deterministic with event-driven yields.
- **Trade-offs:** SimPy requires a secondary frame-sampling recorder (`record_evacuation_frames` in `main.py`) to interpolate smooth positions for Matplotlib animation, which was cleanly isolated in the visualization layer.

## 3. Informed A* Search with Floor-Aware Admissible Heuristic (`src/search_planner.py`)
- **Decision:** Implement dynamic A* pathfinding using an admissible floor-drop heuristic ($h(n) = \min\_stair\_cost \times (\text{floor}(n) - \text{floor}(\text{exit}))$) combined with live edge cost $c(u, v) = t_{\text{eff}}(u, v) + d_{\text{cong}}(u, v)$.
- **Alternatives Considered:**
  - *Static Dijkstra (`src/baseline.py`):* Kept strictly as a baseline benchmark; fails when hallways block mid-evacuation because it ignores live hazards and congestion.
  - *Euclidean Distance Heuristic:* Rejected because straight-line distance across Floor 2 ignores the mandatory bottleneck through stairwells (`S2 -> S1`), whereas minimum stairwell traversal time is guaranteed admissible and never overestimates true remaining travel time.
- **Trade-offs:** Node-by-node replanning (`reroute_if_needed`) adds minor per-intersection CPU overhead, but keeps simulation runtime under 0.1 seconds per trial while allowing immediate reaction to hazards.

## 4. Constraint Satisfaction Exit Balancing (`Google OR-Tools CP-SAT`)
- **Decision:** Formulate exit assignment (`E1` vs. `E2`) as a Constraint Programming (CP-SAT) minimax wave-balancing problem in `src/csp_allocator.py`, paired with runtime `simpy.Resource` capacity gates at stairwells and exit corridors.
- **Alternatives Considered:**
  - *Greedy Nearest-Exit Assignment:* Causes severe overcrowding at whichever exit is closer to the majority of spawned classrooms.
  - *Pure Linear Programming (`scipy.optimize`):* CP-SAT handles binary student-to-exit variables $x_{i,e} \in \{0,1\}$ and integer ceiling wave constraints natively with exact optimality guarantees.
- **Trade-offs:** Locking students to their initial CSP exit after a fire starts caused unnecessary detours when one exit's corridor became blocked; we resolved this by releasing the initial exit lock (`active_target = None`) once `hazard_state.active` triggers at $t = 10.0\text{s}$.

## 5. Probabilistic Hazard & Smoke Propagation Model (`src/hazard_model.py`)
- **Decision:** Trigger a deterministic-time ($t = 10.0\text{s}$) stochastic hallway blockage (`base_time = inf`) with probabilistic smoke spread ($p = 0.5$, $1.5\times$ traversal slowdown) to adjacent hallways using seeded `random.Random` instances.
- **Alternatives Considered:**
  - *Fully Unseeded Randomness:* Rejected because reproducible seeds (`--seed 42`) are essential for controlled A/B benchmarking across Baseline, Dynamic A*, and Full AI strategies.