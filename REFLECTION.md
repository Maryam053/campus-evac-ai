
## 1. Technical Challenges & How We Overcame Them
- **Balancing Global Optimization with Local Reactivity:** Pure global CSP assignment at $t = 0$ assumes static corridor availability, whereas pure reactive A* ignores global exit bottlenecks. Combining both—using Google OR-Tools CP-SAT for initial exit load balancing at $t = 0$ and releasing the exit lock for dynamic A* replanning when hazards erupt at $t = 10\text{s}$—produced the strongest overall evacuation speed and adaptability.
- **Modeling Realistic Bottlenecks Without Deadlocks:** Enforcing hard `max_capacity` limits via `simpy.Resource` gates on stairwells and exits accurately reproduces real-world queueing, but required re-checking `get_effective_edge_time()` *after* acquiring a resource lock so waiting students do not step into a corridor that caught fire while they were queued.
- **Smooth Visualization of Discrete Events:** Because SimPy jumps asynchronously from event to event, rendering smooth movement required building a fixed-interval (`dt = 0.5s`) position interpolator in `main.py` that tracks each agent's active edge start and completion timestamps.

---

## 2. Current System Limitations
1. **Single-Door Classroom Vulnerability:** In `configs/campus_map.json`, classrooms connect to a single adjacent hallway (`H1`–`H4`). If that specific hallway becomes completely blocked (`base_time = inf`), students still inside those rooms cannot physically exit, reflecting realistic architectural dead-ends rather than an algorithmic failure.
2. **Static Hazard Snapshot After Ignition:** The current hazard model triggers one primary blockage and probabilistic smoke event at $t = 10.0\text{s}$ rather than continuously spreading smoke to additional corridors every $k$ seconds.
3. **Homogeneous Agent Walking Speeds:** All simulated students share uniform baseline traversal speeds and compliance with rerouting instructions.

---

## 3. Lessons Learned & Future Improvements
- **Key Lesson:** Empirical multi-seed benchmarking (`evaluation/benchmark.py`) is indispensable—our initial 5-trial runs immediately exposed post-hazard exit lock-in that unit tests alone did not reveal.
- **Future Improvements:**
  - **Multi-Stage Smoke & Fire Spread:** Extend `hazard_process` into a Markov chain where smoke gradually transitions into full blockage over time, requiring proactive predictive A* routing.
  - **Heterogeneous Agent Profiles:** Introduce accessibility constraints (e.g., agents unable to use stairs without assistance) into the OR-Tools CSP formulation.
  - **Multi-Building Campus Scale:** Expand `configs/campus_map.json` to a 4-floor or multi-wing campus with dynamic digital exit signage updates.