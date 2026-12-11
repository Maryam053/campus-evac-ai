# Campus Emergency Routing Simulator

Multi-agent campus emergency routing simulator. Python models the campus as a graph (NetworkX), advances events in discrete time (SimPy), and solves routes and assignments (OR-Tools).

Agents working in this repo should extend that split. Do not collapse graph building, simulation, and optimization into one script.

## Layout

```
configs/          # YAML/JSON settings only; no path literals in code
src/
  graph/          # NetworkX campus network: nodes, edges, capacities
  agents/         # Evacuees, responders, and their decision policies
  routing/        # OR-Tools models and solvers
  simulation/     # SimPy processes, clocks, and event handlers
  io/             # Load configs and campus data; write results
tests/
```

Import across packages through public functions. Keep SimPy process logic out of OR-Tools model builders, and keep solver code out of graph construction.

## Coding standards

- **PEP 8.** Format with a formatter compatible with PEP 8. Names are `snake_case` for functions and variables, `PascalCase` for classes.
- **Type hints** on every public function, method, and attribute. Prefer concrete types (`list[int]`, `dict[str, float]`) over untyped containers.
- **Docstrings** on every public module, class, and function. Use a one-line summary, then `Args`, `Returns`, and `Raises` when those apply.
- **Logging, not print.** Use the `logging` module. Log events and failures with a logger named after the module. Reserve `print` for CLI entry points that emit a final user-facing result.
- **No hardcoded paths.** Resolve data, config, and output locations from `configs/` or CLI arguments. Build paths with `pathlib.Path` relative to the project root or a configured directory.
- **Configs live in `configs/`.** Defaults, scenario parameters, and file locations belong there. Code reads them; it does not embed scenario numbers, file names, or absolute paths.

```python
# Bad
GRAPH_PATH = "C:/Users/me/campus.json"
print(f"Loaded {n} nodes")

# Good
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

def load_campus(config_path: Path) -> CampusGraph:
    """Load the campus network described by a config file.

    Args:
        config_path: Path to a YAML file under configs/.

    Returns:
        The constructed campus graph.

    Raises:
        FileNotFoundError: If config_path does not exist.
    """
    logger.info("Loading campus config from %s", config_path)
    ...
```

## Working in this repo

- Add behavior in the package that owns it (`graph`, `agents`, `routing`, `simulation`, `io`).
- Put new scenario knobs in `configs/`, then thread them in as typed arguments.
- Cover routing and simulation changes with tests under `tests/`.
- Do not add dependencies beyond the standard library, NetworkX, SimPy, and OR-Tools unless the task requires it.
