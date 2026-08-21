# Agent Sheaf Theory

Local-to-global reasoning for distributed agents — using sheaf cohomology to detect and measure inconsistencies in multi-agent knowledge.

## The Problem

Multi-agent systems face a fundamental challenge: **how do local observations compose into global knowledge?**

- Agent A sees temperature=20
- Agent B sees temperature=20
- Agent C sees temperature=25
- A and B overlap, B and C overlap, but A and C don't directly communicate

Is there a global consensus? Where are the inconsistencies? How many "holes" exist in the distributed knowledge?

Standard approaches (voting, averaging, consensus algorithms) are ad-hoc. **Sheaf theory** provides the rigorous mathematical framework.

## The Math

A **sheaf** assigns data to open sets of a topological space, with restriction maps that satisfy the **gluing axiom**:

> If local sections agree on all overlaps, they glue into a unique global section.

When gluing fails, **sheaf cohomology** measures the obstruction:

- **H⁰** = global sections (consensus)
- **H¹** = pairwise incompatibilities (communication gaps)
- **H²** = higher-order obstructions (topological holes)

## Usage

```python
from agent_sheaf_theory import AgentSheafSystem

# Create agent network
system = AgentSheafSystem({"A", "B", "C", "D"})

# Define communication neighborhoods
U = system.add_agent_neighborhood("U", {"A", "B"})
V = system.add_agent_neighborhood("V", {"B", "C"})
W = system.add_agent_neighborhood("W", {"C", "D"})

# Agents make observations
system.agent_observes(U, "temperature=20")
system.agent_observes(V, "temperature=20")
system.agent_observes(W, "temperature=25")

# Share information on overlaps
system.share_information(U, system.topology.intersection(U, V))
system.share_information(V, system.topology.intersection(U, V))
system.share_information(V, system.topology.intersection(V, W))
system.share_information(W, system.topology.intersection(V, W))

# Check consensus
is_consistent = system.check_consensus([U, V, W])  # False

# Measure inconsistency
cohomology = system.measure_inconsistency([U, V, W])
print(f"H0={cohomology.H0} (global sections)")
print(f"H1={cohomology.H1} (obstructions)")
```

## Why This Matters

1. **Formal consistency**: Gluing axiom provides rigorous consensus checking
2. **Quantified inconsistency**: H¹ counts exactly how many communication gaps exist
3. **Topology-aware**: Accounts for communication structure (who can talk to whom)
4. **Obstruction detection**: Identifies where consensus is impossible
5. **Universal**: Same framework works for sensor networks, distributed databases, federated learning

## Demo

```bash
python agent_sheaf_theory.py
```

## Tests

```bash
pip install pytest
python -m pytest tests/ -v
```

## License

MIT

## Related

- [agent-memory-topology](https://github.com/Kubo-cmd/agent-memory-topology) — Persistent homology
- [agent-wasserstein-geometry](https://github.com/Kubo-cmd/agent-wasserstein-geometry) — Optimal transport
- [agent-information-geometry](https://github.com/Kubo-cmd/agent-information-geometry) — Fisher information
- [agent-category-theory](https://github.com/Kubo-cmd/agent-category-theory) — Composition framework

## Agent Math Series

Part of a 12-repo series applying advanced mathematics to agent systems:

- [agent-category-theory](https://github.com/Kubo-cmd/agent-category-theory) - Composition algebra
- [agent-lie-groups](https://github.com/Kubo-cmd/agent-lie-groups) - Continuous symmetry
- [agent-knot-theory](https://github.com/Kubo-cmd/agent-knot-theory) - Entanglement invariants
- [agent-tqft](https://github.com/Kubo-cmd/agent-tqft) - Topological QFT
- [agent-operad-theory](https://github.com/Kubo-cmd/agent-operad-theory) - Multi-input composition
- [agent-homotopy-type-theory](https://github.com/Kubo-cmd/agent-homotopy-type-theory) - Identity types
- [agent-topos-theory](https://github.com/Kubo-cmd/agent-topos-theory) - Logic and geometry
- [agent-sheaf-theory](https://github.com/Kubo-cmd/agent-sheaf-theory) - Local-to-global data
- [agent-representation-theory](https://github.com/Kubo-cmd/agent-representation-theory) - Symmetry representations
- [agent-information-geometry](https://github.com/Kubo-cmd/agent-information-geometry) - Fisher information
- [agent-wasserstein-geometry](https://github.com/Kubo-cmd/agent-wasserstein-geometry) - Optimal transport
- [agent-memory-topology](https://github.com/Kubo-cmd/agent-memory-topology) - Persistent homology

