# Agent Sheaf Theory

A small, finite, testable implementation of sheaf-style consistency for
multi-agent systems.

The package makes two boundaries explicit:

1. Agent observations use the concrete sheaf of functions. A section on an
   open set `U` is a mapping whose keys are exactly the agents in `U`.
   Restrictions filter that mapping to a smaller open set. Compatible local
   sections glue to one unique mapping on their union.
2. `compute_nerve_cohomology` computes the simplicial cohomology dimensions of
   the selected cover's nerve with constant real coefficients. It does not
   claim to compute cohomology of arbitrary Python-valued sections, and it does
   not interpret data conflicts as cohomology classes.

This distinction prevents pairwise mismatch counts from being mislabeled as
Čech cohomology.

## Install

```bash
python -m pip install .
```

For development:

```bash
python -m pip install -e '.[dev]'
pytest
```

Python 3.9 through 3.12 is supported.

## Function-valued local observations

```python
from agent_sheaf_theory import AgentSheafSystem

system = AgentSheafSystem({"sensor-a", "sensor-b", "sensor-c"})
system.add_neighborhood("left", {"sensor-a", "sensor-b"})
system.add_neighborhood("right", {"sensor-b", "sensor-c"})

system.add_local_observation(
    "left", {"sensor-a": 10.0, "sensor-b": 20.0}
)
system.add_local_observation(
    "right", {"sensor-b": 20.0, "sensor-c": 30.0}
)

system.share_information()
report = system.measure_inconsistency()
assert report.compatible
assert system.achieve_consensus() == {
    "sensor-a": 10.0,
    "sensor-b": 20.0,
    "sensor-c": 30.0,
}
```

If overlap values differ, `measure_inconsistency()` returns a
`CompatibilityReport` with structured conflicts. Missing restriction maps are
reported separately from conflicting values. NumPy arrays are compared without
ambiguous truth-value errors.

## Cover-nerve cohomology

```python
from agent_sheaf_theory import Topology, compute_nerve_cohomology

topology = Topology({"a", "b", "c"})
cover = [
    topology.add_open_set("U", {"a", "b"}),
    topology.add_open_set("V", {"b", "c"}),
    topology.add_open_set("W", {"a", "c"}),
]

result = compute_nerve_cohomology(topology, cover)
assert (result.H0, result.H1, result.H2) == (1, 1, 0)
```

The three sets have pairwise intersections but no triple intersection, so their
nerve is a one-dimensional cycle. The implementation builds integer boundary
matrices and computes their ranks exactly over the rational numbers:

- `H0 = dim(C0) - rank(d1)`
- `H1 = dim(C1) - rank(d1) - rank(d2)`
- `H2 = dim(C2) - rank(d2) - rank(d3)`

The legacy `compute_cech_cohomology(sheaf, cover)` entry point delegates to the
same explicitly labeled cover-nerve computation.

## Guarantees and limits

- `OpenSet` identity is determined by elements, not display names.
- Added sets generate finite union/intersection closure automatically.
- Sections and restrictions must use registered opens and valid subset maps.
- Gluing is implemented only for mapping-valued function sections.
- User-defined restriction maps are not automatically certified for all
  presheaf identity/composition laws.
- Compatibility is a data diagnostic, not a cohomology calculation.
- Cohomology is limited to the cover nerve with constant real coefficients.
- Boundary-matrix rank is exact over the rational numbers.
- `CechCocycle` accepts an explicit cover for complete-edge validation; when
  omitted, its cover vertices are inferred from the supplied edge support.

The module does not yet implement derived-functor sheaf cohomology or arbitrary
linear restriction maps.

## Tests

The test suite includes adversarial cases for aliases, topology closure,
foreign opens, invalid subset restrictions, candidate-versus-stored sections,
NumPy equality, missing restrictions, invalid gluing domains, empty and
duplicate covers, disconnected nerves, cycles, filled triangles, malformed
cocycles, and agent-domain validation.

```bash
pytest -q
```

## License

MIT
