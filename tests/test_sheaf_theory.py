"""Adversarial tests for finite sheaf and Čech-nerve behavior."""

from __future__ import annotations

import numpy as np
import pytest

from agent_sheaf_theory import (
    AgentSheafSystem,
    CechCocycle,
    OpenSet,
    Presheaf,
    Sheaf,
    Topology,
    compute_cech_cohomology,
    compute_nerve_cohomology,
)


def test_open_set_identity_depends_on_elements_not_display_name():
    left = OpenSet("left", frozenset({"a"}))
    alias = OpenSet("alias", frozenset({"a"}))
    assert left == alias
    assert hash(left) == hash(alias)
    assert len({left, alias}) == 1


def test_open_set_normalizes_mutable_input():
    source = {"a"}
    open_set = OpenSet("U", source)  # type: ignore[arg-type]
    source.add("b")
    assert open_set.elements == frozenset({"a"})


def test_topology_rejects_non_subsets():
    topology = Topology({"a"})
    with pytest.raises(ValueError, match="outside the base set"):
        topology.add_open_set("bad", {"a", "b"})


def test_topology_closes_under_union_and_intersection():
    topology = Topology({"a", "b", "c"})
    u = topology.add_open_set("U", {"a", "b"})
    v = topology.add_open_set("V", {"b", "c"})
    assert topology.intersection(u, v).elements == frozenset({"b"})
    assert topology.union(u, v).elements == frozenset({"a", "b", "c"})
    assert topology.is_valid_topology()


def test_topology_returns_canonical_open_for_alias():
    topology = Topology({"a"})
    original = topology.add_open_set("first", {"a"})
    alias = topology.add_open_set("second", {"a"})
    assert alias is original


def test_topology_rejects_foreign_open_even_if_not_registered():
    topology = Topology({"a", "b"})
    foreign = OpenSet("foreign", frozenset({"a"}))
    with pytest.raises(ValueError, match="not registered"):
        topology.require_open(foreign)


def test_presheaf_rejects_assignment_to_foreign_open():
    topology = Topology({"a", "b"})
    presheaf = Presheaf(topology)
    with pytest.raises(ValueError, match="not registered"):
        presheaf.assign_section(OpenSet("foreign", frozenset({"a"})), {"a": 1})


def test_restriction_requires_subset_relation():
    topology = Topology({"a", "b"})
    u = topology.add_open_set("U", {"a"})
    v = topology.add_open_set("V", {"b"})
    presheaf = Presheaf(topology)
    with pytest.raises(ValueError, match="subset"):
        presheaf.define_restriction(u, v, lambda value: value)


def test_identity_restriction_is_automatic():
    topology = Topology({"a"})
    u = topology.add_open_set("U", {"a"})
    presheaf = Presheaf(topology)
    value = {"a": np.array([1, 2])}
    assert presheaf.apply_restriction(u, u, value) is value


def test_restrict_uses_stored_section_but_apply_uses_candidate():
    topology = Topology({"a", "b"})
    u = topology.whole_set
    v = topology.add_open_set("V", {"a"})
    presheaf = Presheaf(topology)
    presheaf.assign_section(u, {"a": "stored", "b": "stored"})
    presheaf.define_restriction(u, v, lambda values: {"a": values["a"]})
    assert presheaf.restrict(u, v) == {"a": "stored"}
    assert presheaf.apply_restriction(u, v, {"a": "candidate"}) == {"a": "candidate"}


def _two_open_sheaf():
    topology = Topology({"a", "b", "c"})
    u = topology.add_open_set("U", {"a", "b"})
    v = topology.add_open_set("V", {"b", "c"})
    sheaf = Sheaf(topology)
    intersection = topology.intersection(u, v)
    sheaf.define_restriction(u, intersection, lambda values: {"b": values["b"]})
    sheaf.define_restriction(v, intersection, lambda values: {"b": values["b"]})
    return topology, sheaf, u, v


def test_compatibility_checks_supplied_candidates_not_stored_values():
    _, sheaf, u, v = _two_open_sheaf()
    sheaf.assign_section(u, {"a": 0, "b": "stored"})
    sheaf.assign_section(v, {"b": "stored", "c": 0})
    report = sheaf.compatibility_report(
        {u: {"a": 1, "b": "left"}, v: {"b": "right", "c": 2}}
    )
    assert not report.compatible
    assert report.conflict_count == 1


def test_numpy_sections_compare_without_ambiguous_truth_error():
    _, sheaf, u, v = _two_open_sheaf()
    good = sheaf.compatibility_report(
        {
            u: {"a": 0, "b": np.array([1.0, np.nan])},
            v: {"b": np.array([1.0, np.nan]), "c": 2},
        }
    )
    bad = sheaf.compatibility_report(
        {
            u: {"a": 0, "b": np.array([1.0, 2.0])},
            v: {"b": np.array([1.0, 3.0]), "c": 2},
        }
    )
    assert good.compatible
    assert not bad.compatible


def test_object_numpy_arrays_compare_nan_values_without_ambiguity():
    topology = Topology({"a", "b", "c"})
    u = topology.add_open_set("U", {"a", "b"})
    v = topology.add_open_set("V", {"b", "c"})
    overlap = topology.intersection(u, v)
    sheaf = Sheaf(topology)
    sheaf.define_restriction(u, overlap, lambda value: value)
    sheaf.define_restriction(v, overlap, lambda value: value)
    left = np.array([{"x": np.nan}], dtype=object)
    right = np.array([{"x": np.nan}], dtype=object)
    assert sheaf.compatibility_report({u: left, v: right}).compatible


def test_missing_restriction_is_reported_not_silently_counted_as_cohomology():
    topology = Topology({"a", "b", "c"})
    u = topology.add_open_set("U", {"a", "b"})
    v = topology.add_open_set("V", {"b", "c"})
    sheaf = Sheaf(topology)
    report = sheaf.compatibility_report({u: {"a": 1, "b": 2}, v: {"b": 2, "c": 3}})
    assert not report.compatible
    assert report.missing_restriction_count == 1
    assert report.conflict_count == 0


def test_keyerror_inside_existing_restriction_is_not_mislabeled_missing():
    topology = Topology({"a", "b", "c"})
    u = topology.add_open_set("U", {"a", "b"})
    v = topology.add_open_set("V", {"b", "c"})
    overlap = topology.intersection(u, v)
    sheaf = Sheaf(topology)
    sheaf.define_restriction(u, overlap, lambda _value: {}["absent"])
    sheaf.define_restriction(v, overlap, lambda value: value)
    with pytest.raises(KeyError, match="absent"):
        sheaf.compatibility_report({u: 1, v: 1})


def test_gluing_function_sections_is_unique_and_exact():
    topology, sheaf, u, v = _two_open_sheaf()
    glued = sheaf.glue_sections(
        {u: {"a": 1, "b": 2}, v: {"b": 2, "c": 3}}, topology.whole_set
    )
    assert glued == {"a": 1, "b": 2, "c": 3}
    assert sheaf.sections[topology.whole_set] == glued


def test_gluing_rejects_non_function_sections():
    topology, sheaf, u, v = _two_open_sheaf()
    with pytest.raises(TypeError, match="mapping-valued"):
        sheaf.glue_sections({u: "x", v: "x"}, topology.whole_set)


def test_gluing_rejects_incomplete_local_domain():
    topology, sheaf, u, v = _two_open_sheaf()
    with pytest.raises(ValueError, match="domain must exactly equal"):
        sheaf.glue_sections({u: {"b": 2}, v: {"b": 2, "c": 3}}, topology.whole_set)


def test_gluing_rejects_cover_that_does_not_equal_target():
    topology = Topology({"a", "b"})
    u = topology.add_open_set("U", {"a"})
    sheaf = Sheaf(topology)
    with pytest.raises(ValueError, match="must equal the target"):
        sheaf.glue_sections({u: {"a": 1}}, topology.whole_set)


def _circle_cover():
    topology = Topology({"a", "b", "c"})
    u = topology.add_open_set("U", {"a", "b"})
    v = topology.add_open_set("V", {"b", "c"})
    w = topology.add_open_set("W", {"a", "c"})
    return topology, [u, v, w]


def test_nerve_circle_has_one_h1_class():
    topology, cover = _circle_cover()
    result = compute_nerve_cohomology(topology, cover)
    assert (result.H0, result.H1, result.H2) == (1, 1, 0)
    assert result.method == "cover-nerve with constant real coefficients"


def test_filled_triangle_has_zero_h1():
    topology = Topology({"a", "b", "c", "d"})
    cover = [
        topology.add_open_set("U", {"a", "b", "d"}),
        topology.add_open_set("V", {"b", "c", "d"}),
        topology.add_open_set("W", {"a", "c", "d"}),
    ]
    result = compute_nerve_cohomology(topology, cover)
    assert (result.H0, result.H1, result.H2) == (1, 0, 0)


def test_disconnected_cover_has_two_h0_components():
    topology = Topology({"a", "b"})
    u = topology.add_open_set("U", {"a"})
    v = topology.add_open_set("V", {"b"})
    assert compute_nerve_cohomology(topology, [u, v]).H0 == 2


def test_empty_cover_is_rejected():
    topology = Topology({"a"})
    with pytest.raises(ValueError, match="must not be empty"):
        compute_nerve_cohomology(topology, [])


def test_duplicate_cover_members_are_rejected_even_with_different_names():
    topology = Topology({"a"})
    with pytest.raises(ValueError, match="duplicate"):
        compute_nerve_cohomology(
            topology,
            [OpenSet("first", frozenset({"a"})), OpenSet("second", frozenset({"a"}))],
        )


def test_foreign_cover_member_is_rejected():
    topology = Topology({"a", "b"})
    with pytest.raises(ValueError, match="not registered"):
        compute_nerve_cohomology(topology, [OpenSet("foreign", frozenset({"a"}))])


def test_proper_subfamily_is_not_accepted_as_a_cover():
    topology = Topology({"a", "b"})
    u = topology.add_open_set("u", {"a"})
    with pytest.raises(ValueError, match="must cover"):
        compute_nerve_cohomology(topology, [u])


def test_legacy_cech_entry_point_is_honest_nerve_computation():
    topology, cover = _circle_cover()
    sheaf = Sheaf(topology)
    assert compute_cech_cohomology(sheaf, cover) == compute_nerve_cohomology(
        topology, cover
    )


def test_constant_coefficient_cocycle_rejects_nonzero_triangle_coboundary():
    topology = Topology({"a", "b", "c", "d"})
    u = topology.add_open_set("U", {"a", "b", "d"})
    v = topology.add_open_set("V", {"b", "c", "d"})
    w = topology.add_open_set("W", {"a", "c", "d"})
    cocycle = CechCocycle({(u, v): 0.0, (u, w): 0.0, (v, w): 1.0})
    assert not cocycle.is_cocycle(Sheaf(topology))


def test_cech_cocycle_rejects_inconsistent_reverse_orientation():
    topology, cover = _circle_cover()
    u, v, _ = cover
    sheaf = Sheaf(topology)
    cocycle = CechCocycle({(u, v): 1.0, (v, u): 1.0})
    assert not cocycle.is_cocycle(sheaf)


def test_cech_cocycle_rejects_edges_without_overlap():
    topology = Topology({"a", "b"})
    u = topology.add_open_set("u", {"a"})
    v = topology.add_open_set("v", {"b"})
    assert not CechCocycle({(u, v): 0.0}).is_cocycle(Sheaf(topology))


def test_cech_cocycle_requires_every_nerve_edge_and_real_scalar_values():
    topology, cover = _circle_cover()
    u, v, w = cover
    sheaf = Sheaf(topology)
    assert not CechCocycle({(u, v): 0.0, (v, w): 0.0}).is_cocycle(sheaf)
    assert not CechCocycle({(u, v): 0.0}, cover=tuple(cover)).is_cocycle(sheaf)
    assert not CechCocycle({(u, v): "not-real", (v, w): 0.0, (u, w): 0.0}).is_cocycle(
        sheaf
    )
    assert not CechCocycle({(u, v): 1j, (v, w): 0.0, (u, w): 0.0}).is_cocycle(sheaf)


def test_cech_cocycle_uses_explicit_strict_tolerance():
    topology = Topology({"a", "b", "c", "d"})
    u = topology.add_open_set("U", {"a", "b", "d"})
    v = topology.add_open_set("V", {"b", "c", "d"})
    w = topology.add_open_set("W", {"a", "c", "d"})
    cocycle = CechCocycle({(u, v): 0.0, (u, w): 0.0, (v, w): 1e-9})
    assert not cocycle.is_cocycle(Sheaf(topology))
    with pytest.raises(ValueError, match="tolerance"):
        CechCocycle({}, cover=(topology.whole_set,), tolerance=-1).is_cocycle(
            Sheaf(topology)
        )


def test_explicit_cocycle_cover_rejects_extra_edge_vertices():
    topology, cover = _circle_cover()
    u, v, _ = cover
    whole = topology.whole_set
    cocycle = CechCocycle({(u, whole): 0.0}, cover=(u, v))
    assert not cocycle.is_cocycle(Sheaf(topology))


def test_tetrahedron_boundary_has_one_h2_class():
    points = {"012", "013", "023", "123"}
    topology = Topology(points)
    cover = [
        topology.add_open_set(
            str(index), {point for point in points if str(index) in point}
        )
        for index in range(4)
    ]
    result = compute_nerve_cohomology(topology, cover)
    assert (result.H0, result.H1, result.H2) == (1, 0, 1)


def test_constant_coefficient_cocycle_accepts_closed_triangle_values():
    topology = Topology({"a", "b", "c", "d"})
    u = topology.add_open_set("U", {"a", "b", "d"})
    v = topology.add_open_set("V", {"b", "c", "d"})
    w = topology.add_open_set("W", {"a", "c", "d"})
    cocycle = CechCocycle({(u, v): 1.0, (u, w): 3.0, (v, w): 2.0})
    assert cocycle.is_cocycle(Sheaf(topology))


def test_agent_neighborhood_rejects_unknown_agent():
    system = AgentSheafSystem({"a", "b"})
    with pytest.raises(ValueError, match="outside the base set"):
        system.add_neighborhood("bad", {"a", "c"})


def test_agent_observation_must_be_mapping_on_exact_neighborhood():
    system = AgentSheafSystem({"a", "b"})
    system.add_neighborhood("A", {"a"})
    with pytest.raises(TypeError, match="mapping"):
        system.add_local_observation("A", 7)
    with pytest.raises(ValueError, match="domain must exactly equal"):
        system.add_local_observation("A", {"b": 7})


def test_agent_compatibility_and_consensus_for_function_sections():
    system = AgentSheafSystem({"a", "b", "c"})
    system.add_neighborhood("left", {"a", "b"})
    system.add_neighborhood("right", {"b", "c"})
    system.add_local_observation("left", {"a": 1, "b": 2})
    system.add_local_observation("right", {"b": 2, "c": 3})
    system.share_information()
    assert system.check_global_consistency()
    assert system.achieve_consensus() == {"a": 1, "b": 2, "c": 3}


def test_agent_inconsistency_report_is_not_mislabeled_as_cohomology():
    system = AgentSheafSystem({"a", "b", "c"})
    system.add_neighborhood("left", {"a", "b"})
    system.add_neighborhood("right", {"b", "c"})
    system.add_local_observation("left", {"a": 1, "b": 2})
    system.add_local_observation("right", {"b": 99, "c": 3})
    system.share_information()
    report = system.measure_inconsistency()
    assert not report.compatible
    assert report.conflict_count == 1
    assert not hasattr(report, "H1")


def test_agent_empty_consensus_and_empty_topology_cohomology_are_rejected():
    system = AgentSheafSystem(set())
    with pytest.raises(ValueError, match="No local observations"):
        system.achieve_consensus()
    with pytest.raises(ValueError, match="No neighborhoods"):
        system.compute_nerve_cohomology()
