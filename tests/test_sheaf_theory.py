"""Tests for agent sheaf theory."""

import pytest
from agent_sheaf_theory import (
    OpenSet,
    Topology,
    Presheaf,
    Sheaf,
    AgentSheafSystem,
    compute_cech_cohomology,
    CohomologyResult,
)


# ---------------------------------------------------------------------------
# OpenSet
# ---------------------------------------------------------------------------

class TestOpenSet:
    def test_create_open_set(self):
        s = OpenSet("U", frozenset({"A", "B"}))
        assert s.name == "U"
        assert "A" in s
        assert "C" not in s

    def test_subset(self):
        u = OpenSet("U", frozenset({"A", "B"}))
        v = OpenSet("V", frozenset({"A", "B", "C"}))
        assert u <= v
        assert u < v

    def test_not_subset(self):
        u = OpenSet("U", frozenset({"A", "D"}))
        v = OpenSet("V", frozenset({"A", "B"}))
        assert not (u <= v)

    def test_equality(self):
        u1 = OpenSet("U", frozenset({"A", "B"}))
        u2 = OpenSet("U", frozenset({"A", "B"}))
        assert u1 == u2


# ---------------------------------------------------------------------------
# Topology
# ---------------------------------------------------------------------------

class TestTopology:
    def test_create_topology(self):
        t = Topology({"A", "B", "C"})
        assert t.base_set == {"A", "B", "C"}
        # Should have empty and whole set
        assert len(t.open_sets) == 2

    def test_add_open_set(self):
        t = Topology({"A", "B"})
        u = OpenSet("U", frozenset({"A"}))
        t.add_open_set(u)
        assert t.is_open(u)

    def test_intersection(self):
        t = Topology({"A", "B", "C"})
        u = OpenSet("U", frozenset({"A", "B"}))
        v = OpenSet("V", frozenset({"B", "C"}))
        t.add_open_set(u)
        t.add_open_set(v)
        inter = t.intersection(u, v)
        assert inter.elements == frozenset({"B"})
        assert t.is_open(inter)

    def test_union(self):
        t = Topology({"A", "B", "C"})
        u = OpenSet("U", frozenset({"A"}))
        v = OpenSet("V", frozenset({"B"}))
        t.add_open_set(u)
        t.add_open_set(v)
        union = t.union(u, v)
        assert union.elements == frozenset({"A", "B"})
        assert t.is_open(union)


# ---------------------------------------------------------------------------
# Presheaf
# ---------------------------------------------------------------------------

class TestPresheaf:
    def test_assign_and_get_section(self):
        t = Topology({"A", "B"})
        u = OpenSet("U", frozenset({"A", "B"}))
        t.add_open_set(u)
        p = Presheaf(t)
        p.assign_section(u, "data")
        assert p.get_section(u) == "data"

    def test_get_missing_section_raises(self):
        t = Topology({"A"})
        u = OpenSet("U", frozenset({"A"}))
        t.add_open_set(u)
        p = Presheaf(t)
        with pytest.raises(KeyError, match="No section"):
            p.get_section(u)

    def test_define_restriction(self):
        t = Topology({"A", "B"})
        u = OpenSet("U", frozenset({"A", "B"}))
        v = OpenSet("V", frozenset({"A"}))
        t.add_open_set(u)
        t.add_open_set(v)
        p = Presheaf(t)
        p.define_restriction(u, v, lambda x: x[:1])
        p.assign_section(u, [1, 2])
        assert p.restrict(u, v) == [1]

    def test_restriction_wrong_direction_raises(self):
        t = Topology({"A", "B", "C"})
        u = OpenSet("U", frozenset({"A"}))
        v = OpenSet("V", frozenset({"A", "B"}))
        t.add_open_set(u)
        t.add_open_set(v)
        p = Presheaf(t)
        with pytest.raises(ValueError, match="not a subset"):
            p.define_restriction(u, v, lambda x: x)


# ---------------------------------------------------------------------------
# Sheaf
# ---------------------------------------------------------------------------

class TestSheaf:
    def test_compatible_sections(self):
        t = Topology({"A", "B", "C"})
        u = OpenSet("U", frozenset({"A", "B"}))
        v = OpenSet("V", frozenset({"B", "C"}))
        t.add_open_set(u)
        t.add_open_set(v)
        uv = t.intersection(u, v)

        s = Sheaf(t)
        s.assign_section(u, "same")
        s.assign_section(v, "same")
        s.define_restriction(u, uv, lambda x: x)
        s.define_restriction(v, uv, lambda x: x)

        assert s.check_compatibility({u: "same", v: "same"}, t)

    def test_incompatible_sections(self):
        t = Topology({"A", "B", "C"})
        u = OpenSet("U", frozenset({"A", "B"}))
        v = OpenSet("V", frozenset({"B", "C"}))
        t.add_open_set(u)
        t.add_open_set(v)
        uv = t.intersection(u, v)

        s = Sheaf(t)
        s.assign_section(u, "data1")
        s.assign_section(v, "data2")
        s.define_restriction(u, uv, lambda x: x)
        s.define_restriction(v, uv, lambda x: x)

        assert not s.check_compatibility({u: "data1", v: "data2"}, t)

    def test_glue_compatible_sections(self):
        t = Topology({"A", "B"})
        u = OpenSet("U", frozenset({"A"}))
        v = OpenSet("V", frozenset({"B"}))
        t.add_open_set(u)
        t.add_open_set(v)
        uv = t.intersection(u, v)
        whole = OpenSet("whole", frozenset({"A", "B"}))

        s = Sheaf(t)
        s.assign_section(u, "a")
        s.assign_section(v, "b")
        # Empty intersection → trivially compatible
        glued = s.glue_sections({u: "a", v: "b"}, whole)
        assert glued is not None


# ---------------------------------------------------------------------------
# AgentSheafSystem
# ---------------------------------------------------------------------------

class TestAgentSheafSystem:
    def test_create_system(self):
        sys = AgentSheafSystem({"A", "B", "C"})
        assert sys.agents == {"A", "B", "C"}

    def test_add_neighborhood(self):
        sys = AgentSheafSystem({"A", "B", "C"})
        u = sys.add_agent_neighborhood("U", {"A", "B"})
        assert u.elements == frozenset({"A", "B"})

    def test_agent_observes(self):
        sys = AgentSheafSystem({"A", "B"})
        u = sys.add_agent_neighborhood("U", {"A", "B"})
        sys.agent_observes(u, "obs1")
        assert sys.sheaf.get_section(u) == "obs1"

    def test_consistent_observations(self):
        sys = AgentSheafSystem({"A", "B", "C"})
        u = sys.add_agent_neighborhood("U", {"A", "B"})
        v = sys.add_agent_neighborhood("V", {"B", "C"})
        sys.agent_observes(u, "same")
        sys.agent_observes(v, "same")
        sys.share_information(u, sys.topology.intersection(u, v))
        sys.share_information(v, sys.topology.intersection(u, v))
        assert sys.check_consensus([u, v])

    def test_inconsistent_observations(self):
        sys = AgentSheafSystem({"A", "B", "C"})
        u = sys.add_agent_neighborhood("U", {"A", "B"})
        v = sys.add_agent_neighborhood("V", {"B", "C"})
        sys.agent_observes(u, "data1")
        sys.agent_observes(v, "data2")
        sys.share_information(u, sys.topology.intersection(u, v))
        sys.share_information(v, sys.topology.intersection(u, v))
        assert not sys.check_consensus([u, v])

    def test_measure_inconsistency(self):
        sys = AgentSheafSystem({"A", "B", "C"})
        u = sys.add_agent_neighborhood("U", {"A", "B"})
        v = sys.add_agent_neighborhood("V", {"B", "C"})
        sys.agent_observes(u, "data1")
        sys.agent_observes(v, "data2")
        sys.share_information(u, sys.topology.intersection(u, v))
        sys.share_information(v, sys.topology.intersection(u, v))
        result = sys.measure_inconsistency([u, v])
        assert isinstance(result, CohomologyResult)
        assert result.H1 >= 1  # Should detect inconsistency


# ---------------------------------------------------------------------------
# Cohomology
# ---------------------------------------------------------------------------

class TestCohomology:
    def test_cohomology_result_repr(self):
        r = CohomologyResult(H0=1, H1=0, H2=0)
        assert "H0=1" in repr(r)
        assert "H1=0" in repr(r)

    def test_consistent_has_zero_h1(self):
        t = Topology({"A", "B"})
        u = OpenSet("U", frozenset({"A"}))
        v = OpenSet("V", frozenset({"B"}))
        t.add_open_set(u)
        t.add_open_set(v)
        s = Sheaf(t)
        s.assign_section(u, "same")
        s.assign_section(v, "same")
        result = compute_cech_cohomology(s, [u, v])
        assert result.H1 == 0
