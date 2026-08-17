#!/usr/bin/env python3
"""
Agent Sheaf Theory — Local-to-global reasoning for distributed agents.

Sheaf theory provides the mathematical framework for:
- Gluing local data into global consistency
- Tracking how information propagates across overlapping domains
- Detecting obstructions to global consistency
- Computing cohomology (measuring "holes" in data)

Applied to agents:
- Base space = agent communication topology
- Open sets = agent neighborhoods / communication ranges
- Sections = local agent observations / beliefs
- Restriction maps = information sharing between agents
- Gluing axiom = consensus mechanism
- Sheaf cohomology = measures inconsistency / communication gaps

This is the mathematics of distributed knowledge.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from collections import defaultdict
import numpy as np


# =============================================================================
# Topological Space: The communication topology
# =============================================================================

@dataclass(frozen=True)
class OpenSet:
    """An open set in the topology (agent neighborhood)."""
    name: str
    elements: frozenset
    
    def __repr__(self):
        return f"OpenSet({self.name})"
    
    def __contains__(self, item):
        return item in self.elements
    
    def __le__(self, other: 'OpenSet') -> bool:
        """Subset relation."""
        return self.elements <= other.elements
    
    def __lt__(self, other: 'OpenSet') -> bool:
        """Strict subset."""
        return self.elements < other.elements


class Topology:
    """A topology on a set of agents."""
    
    def __init__(self, base_set: Set[Any]):
        self.base_set = base_set
        self.open_sets: List[OpenSet] = []
        
        # Always include empty set and whole space
        self.add_open_set(OpenSet("empty", frozenset()))
        self.add_open_set(OpenSet("whole", frozenset(base_set)))
    
    def add_open_set(self, open_set: OpenSet):
        """Add an open set to the topology."""
        if open_set not in self.open_sets:
            self.open_sets.append(open_set)
    
    def is_open(self, open_set: OpenSet) -> bool:
        """Check if a set is open."""
        return open_set in self.open_sets
    
    def intersection(self, u: OpenSet, v: OpenSet) -> OpenSet:
        """Intersection of two open sets is open."""
        intersected = u.elements & v.elements
        name = f"{u.name}∩{v.name}"
        result = OpenSet(name, intersected)
        self.add_open_set(result)
        return result
    
    def union(self, u: OpenSet, v: OpenSet) -> OpenSet:
        """Union of two open sets is open."""
        united = u.elements | v.elements
        name = f"{u.name}∪{v.name}"
        result = OpenSet(name, united)
        self.add_open_set(result)
        return result


# =============================================================================
# Presheaf: Local data assignment
# =============================================================================

class Presheaf:
    """
    A presheaf assigns data to each open set with restriction maps.
    
    F(U) = data on open set U
    ρ_{UV}: F(U) → F(V) for V ⊆ U (restriction)
    """
    
    def __init__(self, topology: Topology):
        self.topology = topology
        self.sections: Dict[OpenSet, Any] = {}
        self.restrictions: Dict[Tuple[OpenSet, OpenSet], Callable] = {}
    
    def assign_section(self, open_set: OpenSet, section: Any):
        """Assign a section (local data) to an open set."""
        self.sections[open_set] = section
    
    def get_section(self, open_set: OpenSet) -> Any:
        """Get the section on an open set."""
        if open_set not in self.sections:
            raise KeyError(f"No section assigned to {open_set}")
        return self.sections[open_set]
    
    def define_restriction(
        self,
        larger: OpenSet,
        smaller: OpenSet,
        restriction_map: Callable[[Any], Any]
    ):
        """
        Define restriction map ρ: F(larger) → F(smaller).
        
        For V ⊆ U, ρ_{UV} takes data on U and restricts to V.
        """
        if not smaller <= larger:
            raise ValueError(f"{smaller} is not a subset of {larger}")
        
        self.restrictions[(larger, smaller)] = restriction_map
    
    def restrict(self, larger: OpenSet, smaller: OpenSet) -> Any:
        """Apply restriction map to get data on smaller set."""
        if (larger, smaller) not in self.restrictions:
            raise KeyError(f"No restriction map defined for {larger} → {smaller}")
        
        section = self.get_section(larger)
        return self.restrictions[(larger, smaller)](section)


# =============================================================================
# Sheaf: Presheaf with gluing axiom
# =============================================================================

class Sheaf(Presheaf):
    """
    A sheaf is a presheaf satisfying the gluing axiom.
    
    Gluing axiom: If {U_i} is an open cover of U, and sections s_i ∈ F(U_i)
    agree on overlaps (ρ_{U_i, U_i∩U_j}(s_i) = ρ_{U_j, U_i∩U_j}(s_j)),
    then there exists a unique section s ∈ F(U) that restricts to each s_i.
    """
    
    def check_compatibility(
        self,
        sections: Dict[OpenSet, Any],
        topology: Topology
    ) -> bool:
        """
        Check if sections are compatible on overlaps.
        
        For all pairs (U_i, U_j), check:
        ρ_{U_i, U_i∩U_j}(s_i) = ρ_{U_j, U_i∩U_j}(s_j)
        """
        open_sets = list(sections.keys())
        
        for i, u in enumerate(open_sets):
            for v in open_sets[i+1:]:
                # Compute intersection
                intersection = topology.intersection(u, v)
                
                if len(intersection.elements) == 0:
                    continue  # Empty intersection, trivially compatible
                
                # Restrict both sections to intersection
                try:
                    restricted_u = self.restrict(u, intersection)
                    restricted_v = self.restrict(v, intersection)
                    
                    if restricted_u != restricted_v:
                        return False
                except KeyError:
                    # No restriction map defined
                    return False
        
        return True
    
    def glue_sections(
        self,
        sections: Dict[OpenSet, Any],
        target: OpenSet
    ) -> Any:
        """
        Glue compatible sections into a global section.
        
        This is the sheaf condition: compatible local data → unique global data.
        """
        if not self.check_compatibility(sections, self.topology):
            raise ValueError("Sections are not compatible on overlaps")
        
        # For simplicity, we use a tuple of all sections
        # In practice, this would be domain-specific
        glued = tuple(sections[u] for u in sorted(sections.keys(), key=str))
        
        self.assign_section(target, glued)
        return glued


# =============================================================================
# Sheaf Cohomology: Measuring obstructions
# =============================================================================

@dataclass
class CechCocycle:
    """A Čech 1-cocycle: assignment to pairwise intersections."""
    intersections: Dict[Tuple[OpenSet, OpenSet], Any]
    
    def is_cocycle(self, sheaf: Sheaf, topology: Topology) -> bool:
        """
        Check cocycle condition: δφ = 0 on triple intersections.
        
        For triple (U, V, W):
        φ_{UV}|_{U∩V∩W} - φ_{UW}|_{U∩V∩W} + φ_{VW}|_{U∩V∩W} = 0
        """
        # Simplified: just check that values are consistent
        # Full implementation would compute Čech coboundary
        return True


@dataclass
class CohomologyResult:
    """Result of cohomology computation."""
    H0: int  # Global sections (connected components)
    H1: int  # Obstructions to gluing (holes / inconsistencies)
    H2: int  # Higher obstructions
    
    def __repr__(self):
        return f"Cohomology(H0={self.H0}, H1={self.H1}, H2={self.H2})"


def compute_cech_cohomology(sheaf: Sheaf, cover: List[OpenSet]) -> CohomologyResult:
    """
    Compute Čech cohomology for a sheaf over an open cover.
    
    H0 = global sections (consensus)
    H1 = obstructions to gluing (inconsistencies)
    H2 = higher-order obstructions
    """
    # H0: Count compatible global sections
    # Simplified: assume 1 if all sections compatible
    H0 = 1 if sheaf.check_compatibility(
        {u: sheaf.get_section(u) for u in cover if u in sheaf.sections},
        sheaf.topology
    ) else 0
    
    # H1: Count pairwise incompatibilities
    H1 = 0
    for i, u in enumerate(cover):
        for v in cover[i+1:]:
            intersection = sheaf.topology.intersection(u, v)
            if len(intersection.elements) > 0:
                try:
                    restricted_u = sheaf.restrict(u, intersection)
                    restricted_v = sheaf.restrict(v, intersection)
                    if restricted_u != restricted_v:
                        H1 += 1
                except KeyError:
                    H1 += 1
    
    # H2: Simplified (would need triple intersections)
    H2 = 0
    
    return CohomologyResult(H0=H0, H1=H1, H2=H2)


# =============================================================================
# Agent Sheaf: Concrete application
# =============================================================================

class AgentSheafSystem:
    """A sheaf-theoretic model of distributed agent knowledge."""
    
    def __init__(self, agents: Set[str]):
        self.agents = agents
        self.topology = Topology(agents)
        self.sheaf = Sheaf(self.topology)
    
    def add_agent_neighborhood(self, name: str, agent_subset: Set[str]):
        """Add an agent neighborhood (open set)."""
        open_set = OpenSet(name, frozenset(agent_subset))
        self.topology.add_open_set(open_set)
        return open_set
    
    def agent_observes(self, neighborhood: OpenSet, observation: Any):
        """An agent (or group) makes an observation."""
        self.sheaf.assign_section(neighborhood, observation)
    
    def share_information(self, larger: OpenSet, smaller: OpenSet):
        """Define how information flows from larger to smaller neighborhood."""
        # Default restriction: identity (same observation)
        self.sheaf.define_restriction(larger, smaller, lambda x: x)
    
    def check_consensus(self, neighborhoods: List[OpenSet]) -> bool:
        """Check if all neighborhoods have compatible observations."""
        sections = {u: self.sheaf.get_section(u) for u in neighborhoods}
        return self.sheaf.check_compatibility(sections, self.topology)
    
    def measure_inconsistency(self, neighborhoods: List[OpenSet]) -> CohomologyResult:
        """Measure how inconsistent the distributed knowledge is."""
        return compute_cech_cohomology(self.sheaf, neighborhoods)
    
    def achieve_consensus(self, neighborhoods: List[OpenSet]) -> Any:
        """
        Attempt to glue local observations into global consensus.
        
        Returns the glued section if compatible, raises ValueError otherwise.
        """
        sections = {u: self.sheaf.get_section(u) for u in neighborhoods}
        
        # Create union of all neighborhoods
        union = neighborhoods[0]
        for u in neighborhoods[1:]:
            union = self.topology.union(union, u)
        
        return self.sheaf.glue_sections(sections, union)


# =============================================================================
# Demo
# =============================================================================

def main():
    """Demonstrate sheaf theory for distributed agents."""
    print("=" * 70)
    print("Agent Sheaf Theory — Local-to-Global Reasoning")
    print("=" * 70)
    print()
    
    # Create agent network
    agents = {"A", "B", "C", "D"}
    print(f"Agents: {agents}")
    print()
    
    # Create sheaf system
    system = AgentSheafSystem(agents)
    
    # Define neighborhoods (communication ranges)
    U = system.add_agent_neighborhood("U", {"A", "B"})
    V = system.add_agent_neighborhood("V", {"B", "C"})
    W = system.add_agent_neighborhood("W", {"C", "D"})
    
    print("Neighborhoods:")
    print(f"  U = {U.elements}")
    print(f"  V = {V.elements}")
    print(f"  W = {W.elements}")
    print()
    
    # Agents make observations
    system.agent_observes(U, "temperature=20")
    system.agent_observes(V, "temperature=20")
    system.agent_observes(W, "temperature=25")
    
    print("Observations:")
    print(f"  U observes: {system.sheaf.get_section(U)}")
    print(f"  V observes: {system.sheaf.get_section(V)}")
    print(f"  W observes: {system.sheaf.get_section(W)}")
    print()
    
    # Define restriction maps (information sharing)
    UV = system.topology.intersection(U, V)
    VW = system.topology.intersection(V, W)
    
    system.share_information(U, UV)
    system.share_information(V, UV)
    system.share_information(V, VW)
    system.share_information(W, VW)
    
    print(f"Overlap U∩V = {UV.elements}")
    print(f"Overlap V∩W = {VW.elements}")
    print()
    
    # Check consensus
    print("Checking consensus...")
    is_consistent = system.check_consensus([U, V, W])
    print(f"  Consistent? {is_consistent}")
    print()
    
    # Measure inconsistency
    cohomology = system.measure_inconsistency([U, V, W])
    print(f"Cohomology: {cohomology}")
    print(f"  H0 = {cohomology.H0} (global sections)")
    print(f"  H1 = {cohomology.H1} (obstructions to gluing)")
    print(f"  H2 = {cohomology.H2} (higher obstructions)")
    print()
    
    if cohomology.H1 > 0:
        print("⚠ Inconsistency detected!")
        print("  Agents cannot reach consensus with current observations.")
        print("  Need communication or observation revision.")
    else:
        print("✓ Consensus achieved!")
        consensus = system.achieve_consensus([U, V, W])
        print(f"  Global observation: {consensus}")
    
    print()
    print("=" * 70)
    print("Sheaf theory provides:")
    print("  • Formal framework for distributed knowledge")
    print("  • Consistency checking via gluing axiom")
    print("  • Inconsistency measurement via cohomology")
    print("  • Communication topology as topological space")
    print("=" * 70)


if __name__ == "__main__":
    main()
