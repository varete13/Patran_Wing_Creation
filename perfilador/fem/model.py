"""Neutral finite-element model: nodes, elements, materials and properties.

The :class:`FEModel` is solver-agnostic.  Builders (``fem.builder``) create it
from a :class:`~perfilador.wing.Wing`; writers (``exporters.bdf``…) only
serialise it.  Every node and element carries semantic ``tags`` so results,
loads or property changes can be mapped back to the structure::

    model.select(component="skin", bay=0)          # skin panels of bay 0
    model.select(component="rib", rib=3, section="Box")
    model.select(component="skin", bay={"max": 2}, section=["LE", "Box"])

Selector values: scalar (equality), list (any of), ``{"min", "max"}``
(inclusive range) or a callable (see :func:`perfilador.zones.match_value`).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterator

import numpy as np

from ..zones import match_tags, match_value


@dataclass
class Node:
    id: int
    xyz: np.ndarray
    tags: dict[str, Any] = field(default_factory=dict)


@dataclass
class Element:
    """A finite element.

    ``type`` is the Nastran-style card name (``"CQUAD4"``, ``"CBAR"``).
    ``orientation`` is the bar orientation vector (CBAR only).
    """

    id: int
    type: str
    pid: int
    nodes: tuple[int, ...]
    tags: dict[str, Any] = field(default_factory=dict)
    orientation: tuple[float, float, float] | None = None


@dataclass
class Material:
    """Isotropic material (MAT1).  ``G=None`` lets the solver derive it."""

    mid: int
    E: float
    nu: float
    rho: float
    G: float | None = None
    name: str = ""


@dataclass
class ShellProperty:
    """Shell property (PSHELL) — membrane, bending and shear use ``mid``."""

    pid: int
    mid: int
    t: float
    name: str = ""


@dataclass
class BarProperty:
    """Bar property (PBAR)."""

    pid: int
    mid: int
    A: float
    I1: float
    I2: float
    J: float
    name: str = ""


Property = ShellProperty | BarProperty


@dataclass
class FEModel:
    """Container of a complete FE model, keyed by ID."""

    nodes: dict[int, Node] = field(default_factory=dict)
    elements: dict[int, Element] = field(default_factory=dict)
    materials: dict[int, Material] = field(default_factory=dict)
    properties: dict[int, Property] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    @staticmethod
    def _match(tags: dict, criteria: dict) -> bool:
        return match_tags(tags, criteria)

    def select(self, **criteria) -> list[Element]:
        """Elements whose tags match every ``key=value`` in *criteria*
        (``type`` and ``pid`` are matched against the element fields)."""
        out = []
        for e in self.elements.values():
            if "type" in criteria and not match_value(e.type, criteria["type"]):
                continue
            if "pid" in criteria and not match_value(e.pid, criteria["pid"]):
                continue
            tag_criteria = {k: v for k, v in criteria.items() if k not in ("type", "pid")}
            if self._match(e.tags, tag_criteria):
                out.append(e)
        return out

    def select_nodes(self, **criteria) -> list[Node]:
        """Nodes whose tags match every ``key=value`` in *criteria*."""
        return [n for n in self.nodes.values() if self._match(n.tags, criteria)]

    def element_counts(self) -> dict[str, int]:
        """Number of elements per ``"<type>:<component>"``."""
        return dict(Counter(
            f"{e.type}:{e.tags.get('component')}" for e in self.elements.values()
        ))

    def iter_nodes(self) -> Iterator[Node]:
        """Nodes sorted by ID."""
        return (self.nodes[k] for k in sorted(self.nodes))

    def iter_elements(self) -> Iterator[Element]:
        """Elements sorted by ID."""
        return (self.elements[k] for k in sorted(self.elements))

    def validate(self) -> None:
        """Check referential integrity; raises ``ValueError`` on problems."""
        missing = {
            nid for e in self.elements.values() for nid in e.nodes
            if nid not in self.nodes
        }
        if missing:
            raise ValueError(f"Elements reference undefined nodes: {sorted(missing)[:10]}")
        bad_pid = {e.pid for e in self.elements.values()} - set(self.properties)
        if bad_pid:
            raise ValueError(f"Elements reference undefined properties: {sorted(bad_pid)}")
        bad_mid = {p.mid for p in self.properties.values()} - set(self.materials)
        if bad_mid:
            raise ValueError(f"Properties reference undefined materials: {sorted(bad_mid)}")
