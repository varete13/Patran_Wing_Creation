"""Property zones: sub-groups of a structural component with their own
properties.

A :class:`PropertyZone` selects part of one main group (``rib``, ``spar``,
``skin`` or ``stringer``) through the same semantic tags the FE model uses
and overrides some of that group's properties::

    PropertyZone("skin_root", "skin", where={"bay": {"max": 2}}, t=0.005)
    PropertyZone("box_ribs", "rib", where={"section": "Box"}, t=0.004, E=72e9)
    PropertyZone("str_top", "stringer", where={"stringer": [0, 1]}, A=2e-4)
    PropertyZone("skin_inboard", "skin", where={"y": {"max": 3.0}}, t=0.006)

Selectors (``where``)
---------------------
Each key is a tag; the value can be

* a scalar → equality (``"section": "Box"``);
* a list → any of (``"bay": [0, 1, 2]``);
* ``{"min": a, "max": b}`` → inclusive range (either bound optional).

Allowed tags per component (they all exist in both the SES and the BDF):

=========  ==============================================
rib        ``rib``, ``y``, ``section``, ``sub``
spar       ``bay``, ``y``, ``spar``
skin       ``bay``, ``y``, ``segment``, ``surface``, ``section``
stringer   ``bay``, ``y``, ``stringer``, ``section``
=========  ==============================================

``y`` is the spanwise position in metres: the rib station for ribs and the
**mid-span of the bay** for spars, skin and stringers.  Using the bay
mid-point means contiguous ranges (``{"max": 3}`` / ``{"min": 3}``) split
the wing without gaps or overlaps; a bay belongs to the side its centre
falls on.

Mesh-only tags (``layer``, ``span_div``) are not allowed: they depend on the
meshing options, not on the wing definition.

Overrides
---------
``E``, ``nu``, ``rho`` (material, any component), ``t`` (shells: rib, spar,
skin) and ``A``, ``I1``, ``I2``, ``J`` (stringer bar).  Fields left ``None``
inherit the component's base values.  When several zones match the same
entity, the **last one wins**.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

ZONE_TAGS: dict[str, frozenset[str]] = {
    "rib":      frozenset({"rib", "y", "section", "sub"}),
    "spar":     frozenset({"bay", "y", "spar"}),
    "skin":     frozenset({"bay", "y", "segment", "surface", "section"}),
    "stringer": frozenset({"bay", "y", "stringer", "section"}),
}
_MATERIAL_FIELDS = ("E", "nu", "rho")
_SHELL_FIELDS = ("t",)
_BAR_FIELDS = ("A", "I1", "I2", "J")


def match_value(value: Any, criterion: Any) -> bool:
    """Whether a tag *value* satisfies one selector *criterion*."""
    if callable(criterion):
        return bool(criterion(value))
    if isinstance(criterion, dict):
        if value is None:
            return False
        lo, hi = criterion.get("min"), criterion.get("max")
        return (lo is None or value >= lo) and (hi is None or value <= hi)
    if isinstance(criterion, (list, tuple, set, frozenset)):
        return value in criterion
    return value == criterion


def match_tags(tags: dict, criteria: dict) -> bool:
    """Whether *tags* satisfy every ``key: criterion`` in *criteria*."""
    return all(match_value(tags.get(k), c) for k, c in criteria.items())


@dataclass
class PropertyZone:
    """Sub-group of a component with overridden properties."""

    name: str
    component: str
    where: dict[str, Any] = field(default_factory=dict)
    E: float | None = None
    nu: float | None = None
    rho: float | None = None
    t: float | None = None
    A: float | None = None
    I1: float | None = None
    I2: float | None = None
    J: float | None = None

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise ValueError("PropertyZone needs a non-empty name")
        if self.component not in ZONE_TAGS:
            raise ValueError(
                f"zone {self.name!r}: component must be one of "
                f"{sorted(ZONE_TAGS)}, got {self.component!r}"
            )
        bad = set(self.where) - ZONE_TAGS[self.component]
        if bad:
            raise ValueError(
                f"zone {self.name!r}: tags {sorted(bad)} not allowed for "
                f"{self.component!r} (allowed: {sorted(ZONE_TAGS[self.component])})"
            )
        for k, c in self.where.items():
            if isinstance(c, dict) and (not c or set(c) - {"min", "max"}):
                raise ValueError(
                    f"zone {self.name!r}: range selector for {k!r} must use "
                    f"'min' and/or 'max', got {c!r}"
                )
        allowed = _MATERIAL_FIELDS + (
            _BAR_FIELDS if self.component == "stringer" else _SHELL_FIELDS
        )
        for f in _MATERIAL_FIELDS + _SHELL_FIELDS + _BAR_FIELDS:
            v = getattr(self, f)
            if v is None:
                continue
            if f not in allowed:
                raise ValueError(
                    f"zone {self.name!r}: {f!r} cannot be set on a "
                    f"{self.component!r} zone (allowed: {list(allowed)})"
                )
            v = float(v)
            if v <= 0 and f != "nu":
                raise ValueError(f"zone {self.name!r}: {f} must be > 0, got {v}")
            setattr(self, f, v)
        if not self.overrides():
            raise ValueError(f"zone {self.name!r} does not override any property")

    def overrides(self) -> dict[str, float]:
        """The property fields this zone sets."""
        return {
            f: getattr(self, f)
            for f in _MATERIAL_FIELDS + _SHELL_FIELDS + _BAR_FIELDS
            if getattr(self, f) is not None
        }

    @property
    def overrides_material(self) -> bool:
        return any(getattr(self, f) is not None for f in _MATERIAL_FIELDS)

    def matches(self, tags: dict) -> bool:
        """Whether an entity with *tags* (including ``component``) is in the zone."""
        return tags.get("component") == self.component and match_tags(tags, self.where)

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None and v != {}}

    @classmethod
    def from_dict(cls, d: dict) -> "PropertyZone":
        return cls(**d)


def resolve_zone(zones: list[PropertyZone], tags: dict) -> PropertyZone | None:
    """The zone that applies to an entity: the last matching one."""
    hit = None
    for z in zones:
        if z.matches(tags):
            hit = z
    return hit


def check_zone_names(zones: list[PropertyZone]) -> None:
    names = [z.name for z in zones]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError(f"Duplicate property zone names: {dup}")
