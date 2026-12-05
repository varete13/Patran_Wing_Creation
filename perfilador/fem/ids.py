"""Collision-free ID assignment for FE models.

Entities are first created with *provisional* handles; once the whole model
exists, :class:`IDAllocator` numbers each group in a contiguous block that
starts at the next "round" boundary above the previous block, so ranges can
never overlap whatever the model size::

    outer profile nodes : fixed IDs from IDScheme (shared with the SES file)
    rib inner nodes     : next_block(max outer)  e.g. 200 001…
    spanwise nodes      : next_block(max inner)  e.g. 300 001…
"""
from __future__ import annotations

import math


def next_block(max_id: int, minimum: int = 0) -> int:
    """First ID of the block after *max_id*.

    The block boundary is the next multiple of ``10**floor(log10(max_id))``
    strictly above *max_id* (110 048 → 200 001, 11 040 → 20 001,
    999 → 1 001).  The result is never below ``minimum + 1``.
    """
    if max_id < 1:
        return max(1, minimum + 1)
    step = 10 ** int(math.floor(math.log10(max_id)))
    start = (max_id // step + 1) * step + 1
    return max(start, minimum + 1)


class IDAllocator:
    """Assign contiguous ID blocks to ordered groups of entities.

    Parameters
    ----------
    reserved_max : int
        Highest ID already in use (e.g. fixed node IDs); the first block
        starts above it.
    minimum : int
        Lower bound for the first block (e.g. ``10_000`` → first ID 10 001).
    """

    def __init__(self, reserved_max: int = 0, minimum: int = 0) -> None:
        self._max = reserved_max
        self._minimum = minimum

    def block(self, count: int) -> range:
        """Reserve *count* consecutive IDs in a new block and return them."""
        start = next_block(self._max, self._minimum)
        ids = range(start, start + count)
        if count:
            self._max = ids[-1]
        else:
            self._max = max(self._max, start - 1)
        return ids
