"""Shared pytest fixtures for the Patran Wing Creation test suite."""
from __future__ import annotations

import numpy as np
import pytest

# pyNastran 1.4.x still calls ``numpy.in1d``, removed in NumPy 2.4.
# Alias it before any test module imports pyNastran.
if not hasattr(np, "in1d"):
    np.in1d = np.isin

from perfilador import FEAProperties, Wing


@pytest.fixture(scope="session")
def fea() -> FEAProperties:
    """Default FEAProperties with reasonable aluminium values."""
    return FEAProperties()


@pytest.fixture(scope="session")
def wing_solid() -> Wing:
    """Solid (no cavity) wing — wing_const entry in wing_demos.json."""
    return Wing.from_demos("wing_const")


@pytest.fixture(scope="session")
def wing_hollow() -> Wing:
    """Hollow (uniform wall thickness) wing — wing_hollow entry in wing_demos.json."""
    return Wing.from_demos("wing_hollow")


@pytest.fixture(scope="session")
def wing_combined() -> Wing:
    """Hollow wing with variable airfoil + variable wall — wing_combined entry in wing_demos.json."""
    return Wing.from_demos("wing_combined")
