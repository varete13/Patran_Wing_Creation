"""Run a Nastran-family solver and read its OP2 results.

The runner is deliberately thin: it calls the executable on the deck in the
deck's folder and fails loudly on fatal messages.  Supported solvers only
differ in the command line; the deck is the same.

The results reader uses pyNastran (``pip install pyNastran``) and maps the
OP2 tables back to the FE model, so they can be post-processed by tag
(``component``, ``bay``, ``zone``…).
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SOLVER_ENV = {"mystran": "MYSTRAN_EXE", "nastran": "NASTRAN_EXE"}


def find_solver(solver: str = "mystran") -> str | None:
    """Executable of *solver*: env var (``MYSTRAN_EXE`` / ``NASTRAN_EXE``)
    first, then the ``PATH``."""
    env = os.environ.get(SOLVER_ENV.get(solver, ""), "")
    if env and Path(env).is_file():
        return env
    return shutil.which(solver)


def run_solver(deck: str | Path, solver: str = "mystran", exe: str | None = None,
               timeout: float = 3600.0) -> Path:
    """Run *deck* and return the path of the OP2 file.

    ``solver="mystran"`` runs ``<exe> deck.bdf``; ``solver="nastran"`` runs
    ``<exe> deck.bdf scr=yes batch=no`` (MSC / Simcenter style).
    """
    deck = Path(deck).resolve()
    exe = exe or find_solver(solver)
    if not exe:
        raise FileNotFoundError(
            f"{solver} executable not found: set {SOLVER_ENV.get(solver)} or add it to PATH"
        )
    cmd = [exe, deck.name] if solver == "mystran" else [exe, deck.name, "scr=yes", "batch=no"]
    proc = subprocess.run(cmd, cwd=deck.parent, capture_output=True, text=True, timeout=timeout)
    f06 = _find_output(deck, ".f06")
    text = f06.read_text(errors="replace") if f06 else ""
    err = _find_output(deck, ".err")
    if err:
        text += err.read_text(errors="replace")
    fatal = re.findall(r"^.*\*?FATAL.*$", text, flags=re.MULTILINE | re.IGNORECASE)
    if proc.returncode != 0 or fatal:
        raise RuntimeError(
            f"{solver} failed (rc={proc.returncode}):\n" + "\n".join(fatal[:10])
            + "\n" + proc.stdout[-2000:]
        )
    op2 = _find_output(deck, ".op2")
    if op2 is None:
        raise RuntimeError(f"{solver} produced no OP2 file (is PARAM,POST,-1 set?)")
    return op2


def _find_output(deck: Path, ext: str) -> Path | None:
    for cand in deck.parent.iterdir():
        if cand.stem.lower() == deck.stem.lower() and cand.suffix.lower() == ext:
            return cand
    return None


@dataclass
class StaticResults:
    """Results of one subcase, keyed by the FE model IDs."""

    subcase: int
    displacements: dict[int, np.ndarray] = field(default_factory=dict)  # nid → (6,)
    shell_von_mises: dict[int, float] = field(default_factory=dict)      # eid → max |vm| of both fibres
    bar_axial: dict[int, float] = field(default_factory=dict)            # eid → axial stress
    spc_forces: dict[int, np.ndarray] = field(default_factory=dict)      # nid → (6,)

    def reaction_total(self) -> np.ndarray:
        return sum(self.spc_forces.values(), np.zeros(6))


def read_static_results(op2_path: str | Path) -> dict[int, StaticResults]:
    """Read displacements, shell von Mises, bar axial stress and SPC forces."""
    if not hasattr(np, "in1d"):  # pyNastran 1.4 on NumPy >= 2.4
        np.in1d = np.isin
    from pyNastran.op2.op2 import read_op2

    op2 = read_op2(str(op2_path), debug=None, mode="nx", build_dataframe=False)
    out: dict[int, StaticResults] = {}

    def res(sc: int) -> StaticResults:
        return out.setdefault(sc, StaticResults(sc))

    for sc, tab in op2.displacements.items():
        r = res(sc)
        for nid, row in zip(tab.node_gridtype[:, 0], tab.data[0]):
            r.displacements[int(nid)] = np.array(row, dtype=float)
    for sc, tab in op2.spc_forces.items():
        r = res(sc)
        for nid, row in zip(tab.node_gridtype[:, 0], tab.data[0]):
            r.spc_forces[int(nid)] = np.array(row, dtype=float)
    stress = op2.op2_results.stress
    for sc, tab in stress.cquad4_stress.items():
        r = res(sc)
        ivm = tab.get_headers().index("von_mises")
        for (eid, _), row in zip(tab.element_node, tab.data[0]):
            eid = int(eid)
            r.shell_von_mises[eid] = max(r.shell_von_mises.get(eid, 0.0), float(abs(row[ivm])))
    for sc, tab in stress.cbar_stress.items():
        r = res(sc)
        heads = tab.get_headers()
        iax = heads.index("axial")
        for eid, row in zip(tab.element, tab.data[0]):
            r.bar_axial[int(eid)] = float(row[iax])
    return out
