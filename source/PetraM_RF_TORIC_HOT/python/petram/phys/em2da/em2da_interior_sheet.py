"""Generic physical interior electric-current sheet for EM2Da."""

from __future__ import annotations

import numpy as np

from petram.mfem_config import use_parallel
from petram.phys.em2da.em2da_base import EM2Da_Bdry
from petram.phys.vtable import Vtable

if use_parallel:
    import mfem.par as mfem
else:
    import mfem.ser as mfem


class _InteriorSheetPoloidal(mfem.VectorPyCoefficient):
    def __init__(self, source, omega: float, real: bool):
        mfem.VectorPyCoefficient.__init__(self, 2)
        self.source = source
        self.omega = float(omega)
        self.real = bool(real)

    def EvalValue(self, point):
        point = np.asarray(point, dtype=float)
        theta = self.source.theta_from_rz(point[:2])
        basis = self.source.local_basis(theta)
        value = self.source.reduced_weak_source(
            theta, point[0], self.omega, local_basis=basis
        )[0]
        return np.asarray(
            value.real if self.real else value.imag, dtype=float
        )


class _InteriorSheetToroidal(mfem.PyCoefficient):
    def __init__(self, source, omega: float, real: bool):
        mfem.PyCoefficient.__init__(self)
        self.source = source
        self.omega = float(omega)
        self.real = bool(real)

    def EvalValue(self, point):
        point = np.asarray(point, dtype=float)
        theta = self.source.theta_from_rz(point[:2])
        basis = self.source.local_basis(theta)
        value = self.source.reduced_weak_source(
            theta, point[0], self.omega, local_basis=basis
        )[1]
        return float(value.real if self.real else value.imag)


class EM2Da_InteriorSheetCurrent(EM2Da_Bdry):
    """Assemble a physical delta-sheet current on one internal trace."""

    is_essential = False
    vt = Vtable(())

    def __init__(self, **kwargs):
        super(EM2Da_InteriorSheetCurrent, self).__init__(**kwargs)
        self._interior_sheet_source = None

    def set_interior_sheet_source(self, source):
        required = (
            "theta_from_rz",
            "local_basis",
            "reduced_weak_source",
        )
        if not all(callable(getattr(source, name, None)) for name in required):
            raise TypeError("source is not a compatible interior-sheet provider")
        if getattr(source, "antenna_rz_nodes", None) is None:
            raise ValueError("interior-sheet provider has no physical trace")
        self._interior_sheet_source = source

    def has_lf_contribution(self, kfes=0):
        return int(kfes) in (0, 1)

    def add_lf_contribution(self, engine, b, real=True, kfes=0):
        kfes = int(kfes)
        if kfes not in (0, 1):
            return
        source = self._interior_sheet_source
        if source is None:
            raise RuntimeError("interior-sheet source has not been configured")
        _, omega = self.get_root_phys().get_freq_omega()
        if kfes == 0:
            coefficient = _InteriorSheetPoloidal(source, omega, real)
            name = "interior_sheet_poloidal"
            integrator = mfem.VectorFEDomainLFIntegrator
        else:
            coefficient = _InteriorSheetToroidal(source, omega, real)
            name = "interior_sheet_toroidal"
            integrator = mfem.DomainLFIntegrator
        self.add_integrator(
            engine,
            name,
            coefficient,
            b.AddBoundaryIntegrator,
            integrator,
        )


def bdry_constraints():
    return [EM2Da_InteriorSheetCurrent]


__all__ = ["EM2Da_InteriorSheetCurrent"]
