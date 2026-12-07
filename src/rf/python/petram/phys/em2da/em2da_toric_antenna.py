"""Audited TORIC interior current-sheet source for Petra-M EM2Da.

The fixed-``n_phi`` EM2Da electric unknowns are

``Et = (E_R, E_Z)`` in H(curl), and ``rEf = R E_phi`` in H1.

For the ``exp(-i*omega*t)`` convention, an impressed interior electric
current sheet contributes ``+i*omega*J_s``.  After the toroidal coordinate is
integrated analytically, the two boundary linear-form coefficients are

``+i*omega*R*(J_R,J_Z)`` for ``Et`` and ``+i*omega*J_phi`` for ``rEf``.

This class intentionally does not inherit the sign convention of
``EM2Da_SurfJ``.  That legacy node describes an exterior ``n x H`` boundary
load, while this node represents a delta sheet inside the computational
domain.  An internal mesh trace must carry its boundary attribute exactly
once; duplicating the trace would duplicate the impressed current.
"""

from __future__ import annotations

import numpy as np

from petram.mfem_config import use_parallel
from petram.phys.em2da.em2da_base import EM2Da_Bdry
from petram.phys.vtable import Vtable

import petram.debug as debug


dprint1, dprint2, dprint3 = debug.init_dprints("EM2Da_ToricAntenna")

if use_parallel:
    import mfem.par as mfem
else:
    import mfem.ser as mfem


class _ToricAntennaPoloidal(mfem.VectorPyCoefficient):
    def __init__(
        self,
        source,
        omega: float,
        real: bool,
        jacobian_scale=None,
        light_speed=2.9979e8,
    ):
        mfem.VectorPyCoefficient.__init__(self, 2)
        self.source = source
        self.omega = float(omega)
        self.real = bool(real)
        self.jacobian_scale = jacobian_scale
        self.light_speed = float(light_speed)

    def EvalValue(self, point):
        point = np.asarray(point, dtype=float)
        theta = (
            self.source.theta_from_rz(point[:2])
            if self.jacobian_scale is None
            else self.source.theta_from_polygon_rz(point[:2])
        )
        basis = self.source.local_basis(theta)
        if self.jacobian_scale is None:
            value = self.source.reduced_weak_source(
                theta, point[0], self.omega, local_basis=basis
            )[0]
        else:
            value = self.source.reduced_toric_weak_source(
                theta,
                point[0],
                self.omega,
                self.jacobian_scale,
                local_basis=basis,
                light_speed_m_s=self.light_speed,
            )[0]
        return np.asarray(value.real if self.real else value.imag, dtype=float)


class _ToricAntennaToroidal(mfem.PyCoefficient):
    def __init__(
        self,
        source,
        omega: float,
        real: bool,
        jacobian_scale=None,
        light_speed=2.9979e8,
    ):
        mfem.PyCoefficient.__init__(self)
        self.source = source
        self.omega = float(omega)
        self.real = bool(real)
        self.jacobian_scale = jacobian_scale
        self.light_speed = float(light_speed)

    def EvalValue(self, point):
        point = np.asarray(point, dtype=float)
        theta = (
            self.source.theta_from_rz(point[:2])
            if self.jacobian_scale is None
            else self.source.theta_from_polygon_rz(point[:2])
        )
        basis = self.source.local_basis(theta)
        if self.jacobian_scale is None:
            value = self.source.reduced_weak_source(
                theta, point[0], self.omega, local_basis=basis
            )[1]
        else:
            value = self.source.reduced_toric_weak_source(
                theta,
                point[0],
                self.omega,
                self.jacobian_scale,
                local_basis=basis,
                light_speed_m_s=self.light_speed,
            )[1]
        return float(value.real if self.real else value.imag)


def bdry_constraints():
    return [EM2Da_ToricAntenna]


class EM2Da_ToricAntenna(EM2Da_Bdry):
    """Interior TORIC antenna sheet, assembled into both EM2Da E spaces."""

    is_essential = False
    vt = Vtable(())

    def __init__(self, **kwargs):
        super(EM2Da_ToricAntenna, self).__init__(**kwargs)
        self._toric_antenna_source = None
        self._toric_operator_jacobian_scale = None
        self._toric_light_speed_m_s = 2.9979e8

    def set_toric_antenna_source(
        self,
        source,
        *,
        operator_jacobian_scale=None,
        light_speed_m_s=2.9979e8,
    ):
        """Attach an immutable :class:`ToricAntennaSource` instance."""

        required = (
            "theta_from_rz",
            "local_basis",
            "reduced_weak_source",
        )
        if not all(callable(getattr(source, name, None)) for name in required):
            raise TypeError("source is not a compatible TORIC antenna provider")
        if getattr(source, "antenna_rz_nodes", None) is None:
            raise ValueError("TORIC antenna provider has no physical trace")
        self._toric_antenna_source = source
        if operator_jacobian_scale is None:
            self._toric_operator_jacobian_scale = None
        else:
            scale = float(operator_jacobian_scale)
            if not np.isfinite(scale) or scale <= 0.0:
                raise ValueError("operator_jacobian_scale must be positive")
            if not callable(
                getattr(source, "reduced_toric_weak_source", None)
            ):
                raise TypeError("source has no strict TORIC weak-source map")
            if not callable(
                getattr(source, "theta_from_polygon_rz", None)
            ):
                raise TypeError("source has no strict polygon theta inverse")
            self._toric_operator_jacobian_scale = scale
        light_speed = float(light_speed_m_s)
        if not np.isfinite(light_speed) or light_speed <= 0.0:
            raise ValueError("light_speed_m_s must be positive")
        self._toric_light_speed_m_s = light_speed

    def has_lf_contribution(self, kfes=0):
        return int(kfes) in (0, 1)

    def add_lf_contribution(self, engine, b, real=True, kfes=0):
        kfes = int(kfes)
        if kfes not in (0, 1):
            return
        source = self._toric_antenna_source
        if source is None:
            raise RuntimeError("TORIC antenna source has not been configured")
        _, omega = self.get_root_phys().get_freq_omega()
        if kfes == 0:
            coefficient = _ToricAntennaPoloidal(
                source,
                omega,
                real,
                self._toric_operator_jacobian_scale,
                self._toric_light_speed_m_s,
            )
            name = "toric_antenna_poloidal"
            integrator = mfem.VectorFEDomainLFIntegrator
        else:
            coefficient = _ToricAntennaToroidal(
                source,
                omega,
                real,
                self._toric_operator_jacobian_scale,
                self._toric_light_speed_m_s,
            )
            name = "toric_antenna_toroidal"
            integrator = mfem.DomainLFIntegrator
        dprint1(
            "Add TORIC interior-sheet LF contribution "
            f"({'real' if real else 'imag'}, kfes={kfes}, bdr={self._sel_index})"
        )
        self.add_integrator(
            engine,
            name,
            coefficient,
            b.AddBoundaryIntegrator,
            integrator,
        )


__all__ = ["EM2Da_ToricAntenna"]
