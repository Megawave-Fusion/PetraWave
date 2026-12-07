"""Geometry adapter for the axisymmetric magnetic-mirror reduction.

Petra-M's EM2Da field is represented on an R-Z mesh, with physical vector
components ordered as ``(R, phi, Z)``.  TORIC's local response uses
``(e_1,e_2,b)``.  For a mirror reduction we choose ``e_1`` along the
projection of ``grad(psi)`` perpendicular to B, ``e_2=b x e_1``, and ``e_3=b``.
The adapter keeps the R-Z derivative as a two-component object; it does not
invent a missing poloidal/toroidal spectral derivative.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .toric_hot import local_field_aligned_basis
from .toric_copflr_weak_form import make_toric_copflr_weak_form
from .toric_rotdiv import ToricRotDivMetric, toric_ctjflr


@dataclass(frozen=True)
class MirrorLocalGeometry:
    """Pointwise geometry consumed by the reduced FLR weak form."""

    B: np.ndarray
    grad_psi_rz: np.ndarray
    Q: np.ndarray


@dataclass(frozen=True)
class MirrorToricFLRPoint:
    """One mirror point with the complete native TORIC FLR data contract.

    ``metric`` contains the flux-coordinate derivatives required by
    ``t4_rotdiv``.  ``B`` and ``grad_psi_rz`` are retained for the Petra-M
    R-Z basis.  The class deliberately does not reconstruct TORIC metric
    derivatives from B alone: a magnetic field vector is insufficient to
    determine the flux-coordinate Jacobian and its derivatives.
    """

    metric: ToricRotDivMetric
    B: np.ndarray
    grad_psi_rz: np.ndarray
    Q: np.ndarray
    rho: complex
    lambda_i: complex

    @property
    def raw_ctjflr(self) -> np.ndarray:
        """Return raw ``(plus/minus, function/m/dpsi)`` coefficients."""

        return toric_ctjflr(self.metric)

    def native_copflr(self, m_test: float = 0.0, m_trial: float = 0.0, *, celdbw=0.0j):
        """Build the exact native ``copflr`` weak block at this point."""

        raw = self.raw_ctjflr
        return make_toric_copflr_weak_form(
            raw[0],
            raw[1],
            self.lambda_i + celdbw,
            self.rho + celdbw,
            self.metric_trjac,
            m_test,
            m_trial,
        )

    @property
    def metric_trjac(self) -> float:
        return float(self.metric.trjac)


def make_mirror_toric_flr_point(
    metric: ToricRotDivMetric,
    B_rz: np.ndarray,
    grad_psi_rz: np.ndarray,
    rho: complex,
    lambda_i: complex,
    *,
    reference_direction: np.ndarray | None = None,
) -> MirrorToricFLRPoint:
    """Create the explicit metric-to-R-Z bridge for one mirror point.

    The required metric record is intentionally explicit and can be filled
    from an equilibrium interpolation table.  This prevents the common but
    incorrect shortcut of deriving ``t4_rotdiv``'s second derivatives from a
    local B vector only.
    """

    if not isinstance(metric, ToricRotDivMetric):
        raise TypeError("metric must be a ToricRotDivMetric")
    if metric.trjac <= 0.0:
        raise ValueError("metric.trjac must be positive")
    geometry = make_mirror_local_geometry(
        B_rz,
        grad_psi_rz,
        reference_direction=reference_direction,
    )
    return MirrorToricFLRPoint(
        metric=metric,
        B=geometry.B,
        grad_psi_rz=geometry.grad_psi_rz,
        Q=geometry.Q,
        rho=complex(rho),
        lambda_i=complex(lambda_i),
    )


def validate_postmapped_ctjflr(ctj_plus: np.ndarray, ctj_minus: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate the separate post-geometry operators used by MFEM.

    The native ``MirrorToricFLRPoint.raw_ctjflr`` is ``(2,3)`` and must be
    passed through the caller's field/coordinate map before this function.
    The returned matrices are the ``(local field component, function/m/dpsi)``
    convention consumed by ``make_toric_flr_weak_form``.
    """

    plus = np.asarray(ctj_plus, dtype=np.complex128)
    minus = np.asarray(ctj_minus, dtype=np.complex128)
    if plus.shape != (3, 3) or minus.shape != (3, 3):
        raise ValueError("postmapped ctj_plus and ctj_minus must both be 3x3")
    if not (np.isfinite(plus).all() and np.isfinite(minus).all()):
        raise ValueError("postmapped ctj operators must be finite")
    return plus, minus


def make_mirror_local_geometry(
    B_rz: np.ndarray,
    grad_psi_rz: np.ndarray,
    *,
    reference_direction: np.ndarray | None = None,
) -> MirrorLocalGeometry:
    """Build the field-aligned basis from mirror R-Z data.

    ``B_rz`` is either ``(B_R,B_Z)`` or already ``(B_R,B_phi,B_Z)``.  The
    returned physical ordering is always ``(R,phi,Z)``.  ``grad_psi_rz`` is
    ``(dpsi/dR,dpsi/dZ)``.
    """

    B_rz = np.asarray(B_rz, dtype=float)
    if B_rz.shape == (2,):
        B = np.array([B_rz[0], 0.0, B_rz[1]], dtype=float)
    elif B_rz.shape == (3,):
        B = B_rz.copy()
    else:
        raise ValueError("B_rz must have shape (2,) or (3,)")

    grad_psi_rz = np.asarray(grad_psi_rz, dtype=float)
    if grad_psi_rz.shape != (2,):
        raise ValueError("grad_psi_rz must have shape (2,)")
    if np.linalg.norm(grad_psi_rz) <= 1.0e-14:
        raise ValueError("grad_psi_rz must be nonzero")

    grad_psi = np.array([grad_psi_rz[0], 0.0, grad_psi_rz[1]], dtype=float)
    Q = local_field_aligned_basis(
        B,
        kperp_direction=grad_psi,
        reference_direction=reference_direction,
    )
    return MirrorLocalGeometry(B=B, grad_psi_rz=grad_psi_rz, Q=Q)


def localize_field(field_rphiz: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Map a physical ``(R,phi,Z)`` vector into the TORIC local basis."""

    field_rphiz = np.asarray(field_rphiz, dtype=np.complex128)
    Q = np.asarray(Q, dtype=float)
    if field_rphiz.shape != (3,) or Q.shape != (3, 3):
        raise ValueError("field must have shape (3,) and Q must be 3x3")
    return Q.T @ field_rphiz
