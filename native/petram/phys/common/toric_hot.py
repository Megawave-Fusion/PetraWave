"""Small, solver-independent pieces of the TORIC hot-plasma port.

This module deliberately contains *physics primitives*, not MFEM assembly.
Petra-M solves for the field in cylindrical ``(R, phi, Z)`` coordinates,
whereas TORIC evaluates the response in a local field-aligned basis.  The
functions below provide the basis construction and the corresponding tensor
rotation needed by both the local-k and the future FLR implementations.

The response evaluator itself is kept as an interface.  A complete TORIC
``t4_dieltn`` translation will fill the coefficients ``S, D, P`` and the FLR
coefficients at quadrature points; it should not be mixed with finite-element
assembly code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


Array = np.ndarray


class ToricBasisError(ValueError):
    """Raised when a field-aligned local basis cannot be constructed."""


def _unit(vector: Array, *, atol: float = 1.0e-14) -> Array:
    vector = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(vector)
    if norm <= atol:
        raise ToricBasisError("zero-length vector cannot define a basis")
    return vector / norm


def local_field_aligned_basis(
    B: Array,
    kperp_direction: Optional[Array] = None,
    reference_direction: Optional[Array] = None,
) -> Array:
    """Return ``Q`` whose columns are ``(e1, e2, b)``.

    ``b`` is the unit magnetic-field direction.  ``e1`` is the projection of
    ``kperp_direction`` into the plane normal to ``b`` and ``e2=b x e1``.
    If no perpendicular direction is supplied, a reference direction is
    projected; the default reference is cylindrical ``R``.

    The returned matrix maps local components to the physical basis in which
    ``B`` was supplied.  For example, if vectors are supplied as ``(R,phi,Z)``,
    ``Q @ K_local @ Q.T`` is the physical tensor in that same order.
    """

    b = _unit(B)
    direction = kperp_direction
    if direction is None:
        direction = reference_direction
    if direction is None:
        # Cylindrical R direction.  If it is parallel to B, use phi.
        direction = np.array([1.0, 0.0, 0.0])

    direction = np.asarray(direction, dtype=float)
    e1 = direction - np.dot(direction, b) * b
    if np.linalg.norm(e1) <= 1.0e-14:
        fallback = np.array([0.0, 1.0, 0.0])
        e1 = fallback - np.dot(fallback, b) * b
    e1 = _unit(e1)
    e2 = _unit(np.cross(b, e1))

    # Columns are the local basis vectors expressed in the physical basis.
    return np.column_stack((e1, e2, b))


def stix_tensor(S: complex, D: complex, P: complex) -> Array:
    """Return the cold/Stix tensor in ``(e1,e2,b)`` order.

    The sign convention matches the ``exp(-i omega t)`` convention used by
    Petra-M and the TORIC source inspected for this port.  A caller that uses
    the opposite convention should conjugate the off-diagonal sign.
    """

    return np.array(
        [
            [S, -1j * D, 0.0j],
            [1j * D, S, 0.0j],
            [0.0j, 0.0j, P],
        ],
        dtype=np.complex128,
    )


def rotate_local_tensor(K_local: Array, Q: Array) -> Array:
    """Rotate a tensor from the local orthonormal basis to the physical basis."""

    K_local = np.asarray(K_local, dtype=np.complex128)
    Q = np.asarray(Q, dtype=float)
    if K_local.shape != (3, 3) or Q.shape != (3, 3):
        raise ValueError("K_local and Q must both be 3x3")
    return Q @ K_local @ Q.T


def local_stix_tensor(
    B: Array,
    S: complex,
    D: complex,
    P: complex,
    *,
    kperp_direction: Optional[Array] = None,
    reference_direction: Optional[Array] = None,
) -> tuple[Array, Array]:
    """Build and rotate a local Stix tensor.

    Returns ``(K_physical, Q)``.  Keeping ``Q`` in the return value makes it
    possible to reuse the same basis for FLR coefficients and diagnostics.
    """

    Q = local_field_aligned_basis(
        B,
        kperp_direction=kperp_direction,
        reference_direction=reference_direction,
    )
    return rotate_local_tensor(stix_tensor(S, D, P), Q), Q


@dataclass(frozen=True)
class ToricFLRCoefficients:
    """FLR coefficients returned by the local TORIC response evaluator.

    ``rho`` and ``lambda_i`` correspond to the coefficients used by
    ``t4_dieltn``/``t4_direl_flr``.  ``lambda_e`` and ``xi_e`` are retained
    here because they enter the full hot/FLR dispersion relation even when a
    particular full-wave option does not use every term.
    """

    rho: complex = 0.0j
    lambda_i: complex = 0.0j
    lambda_e: complex = 0.0j
    xi_e: complex = 0.0j


@dataclass(frozen=True)
class ToricLocalResponse:
    """Pointwise response data shared by local-k and FLR assembly."""

    K_local: Array
    K_physical: Array
    Q: Array
    flr: ToricFLRCoefficients


def make_local_response(
    B: Array,
    S: complex,
    D: complex,
    P: complex,
    *,
    flr: ToricFLRCoefficients = ToricFLRCoefficients(),
    kperp_direction: Optional[Array] = None,
    reference_direction: Optional[Array] = None,
) -> ToricLocalResponse:
    """Create the response object used by the Petra-M integration layer."""

    Q = local_field_aligned_basis(
        B,
        kperp_direction=kperp_direction,
        reference_direction=reference_direction,
    )
    K_local = stix_tensor(S, D, P)
    K_physical = rotate_local_tensor(K_local, Q)
    return ToricLocalResponse(K_local, K_physical, Q, flr)

