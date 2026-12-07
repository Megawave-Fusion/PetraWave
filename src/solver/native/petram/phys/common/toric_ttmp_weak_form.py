"""TORIC TTMP and mixed-electron block maps for the 3-D mixed system.

The source of these formulas is ``t4_operev.F``.  At one quadrature point,
after the toroidal/poloidal convolution has been evaluated, TORIC stores
``corote(:,3,iv,id)`` with ``iv=1,2`` and ``id=1,2,3``.  The last index is
the three derivative channels used by ``t4_operev``:

``0``
    function channel;
``1``
    Fourier/eta channel;
``2``
    radial/psi channel.

The result is not a scalar dielectric coefficient.  For every pair of
channels it is a 3-by-3 matrix in the local vector-component space.  The
helper functions below expand those matrices into Petra-M's seven energy
blocks:

``E, G_eta_x/y/z, G_psi_x/y/z``, where
``G_eta=-i*(dx/deta.grad)E`` and ``G_psi=(dx/dpsi.grad)E``.  Thus the
auxiliary channels reproduce TORIC's ``(E,mE,dE/dpsi)`` convention for
``exp(+i*m*eta)`` fields.

The returned values are physical-coordinate matrices but retain TORIC's
dimensionless ``c/omega`` energy normalization.  The production EM3D domain
applies ``+epsilon0*omega**2``; standalone oracle comparisons intentionally
leave that SI scale unapplied.  The geometry map ``Q`` is explicit and follows
Petra-M's convention that its columns are the local basis vectors in physical
``(x,y,z)`` coordinates.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np


_CHANNEL_BLOCKS = ((0,), (1, 2, 3), (4, 5, 6))


def _as_square(value, shape, name):
    value = np.asarray(value, dtype=np.complex128)
    if value.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} contains non-finite values")
    return value


def _axial_factor(Q, axial_vector_count: int) -> complex:
    """Return the orientation factor for ``axial_vector_count`` factors.

    A polar vector transforms as ``Q @ v`` while an axial vector transforms
    as ``det(Q) * Q @ v``.  ``COROTE`` is the curl of the electric field and
    is therefore axial.  Keeping this factor explicit prevents a left-handed
    local frame from silently changing the sign of a one-COROTE block.
    """

    if not isinstance(axial_vector_count, (int, np.integer)):
        raise TypeError("axial_vector_count must be a non-negative integer")
    if axial_vector_count < 0:
        raise ValueError("axial_vector_count must be non-negative")
    determinant = np.linalg.det(Q)
    if not np.isfinite(determinant):
        raise ValueError("Q has a non-finite determinant")
    return complex(determinant) ** int(axial_vector_count)


def _rotate_channels(channels, Q, *, axial_vector_count: int = 0):
    Q = _as_square(Q, (3, 3), "Q")
    factor = _axial_factor(Q, axial_vector_count)
    return np.asarray([factor * Q @ value @ Q.T for value in channels])


def _maybe_rotate(channels, Q, *, axial_vector_count: int = 0):
    if Q is None:
        return channels
    Q = _as_square(Q, (3, 3), "Q")
    factor = _axial_factor(Q, axial_vector_count)
    return np.asarray(
        [
            [factor * Q @ channels[a, b] @ Q.T for b in range(3)]
            for a in range(3)
        ],
        dtype=np.complex128,
    )


def toric_channel_matrices_to_blocks(channels):
    """Expand ``channels[a,b]`` into the seven Petra-M energy blocks."""

    channels = np.asarray(channels, dtype=np.complex128)
    if channels.shape != (3, 3, 3, 3):
        raise ValueError(
            "channel matrices must have shape (3,3,3,3): "
            "test channel, trial channel, row, column"
        )
    blocks = {}
    for test_channel, test_blocks in enumerate(_CHANNEL_BLOCKS):
        for trial_channel, trial_blocks in enumerate(_CHANNEL_BLOCKS):
            matrix = channels[test_channel, trial_channel]
            for test_block in test_blocks:
                for trial_block in trial_blocks:
                    blocks[(test_block, trial_block)] = matrix.copy()
    return blocks


def toric_channel_matrices_to_dense(channels):
    """Flatten ``(test_channel,trial_channel,3,3)`` to a 9-by-9 matrix."""

    channels = np.asarray(channels, dtype=np.complex128)
    if channels.shape != (3, 3, 3, 3):
        raise ValueError("channel matrices must have shape (3,3,3,3)")
    return channels.transpose(0, 2, 1, 3).reshape(9, 9)


def toric_dense_to_channel_matrices(matrix):
    """Inverse of :func:`toric_channel_matrices_to_dense`."""

    matrix = _as_square(matrix, (9, 9), "matrix")
    return matrix.reshape(3, 3, 3, 3).transpose(0, 2, 1, 3)


def toric_ttmp_channel_matrices(
    corote, clbe, trjac, *, Q=None, axial_vector_count: int = 2
):
    """Return TTMP matrices indexed by test/trial derivative channel.

    TTMP contains two ``COROTE`` factors.  The default ``axial_vector_count``
    is consequently two; for an orthonormal left-handed frame the two
    orientation signs cancel, but retaining the count documents the tensor
    transformation and keeps the operation correct for a general mapped
    frame.
    """

    C = _as_square(corote, (2, 3), "corote")
    clbe = complex(clbe)
    trjac = float(trjac)
    if not np.isfinite(clbe.real) or not np.isfinite(clbe.imag):
        raise ValueError("clbe must be finite")
    if not np.isfinite(trjac):
        raise ValueError("trjac must be finite")
    channels = np.zeros((3, 3, 3, 3), dtype=np.complex128)
    for a in range(3):
        for b in range(3):
            channels[a, b, :2, :2] = (
                2.0 * trjac * clbe * np.outer(np.conjugate(C[:, a]), C[:, b])
            )
    return _maybe_rotate(
        channels, Q, axial_vector_count=axial_vector_count
    )


def toric_ttmp_blocks(corote, clbe, trjac, *, Q=None):
    r"""Return post-mapped TTMP blocks from the literal TORIC expression.

    ``corote`` is the two transverse rows of
    ``corote(:,3,iv,id)`` and therefore has shape ``(2,3)``.  The native
    coefficient is

    .. math::

       F^{ab}_{ij}=2 J\,c_{be}\,\overline{C_{ia}}C_{jb},

    for transverse vector components ``i,j=0,1``.  ``a,b=0,1,2`` select the
    three TORIC derivative channels.  No fixed Fourier multiplier is
    inserted; channel 1 is assembled through the mode-equivalent auxiliary
    field ``G_eta=-i*dE/deta``.
    """

    return toric_channel_matrices_to_blocks(
        toric_ttmp_channel_matrices(corote, clbe, trjac, Q=Q)
    )


def toric_mixed_electron_channel_matrices(
    corote,
    cxie,
    akparn,
    akparm,
    trjac,
    *,
    Q=None,
    axial_vector_count: int = 1,
):
    """Return mixed-electron matrices by test/trial derivative channel.

    Each mixed-electron half contains one ``COROTE`` factor and one polar
    parallel-response factor.  The default mapping therefore has one axial
    factor and is ``det(Q) * Q @ M_local @ Q.T``.  This matters for the
    left-handed ``(e_psi, e_eta, e_parallel)`` flux-surface frame used by the
    provider.
    """

    C = _as_square(corote, (2, 3), "corote")
    a = np.asarray([akparn, akparm], dtype=np.complex128)
    if a.shape != (2,) or not np.isfinite(a).all():
        raise ValueError("akparn/akparm must be finite scalars")
    cxie = complex(cxie)
    trjac = float(trjac)
    if not np.isfinite(cxie.real) or not np.isfinite(cxie.imag):
        raise ValueError("cxie must be finite")
    if not np.isfinite(trjac):
        raise ValueError("trjac must be finite")

    channels = np.zeros((3, 3, 3, 3), dtype=np.complex128)
    for test_channel in range(3):
        for trial_channel in range(2):
            for iv in range(2):
                channels[test_channel, trial_channel, iv, 2] += (
                    trjac * a[trial_channel]
                    * np.conjugate(C[iv, test_channel])
                    * cxie
                )
    for test_channel in range(2):
        for trial_channel in range(3):
            for jv in range(2):
                channels[test_channel, trial_channel, 2, jv] += (
                    trjac * a[test_channel]
                    * cxie
                    * C[jv, trial_channel]
                )
    return _maybe_rotate(
        channels, Q, axial_vector_count=axial_vector_count
    )


def toric_mixed_electron_blocks(
    corote,
    cxie,
    akparn,
    akparm,
    trjac,
    *,
    Q=None,
):
    """Return post-mapped mixed-electron blocks from ``t4_operev``.

    The first half is the ``(iv,3)`` contribution

    ``J * a_b * conj(corote(iv,3,a)) * cxie``

    and the second half is the ``(3,jv)`` contribution

    ``J * a_a * cxie * corote(jv,3,b)``.

    The two halves are kept in one channel matrix so that the Petra-M block
    assembly preserves their non-Hermitian order.  In particular, the second
    half is *not* conjugated; this matches the Fortran source exactly.
    """

    return toric_channel_matrices_to_blocks(
        toric_mixed_electron_channel_matrices(
            corote, cxie, akparn, akparm, trjac, Q=Q
        )
    )


def merge_toric_operator_blocks(*maps: Mapping[tuple[int, int], np.ndarray]):
    """Add several post-mapped block maps without losing channel blocks."""

    out = {}
    for mapping in maps:
        for key, value in mapping.items():
            value = _as_square(value, (3, 3), f"block {key}")
            out[key] = out.get(key, 0.0j) + value
    return out


__all__ = [
    "toric_channel_matrices_to_blocks",
    "toric_channel_matrices_to_dense",
    "toric_dense_to_channel_matrices",
    "toric_ttmp_channel_matrices",
    "toric_ttmp_blocks",
    "toric_mixed_electron_channel_matrices",
    "toric_mixed_electron_blocks",
    "merge_toric_operator_blocks",
]
