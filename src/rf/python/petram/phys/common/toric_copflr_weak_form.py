"""Native weak form for TORIC's ``clbflr/crhflr -> copflr`` block.

``t4_operev`` does not produce a 3x3 dielectric tensor at this stage.  It
produces a 2x2 operator in the two circular-polarization blocks, where every
entry is itself a bilinear combination of a function and a ``d/dpsi``
channel.  This module keeps that native block structure intact and provides a
NumPy reference assembly for comparison with a future Petra-M geometry
adapter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .toric_rotdiv import toric_copflr, toric_flr_gram


def _samples(value, name):
    value = np.asarray(value, dtype=np.complex128)
    if value.ndim != 2:
        raise ValueError(f"{name} must have shape (nq, ndof)")
    return value


@dataclass(frozen=True)
class ToricCopflrWeakForm:
    """A native TORIC two-polarization function/dpsi block."""

    copflr: np.ndarray

    def __post_init__(self):
        copflr = np.asarray(self.copflr, dtype=np.complex128)
        if copflr.shape != (2, 2, 2):
            raise ValueError("copflr must have shape (2, 2, 2)")
        object.__setattr__(self, "copflr", copflr)

    def element_matrix(
        self,
        test_values,
        test_dpsi_values,
        trial_values,
        trial_dpsi_values,
        weights,
    ):
        """Assemble the native 2-polarization element matrix.

        The scalar function samples have shape ``(nq, ndof)``.  The returned
        matrix has the block ordering ``(polarization-1, polarization-2)``
        for both test and trial functions.  ``copflr[0]`` contributes the
        diagonal circular block; ``copflr[1]`` contributes the antisymmetric
        off-diagonal block exactly as in ``t4_operev``.
        """

        tv = _samples(test_values, "test_values")
        td = _samples(test_dpsi_values, "test_dpsi_values")
        uv = _samples(trial_values, "trial_values")
        ud = _samples(trial_dpsi_values, "trial_dpsi_values")
        if td.shape != tv.shape:
            raise ValueError("test derivative samples must match test values")
        if ud.shape != uv.shape:
            raise ValueError("trial derivative samples must match trial values")
        if tv.shape[0] != uv.shape[0]:
            raise ValueError("test/trial samples must have the same nq")
        weights = np.asarray(weights, dtype=np.complex128)
        if weights.shape != (tv.shape[0],):
            raise ValueError("weights must have shape (nq,)")

        def channel_block(coeff):
            return (
                coeff[0, 0] * np.einsum("qd,qe,q->de", np.conjugate(tv), uv, weights)
                + coeff[0, 1]
                * np.einsum("qd,qe,q->de", np.conjugate(tv), ud, weights)
                + coeff[1, 0]
                * np.einsum("qd,qe,q->de", np.conjugate(td), uv, weights)
                + coeff[1, 1]
                * np.einsum("qd,qe,q->de", np.conjugate(td), ud, weights)
            )

        diagonal = channel_block(self.copflr[0])
        off_diagonal = channel_block(self.copflr[1])
        nt, nu = diagonal.shape
        out = np.zeros((2 * nt, 2 * nu), dtype=np.complex128)
        out[:nt, :nu] = diagonal
        out[:nt, nu:] = off_diagonal
        out[nt:, :nu] = -off_diagonal
        out[nt:, nu:] = diagonal
        return out


def make_toric_copflr_weak_form(
    ctj_plus,
    ctj_minus,
    alpha_plus,
    alpha_minus,
    trjac,
    m_test,
    m_trial,
):
    """Build native ``copflr`` from raw ``ctjflr`` rows."""

    clb = toric_flr_gram(ctj_plus, alpha_plus, trjac=trjac)
    crh = toric_flr_gram(ctj_minus, alpha_minus, trjac=trjac)
    return ToricCopflrWeakForm(toric_copflr(clb, crh, m_test, m_trial))

