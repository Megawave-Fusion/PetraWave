"""Local FLR dispersion helpers translated from TORIC's algebra.

This is the first, deliberately small step of the port.  It implements the
fast/slow/ Bernstein-wave root estimates used by ``t4_direl_flr``.  It does
not replace the global FLR differential operator.  In Petra-M the returned
roots are used for branch diagnostics, initial guesses, and validation; the
actual FLR operator will be assembled separately in ``em2da``.
"""

from __future__ import annotations

from itertools import permutations
from typing import Dict

import numpy as np


def _as_complex(value):
    return np.asarray(value, dtype=np.complex128)


def approximate_flr_roots(
    npar2: complex,
    R: complex,
    L: complex,
    S: complex,
    P: complex,
    rho: complex,
    lambda_i: complex,
    *,
    jobflr: int = 1,
    lambda_e: complex = 0.0j,
    xi_e: complex = 0.0j,
    hydrogen_plasma_ratio: float | None = None,
) -> Dict[str, complex]:
    """Return TORIC-style local ``N_perp^2`` root estimates.

    Parameters follow the notation in ``t4_direl_flr``.  ``jobflr=0`` returns
    only the zero-Larmor fast-wave estimate.  ``jobflr=1`` adds the approximate
    FLR slow/Bernstein roots.  ``jobflr=2`` additionally solves the raw cubic
    and matches its roots to the approximate FW/SW/BW branches.  TORIC uses an
    additional conditioning normalization and surface-to-surface tracking;
    those are separate from this pointwise cubic solve.
    """

    if jobflr not in (0, 1, 2):
        raise ValueError("jobflr must be 0, 1, or 2")

    npar2, R, L, S, P, rho, lambda_i = map(
        _as_complex, (npar2, R, L, S, P, rho, lambda_i)
    )
    cns = npar2 - S
    cnr = npar2 - R
    cnl = npar2 - L
    cwsig = 0.5 * (rho + lambda_i)

    if np.any(np.abs(cns) == 0.0):
        raise ZeroDivisionError("singular fast-wave denominator npar^2-S")

    fw = -cnr * cnl / cns
    roots = {"fw": complex(fw)}
    if jobflr == 0:
        return roots

    if np.any(np.abs(cwsig) == 0.0):
        raise ZeroDivisionError("singular FLR coefficient rho+lambda_i")

    chb = cns + cnr * lambda_i + cnl * rho
    chc = cnr * cnl
    discriminant = chb * chb - 4.0 * cwsig * chc

    # This follows the branch selection in t4_direl_flr, while keeping the
    # complex arithmetic explicit so evanescent roots are not discarded.
    if np.real(discriminant) > 0.0:
        fw = -cnr * cnl / cns
        bw = S / cwsig
    else:
        root_disc = 1j * np.sqrt(-discriminant)
        plus = chb + root_disc
        minus = chb - root_disc
        if abs(plus) >= abs(minus):
            fw = -plus / (2.0 * cwsig)
            bw = -2.0 * chc / plus
        else:
            fw = -2.0 * chc / minus
            bw = -minus / (2.0 * cwsig)
        if np.imag(fw) < 0.0:
            fw, bw = bw, fw

    # Original t4_direl_flr switches to P when xomph2*denec > 50.
    # This density scale cannot be inferred from R,L,S,P alone.
    if hydrogen_plasma_ratio is not None and hydrogen_plasma_ratio > 50.0:
        sw = P
    elif np.any(np.abs(S) == 0.0):
        sw = P
    else:
        sw = -cns * P / S

    roots.update(
        {
            "fw": complex(fw),
            "sw": complex(sw),
            "bw": complex(bw),
        }
    )

    if jobflr == 2:
        roots.update(
            complete_flr_roots(
                npar2,
                R,
                L,
                S,
                P,
                rho,
                lambda_i,
                lambda_e=lambda_e,
                xi_e=xi_e,
                approximate=roots,
            )
        )
    return roots


def complete_flr_roots(
    npar2: complex,
    R: complex,
    L: complex,
    S: complex,
    P: complex,
    rho: complex,
    lambda_i: complex,
    *,
    lambda_e: complex = 0.0j,
    xi_e: complex = 0.0j,
    approximate: Dict[str, complex] | None = None,
) -> Dict[str, complex]:
    """Solve the raw FLR cubic used by TORIC's ``dircld`` path.

    TORIC rescales this cubic before Newton iteration to prevent overflow and
    then tracks roots between neighbouring magnetic surfaces.  ``numpy.roots``
    is sufficient for the isolated pointwise calculation used here.  The
    optional ``approximate`` dictionary supplies FW/SW/BW labels; roots are
    assigned by the minimum-distance permutation so that complex/evanescent
    roots keep a stable physical label.
    """

    npar2, R, L, S, P, rho, lambda_i, lambda_e, xi_e = map(
        _as_complex,
        (npar2, R, L, S, P, rho, lambda_i, lambda_e, xi_e),
    )
    cns = npar2 - S
    cnr = npar2 - R
    cnl = npar2 - L
    cwsig = 0.5 * (rho + lambda_i)
    ccold = 0.5 * (R - L)
    cwdel = 0.5 * (rho - lambda_i)
    cwaux = 2.0 * (cns * (cwsig + lambda_e) + ccold * cwdel)

    c3 = -cwsig
    c2 = P * cwsig - cwaux + npar2 * (cwsig + 2.0 * lambda_e) + S
    c1 = (
        P * cwaux
        + 2.0 * npar2 * ccold * xi_e
        + S * npar2
        - R * L
        + P * cns
    )
    c0 = P * cnr * cnl

    if abs(c3) <= 1.0e-30:
        raise ZeroDivisionError("FLR cubic degenerates because rho+lambda_i=0")

    raw_roots = np.roots(np.array([c3, c2, c1, c0], dtype=np.complex128))
    if approximate is None:
        approximate = {"fw": raw_roots[0], "sw": raw_roots[1], "bw": raw_roots[2]}

    labels = ("fw", "sw", "bw")
    best_perm = None
    best_cost = np.inf
    for perm in permutations(range(3)):
        cost = sum(abs(raw_roots[perm[i]] - approximate[labels[i]]) for i in range(3))
        if cost < best_cost:
            best_cost = cost
            best_perm = perm

    assert best_perm is not None
    return {label: complex(raw_roots[best_perm[i]]) for i, label in enumerate(labels)}


def kperp_from_nperp2(nperp2: complex, omega: float, c: float) -> complex:
    """Convert a normalized root ``N_perp^2`` to a complex ``k_perp``."""

    if omega <= 0.0 or c <= 0.0:
        raise ValueError("omega and c must be positive")
    return (omega / c) * np.sqrt(complex(nperp2))
