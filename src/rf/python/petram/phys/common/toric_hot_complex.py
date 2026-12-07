"""Analytic all-harmonic Maxwellian response for complex ``N``.

Petra-M's historical ``epsilonr_pl_hot_std`` kernel is a fast Numba kernel
whose public signature is real-valued in both ``npara`` and ``nperp``.  This
module evaluates the six-component Stix/Bessel formulas using SciPy, also
for real wave numbers. The historical Numba kernel remains available as
a performance reference, but has not passed the full external test grid.

On an explicitly chosen causal sheet, the continuation is analytic in
nonzero ``N_parallel`` and in
``lambda_s = N_perp**2 v_ts**2/(2 omega_cs**2)``.  Modified Bessel functions
are evaluated as ``I_n(lambda) exp(-lambda)``; this is the analytic quantity
used by the original scaled-Bessel implementation, not an absolute-value
decay factor that would introduce a non-analytic branch.
"""

from __future__ import annotations

from math import pi
from typing import Sequence

import numpy as np

from petram.phys.phys_const import (
    Da,
    c as C_LIGHT,
    c_cgs as C_LIGHT_CGS,
    epsilon0,
    mass_electron,
    q0,
)

from .toric_flr_coefficients import plasma_dispersion_zeta


ANPAR_MIN = 1.0e-9
_Q_E = float(q0)
_M_E = float(mass_electron)


def _scaled_modified_bessel(order: int, argument: complex) -> complex:
    """Return the analytic ``I_order(argument)*exp(-argument)``."""

    try:
        from scipy.special import ive
    except ImportError as exc:  # pragma: no cover - SciPy is a Petra-M dep
        raise ImportError(
            "complex N_perp response requires scipy.special.ive"
        ) from exc

    argument = complex(argument)
    # scipy.special.ive(z)=iv(z)*exp(-abs(real(z))).  Undo that real-axis
    # scaling and apply the analytic exp(-z) factor required here.
    return complex(ive(order, argument) * np.exp(abs(argument.real) - argument))


def _zeta(z: complex) -> complex:
    return plasma_dispersion_zeta(complex(z))


def _wp2_over_omega(density: float, charge: float, mass: float, omega: float) -> float:
    return density * (charge * _Q_E) ** 2 / (epsilon0 * mass * omega)


def _wc_over_omega(Bmag: float, charge: float, mass: float, omega: float) -> float:
    return charge * _Q_E * Bmag / (mass * omega)


def _thermal_speed_over_c(temperature_ev: float, mass: float) -> float:
    return float(np.sqrt(2.0 * temperature_ev * _Q_E / (mass * C_LIGHT**2)))


def _ion_bessel_factors(nperp: complex, temperature_ev: float, Bmag: float,
                        omega: float, mass: float, charge: float, harmonic: int):
    wc = _wc_over_omega(Bmag, charge, mass, omega)
    vt = _thermal_speed_over_c(temperature_ev, mass)
    lam = complex(nperp) ** 2 * vt**2 / (2.0 * wc**2)
    im1 = _scaled_modified_bessel(harmonic - 1, lam)
    i0 = _scaled_modified_bessel(harmonic, lam)
    ip1 = _scaled_modified_bessel(harmonic + 1, lam)
    n_in_over_z = 0.5 * (im1 - ip1)
    i_minus_ip = i0 - 0.5 * (im1 + ip1)
    return wc, vt, lam, n_in_over_z, i_minus_ip, i0


def _chi(nperp: complex, npara: complex, density: float, temperature_ev: float,
         mass: float, charge: float, Bmag: float, omega: float,
         harmonic: int, parallel_sheet: int = 1) -> np.ndarray:
    wc, vt, lam, n_in_over_z, i_minus_ip, exp_in = _ion_bessel_factors(
        nperp, temperature_ev, Bmag, omega, mass, charge, harmonic
    )
    zeta_arg = (1.0 - harmonic * wc) / (npara * vt)
    # Causal velocity integral, continued from the chosen real-k half-axis.
    # For negative real k_parallel it is -Z(-zeta), NOT Z(zeta).
    # Otherwise a passive Maxwellian incorrectly acquires negative absorption.
    with np.errstate(over='ignore', invalid='ignore'):
        pl_z = parallel_sheet * _zeta(parallel_sheet * zeta_arg)
    if not np.isfinite(pl_z):
        raise FloatingPointError(
            'Maxwellian Z overflow on selected complex-k causal sheet; '
            f'harmonic={harmonic}, zeta={zeta_arg}, sheet={parallel_sheet}. '
            'This point is outside the supported double-precision continuation; '
            'do not substitute a real wave number or zero absorption.'
        )

    an = pl_z / (omega * npara * vt)
    bn = C_LIGHT_CGS / (omega * npara) * (1.0 + zeta_arg * pl_z)
    wp2_fac = _wp2_over_omega(density, charge, mass, omega)
    wp2_an = an * wp2_fac
    wp2_bn = bn * wp2_fac

    xx = harmonic * n_in_over_z * wp2_an
    xy = -1j * harmonic * i_minus_ip * wp2_an
    yy = xx + 2.0 * lam * i_minus_ip * wp2_an
    xz = nperp / wc / C_LIGHT_CGS * n_in_over_z * wp2_bn
    yz = 1j * nperp / wc / C_LIGHT_CGS * i_minus_ip * wp2_bn
    zz = (
        2.0 / C_LIGHT_CGS / npara / vt**2
        * (1.0 - harmonic * wc)
        * exp_in
        * wp2_bn
    )
    return np.asarray([xx, xy, yy, xz, yz, zz], dtype=np.complex128)


def _adjust_terms(tmp: np.ndarray, flags: np.ndarray) -> np.ndarray:
    """Apply the existing Petra-M six-term selector to a complex sum."""

    ret = np.zeros(6, dtype=np.complex128)
    if flags[0]:       # S
        ret[0] = tmp[0]
    if flags[1]:       # D
        ret[1] = tmp[1]
    if flags[2]:       # P
        ret[5] = tmp[5]
    if flags[3] and flags[0]:
        ret[2] = tmp[2]
    elif not flags[3] and flags[0]:
        ret[2] = tmp[0]
    elif flags[3] and not flags[0]:
        ret[2] = tmp[2] - tmp[0]
    if flags[4]:       # eta
        ret[3] = tmp[3]
    if flags[5]:       # xi
        ret[4] = tmp[4]

    ret2 = np.zeros(6, dtype=np.complex128)
    ret3 = np.zeros(6, dtype=np.complex128)
    if flags[6]:
        ret2 = np.asarray(
            [ret[0].real, 1j * ret[1].imag, ret[2].real,
             ret[3].real, 1j * ret[4].imag, ret[5].real],
            dtype=np.complex128,
        )
    if flags[7]:
        ret3 = np.asarray(
            [1j * ret[0].imag, ret[1].real, 1j * ret[2].imag,
             1j * ret[3].imag, ret[4].real, 1j * ret[5].imag],
            dtype=np.complex128,
        )
    return ret2 + ret3


def epsilonr_pl_hot_complex(
    omega: float,
    B: Sequence[float],
    temps: Sequence[float],
    denses: Sequence[float],
    masses: Sequence[float],
    charges: Sequence[int],
    Te: float,
    ne: float,
    npara: complex,
    nperp: complex,
    nhrms: int,
    terms: np.ndarray | None = None,
    use_eye3: bool = True,
    parallel_sheet: int | None = None,
) -> np.ndarray:
    """Evaluate the all-harmonic hot tensor for complex ``N_parallel,N_perp``.

    The output ordering is identical to ``epsilonr_pl_hot_std`` and the
    returned matrix is in the local ``(e_perp1,e_perp2,b)`` basis.  ``terms``
    uses the existing eight flags per species; all flags are enabled by
    default so the full complex response is retained.

    ``parallel_sheet`` selects continuation from positive (+1) or negative
    (-1) real k_parallel. It defaults to the sign of Re(N_parallel). A pure
    imaginary N_parallel needs an explicit sheet; a continuation path must
    hold this choice fixed when crossing Re(N_parallel)=0. Real-k external
    benchmarks do not by themselves validate arbitrary complex-k paths.
    """

    omega = float(omega)
    if omega <= 0.0:
        raise ValueError("omega must be positive")
    B = np.asarray(B, dtype=float).reshape(3)
    Bmag = float(np.linalg.norm(B))
    if Bmag <= 0.0:
        raise ValueError("B must be nonzero")
    temps = np.asarray(temps, dtype=float).reshape(-1)
    denses = np.asarray(denses, dtype=float).reshape(-1)
    masses = np.asarray(masses, dtype=float).reshape(-1)
    charges = np.asarray(charges, dtype=int).reshape(-1)
    if not (len(temps) == len(denses) == len(masses) == len(charges)):
        raise ValueError("species arrays must have the same length")
    if np.any(temps <= 0.0) or np.any(denses < 0.0) or np.any(masses <= 0.0):
        raise ValueError("species temperatures/masses must be positive and densities nonnegative")
    if Te <= 0.0 or ne < 0.0:
        raise ValueError("electron temperature must be positive and density nonnegative")
    if nhrms < 0:
        raise ValueError("nhrms must be nonnegative")

    npara = complex(npara)
    nperp = complex(nperp)
    if parallel_sheet is None:
        if npara.real == 0.0 and npara.imag != 0.0:
            raise ValueError("pure imaginary N_parallel requires parallel_sheet=+1 or -1")
        parallel_sheet = -1 if npara.real < 0.0 else 1
    if parallel_sheet not in (-1, 1):
        raise ValueError("parallel_sheet must be +1 or -1")
    if abs(npara) < ANPAR_MIN:
        npara = complex(parallel_sheet * ANPAR_MIN, npara.imag)
    if terms is None:
        terms = np.ones((len(charges) + 1, 8), dtype=np.int32)
    terms = np.asarray(terms, dtype=np.int32)
    if terms.shape != (len(charges) + 1, 8):
        raise ValueError("terms must have shape (number_of_species+1, 8)")

    matrix = np.eye(3, dtype=np.complex128) if use_eye3 else np.zeros((3, 3), dtype=np.complex128)
    icount = 0
    if ne > 0.0:
        tmp = np.zeros(6, dtype=np.complex128)
        for harmonic in range(-int(nhrms), int(nhrms) + 1):
            tmp += _chi(nperp, npara, ne, Te, _M_E, -1.0, Bmag, omega, harmonic, parallel_sheet)
        tmp = _adjust_terms(tmp, terms[icount])
        matrix += np.asarray(
            [[tmp[0], tmp[1], tmp[3]],
             [-tmp[1], tmp[2], tmp[4]],
             [tmp[3], -tmp[4], tmp[5]]],
            dtype=np.complex128,
        )
    icount += 1

    for temp, dens, mass, charge in zip(temps, denses, masses, charges):
        if dens <= 0.0:
            icount += 1
            continue
        tmp = np.zeros(6, dtype=np.complex128)
        for harmonic in range(-int(nhrms), int(nhrms) + 1):
            tmp += _chi(nperp, npara, dens, temp, mass, float(charge), Bmag, omega, harmonic, parallel_sheet)
        tmp = _adjust_terms(tmp, terms[icount])
        matrix += np.asarray(
            [[tmp[0], tmp[1], tmp[3]],
             [-tmp[1], tmp[2], tmp[4]],
             [tmp[3], -tmp[4], tmp[5]]],
            dtype=np.complex128,
        )
        icount += 1
    if not np.isfinite(matrix).all():
        raise FloatingPointError('non-finite complex hot tensor; check causal sheet and Bessel convergence')
    return matrix


def _toric_zeta_pair(x0: complex, harmonic_gyro_ratio: complex, harmonic: int):
    """Return TORIC ``czs/czd/cdzs/cdzd/cdzp`` for one harmonic.

    This is a literal NumPy translation of ``t4_mod_direl.F:zetbes``.  The
    two arguments are the ``1 +/- n*ohmc`` branches; keeping them separate is
    important because TORIC's ``hdielt`` sums only nonnegative Bessel orders
    and combines the positive/negative cyclotron resonances here.
    """

    def toric_zeta(argument):
        if abs(argument) > 9.0:
            return -1.0 / argument, 1.0 / (argument * argument)
        value = _zeta(argument)
        return value, -2.0 * (1.0 + argument * value)

    if harmonic == 0:
        zeta, derivative = toric_zeta(x0)
        return (
            -x0 * zeta,
            0.0j,
            x0 * x0 * derivative,
            0.0j,
            x0 * x0 * derivative,
        )
    xp = x0 * (1.0 - harmonic * harmonic_gyro_ratio)
    xm = x0 * (1.0 + harmonic * harmonic_gyro_ratio)
    zp, dzp = toric_zeta(xp)
    zm, dzm = toric_zeta(xm)
    return (
        -x0 * (zp + zm),
        -x0 * (zp - zm),
        x0 * x0 * (dzp + dzm),
        x0 * x0 * (dzp - dzm),
        x0 * (xp * dzp + xm * dzm),
    )


def _toric_scaled_bessel(order: int, argument: complex) -> tuple[complex, complex]:
    """Return TORIC ``cib`` and ``cdb`` for one nonnegative order."""

    value = _scaled_modified_bessel(order, argument)
    lower = _scaled_modified_bessel(abs(order - 1), argument)
    upper = _scaled_modified_bessel(order + 1, argument)
    # cdb is exp(-lambda) I'_n(lambda), exactly as t4_cibess returns it.
    derivative = 0.5 * (lower + upper)
    return value, derivative


def epsilonr_toric_hdielt(
    omega: float,
    B: Sequence[float],
    temps: Sequence[float],
    denses: Sequence[float],
    masses: Sequence[float],
    charges: Sequence[int],
    Te: float,
    ne: float,
    npara: complex,
    nperp2: complex,
    nhrms: int,
    *,
    use_eye3: bool = True,
) -> np.ndarray:
    """Evaluate the local TORIC ``hdielt`` Maxwellian response.

    The routine is for the real-``N_parallel`` SSFW closure, where TORIC
    passes ``cmplx(real(cnsqfw),0)`` to ``hdielt``.  It intentionally mirrors
    the source-level sums instead of reusing the all-harmonic Petra-M kernel:

    ``chots=1-wp2*sum(n^2*cib/lambda*czs)``
    ``chotd=-wp2*sum(n*(cdb-cib)*czd)``
    ``chtau=-beta*sum((cdb-cib)*czs)``
    ``chxsi=-beta*ohmc*sum((cdb-cib)*cdzs)``
    ``chotp=1-wp2*sum(cib*cdzp)``.

    The returned matrix uses the existing Petra-M hot-kernel storage
    convention ``K12=+i*D`` so the external TORIC coefficient is recovered
    as ``D=-i*K12``.
    """

    omega = float(omega)
    B = np.asarray(B, dtype=float).reshape(3)
    bmag = float(np.linalg.norm(B))
    if omega <= 0.0 or bmag <= 0.0:
        raise ValueError("omega and B must be positive/nonzero")
    if abs(complex(npara).imag) > 1.0e-14:
        raise ValueError("epsilonr_toric_hdielt requires real N_parallel")
    npara = max(abs(float(complex(npara).real)), ANPAR_MIN)
    nperp2 = complex(nperp2)
    temps = np.asarray(temps, dtype=float).reshape(-1)
    denses = np.asarray(denses, dtype=float).reshape(-1)
    masses = np.asarray(masses, dtype=float).reshape(-1)
    charges = np.asarray(charges, dtype=int).reshape(-1)
    if not (len(temps) == len(denses) == len(masses) == len(charges)):
        raise ValueError("species arrays must have the same length")
    if nhrms < 0:
        raise ValueError("nhrms must be nonnegative")

    species = [(ne, Te, _M_E, -1.0)]
    species.extend(zip(denses, temps, masses, charges.astype(float)))
    c_light = C_LIGHT
    # [chots, chotd, chotp, chtau, cheta, chxsi]
    result = np.zeros(6, dtype=np.complex128)
    result[0] = 1.0 + 0.0j
    result[2] = 1.0 + 0.0j
    for density, temperature, mass, charge in species:
        if density <= 0.0:
            continue
        omega_p2 = density * (charge * _Q_E) ** 2 / (
            epsilon0 * mass * omega * omega
        )
        omega_c_over_omega = charge * _Q_E * bmag / (mass * omega)
        beta = 2.0 * 4.0e-7 * np.pi * density * temperature * _Q_E / (bmag * bmag)
        thermal = np.sqrt(2.0 * temperature * _Q_E / (mass * c_light * c_light))
        x0 = 1.0 / (npara * thermal)
        qlbd = 0.5 * (thermal / omega_c_over_omega) ** 2
        lam = qlbd * nperp2
        cib0, cdb0 = _toric_scaled_bessel(0, lam)
        sums = np.zeros(6, dtype=np.complex128)
        for harmonic in range(1, int(nhrms) + 1):
            cib, cdb = _toric_scaled_bessel(harmonic, lam)
            czs, czd, cdzs, cdzd, cdzp = _toric_zeta_pair(
                x0, omega_c_over_omega, harmonic
            )
            cibl = cib / lam if abs(lam) > 1.0e-30 else 0.0j
            cdib = cdb - cib
            sums[0] += harmonic * harmonic * cibl * czs
            sums[1] += harmonic * cdib * czd
            sums[2] += harmonic * cibl * cdzd
            sums[3] += cdib * czs
            sums[4] += cdib * cdzs
            sums[5] += cib * cdzp
        czs0, _, cdzs0, _, cdzp0 = _toric_zeta_pair(
            x0, omega_c_over_omega, 0
        )
        cdib0 = cdb0 - cib0
        sums[3] += cdib0 * czs0
        sums[4] += cdib0 * cdzs0
        sums[5] += cib0 * cdzp0
        result[0] -= omega_p2 * sums[0]
        result[1] -= omega_p2 * sums[1]
        result[2] -= omega_p2 * sums[5]
        result[3] -= beta * sums[3]
        result[4] -= beta * omega_c_over_omega * sums[2]
        result[5] -= beta * omega_c_over_omega * sums[4]

    S, D, P = result[0], result[1], result[2]
    matrix = np.eye(3, dtype=np.complex128) if use_eye3 else np.zeros((3, 3), dtype=np.complex128)
    matrix += np.asarray(
        [[S, 1j * D, result[4]],
         [-1j * D, S - 2.0 * nperp2 * result[3], result[5]],
         [result[4], -result[5], P]],
        dtype=np.complex128,
    )
    if not np.isfinite(matrix).all():
        raise FloatingPointError("non-finite TORIC hdielt response")
    return matrix


__all__ = ["epsilonr_pl_hot_complex", "epsilonr_toric_hdielt"]
