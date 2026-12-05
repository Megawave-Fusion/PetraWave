"""SI evaluation of the local FLR coefficients used by TORIC.

The formulas are taken from ``t4_dieltn`` after converting TORIC's
dimensionless quantities back to SI.  In particular,

    rho = beta_e/(1 - 2*|Omega_e|/omega)
          + sum_i beta_i/(1 + 2*Omega_i/omega)

is the direct local coefficient.  The ion ``lambda_i`` below uses the cold
first-harmonic closure ``czihrm = 1/(1 - 2*Omega_i/omega)``.  TORIC replaces
that closure by the complex plasma-dispersion function when the resonant
thermal response is enabled; keeping this distinction explicit prevents a
proxy from being confused with the final hot coefficient.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .toric_hot import ToricFLRCoefficients


Q_E = 1.602176634e-19
M_E = 9.1093837015e-31
MU0 = 4.0 * np.pi * 1.0e-7


# Fallback coefficients for the same rational approximation used by the
# copied Petra-M Numba ``zfunc`` routine.  SciPy's ``wofz`` is preferred for
# genuinely complex k_parallel, but keeping this small fallback means the
# coefficient module remains usable in the lightweight NumPy test runtime.
_ZFUNC_C0 = -1.8545998915445172e-05 - 1.5661929389884643e-05j
_ZFUNC_POLES = np.array(
    [
        (1.5286514261986445e-05 + 0.0001338198102574673j,
         1.716400180773478 + 1.4077210296411122j),
        (-0.04535121664037525 + 0.21770596727006358j,
         1.716400180773478 - 1.4077210296411122j),
        (8.868862346159413e-05 + 9.518447335868001e-05j,
         -1.6671994586793688 + 1.390541660571995j),
        (-0.009161315175716632 - 0.2474253047433214j,
         -1.6671994586793688 - 1.390541660571995j),
        (0.00031896829654753906 - 0.00012225173013488797j,
         0.8085401388105352 + 1.4737003544066358j),
        (1.625988208680783 - 1.3818455149161408j,
         0.8085401388105352 - 1.4737003544066358j),
        (-0.0002441894449757977 + 0.0001708062926842305j,
         -0.7742194394628614 + 1.4722571763175376j),
        (1.5404561025083063 + 1.5857586800922299j,
         -0.7742194394628614 - 1.4722571763175376j),
        (-0.00020828998612896403 - 0.0003401290008802969j,
         0.014033476202404027 + 1.496503032385095j),
        (-4.112237248224732 - 0.17403327041934671j,
         0.014033476202404027 - 1.496503032385095j),
    ],
    dtype=np.complex128,
)


def plasma_dispersion_zeta(z: complex) -> complex:
    """Return the analytic plasma-dispersion function ``Z(z)``.

    ``Z(z)=i*sqrt(pi)*wofz(z)`` is the complex-argument branch used by
    TORIC's ``t4_czetag``.  SciPy is used when available.  The fallback is
    the copied ten-pole rational approximation, which is sufficient for
    smoke tests and keeps this module importable without Numba/SciPy.
    """

    z = complex(z)
    try:
        from scipy.special import wofz
    except ImportError:
        result = _ZFUNC_C0
        for coeff, pole in _ZFUNC_POLES:
            result += coeff / (z - pole)
        return complex(result)
    return complex(1j * np.sqrt(np.pi) * wofz(z))


def _plasma_dispersion_with_derivative(z: complex, threshold: float) -> tuple[complex, complex]:
    """Evaluate ``Z`` and ``Z'`` with TORIC-compatible asymptotics."""

    z = complex(z)
    if abs(z) > threshold:
        # Derivative of the large-|z| expansion of Z.
        inv = 1.0 / z
        zeta = -inv - 0.5 * inv**3 - 0.75 * inv**5 - 1.875 * inv**7 - 6.5625 * inv**9
        derivative = inv**2 + 1.5 * inv**4 + 3.75 * inv**6 + 13.125 * inv**8 + 59.0625 * inv**10
        return zeta, derivative
    zeta = plasma_dispersion_zeta(z)
    return zeta, -2.0 * (1.0 + z * zeta)


def _as_species(values: Sequence[float], name: str) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    return values


def cold_harmonic_flr_coefficients(
    *,
    omega: float,
    B: np.ndarray,
    electron_temperature_ev: float,
    electron_density_m3: float,
    ion_temperatures_ev: Sequence[float],
    ion_densities_m3: Sequence[float],
    ion_masses_kg: Sequence[float],
    ion_charges_e: Sequence[int],
    n_perpendicular: complex = 0.0j,
) -> ToricFLRCoefficients:
    """Return TORIC ``rho`` and a cold first-harmonic ``lambda_i`` proxy.

    ``n_perpendicular`` is retained in the signature for the same interface
    as the full evaluator.  It is not needed by the TORIC dispersion
    coefficient ``clbi`` itself; it enters the separate Bessel/Larmor
    arguments used by the full hot tensor.
    """

    if omega <= 0.0:
        raise ValueError("omega must be positive")
    B = np.asarray(B, dtype=float)
    if B.shape != (3,):
        raise ValueError("B must have shape (3,)")
    bmag = float(np.linalg.norm(B))
    if bmag <= 0.0:
        raise ValueError("B must be nonzero")

    ti = _as_species(ion_temperatures_ev, "ion_temperatures_ev")
    ni = _as_species(ion_densities_m3, "ion_densities_m3")
    mi = _as_species(ion_masses_kg, "ion_masses_kg")
    qi = _as_species(ion_charges_e, "ion_charges_e")
    if not (len(ti) == len(ni) == len(mi) == len(qi)):
        raise ValueError("ion arrays must have the same length")
    if np.any(mi <= 0.0):
        raise ValueError("ion masses must be positive")

    # TORIC's xbeta is mu0*n*T/B**2 after conversion from the production
    # cgs initialization.  It is one half of the conventional 2*mu0*p/B**2
    # plasma-beta definition.
    beta_e = MU0 * electron_density_m3 * electron_temperature_ev * Q_E / (bmag * bmag)
    # TORIC stores the positive electron gyrofrequency magnitude in
    # ``zomce`` and carries the electron sign through the R/L denominators.
    omega_ce = Q_E * bmag / M_E
    zce = omega_ce / omega
    rho = beta_e / (1.0 - 2.0 * zce)

    lambda_i = beta_e / (1.0 + 2.0 * zce)
    for temp, dens, mass, charge in zip(ti, ni, mi, qi):
        beta_i = MU0 * dens * temp * Q_E / (bmag * bmag)
        omega_ci = charge * Q_E * bmag / mass
        zci = omega_ci / omega
        rho += beta_i / (1.0 + 2.0 * zci)
        # Cold limit of TORIC's czihrm at the second harmonic.
        lambda_i += beta_i / (1.0 - 2.0 * zci)

    return ToricFLRCoefficients(
        rho=complex(rho),
        lambda_i=complex(lambda_i),
        lambda_e=0.0j,
        xi_e=0.0j,
    )


def larmor_argument(
    n_perpendicular: complex,
    temperature_ev: float,
    mass_kg: float,
    charge_e: int,
    B_magnitude: float,
    omega: float,
) -> complex:
    """Return the dimensionless ``lambda=k_perp^2 rho^2/2`` argument."""

    if mass_kg <= 0.0 or B_magnitude <= 0.0 or omega <= 0.0:
        raise ValueError("mass, B_magnitude, and omega must be positive")
    omega_c = abs(charge_e) * Q_E * B_magnitude / mass_kg
    return complex(n_perpendicular) ** 2 * temperature_ev * Q_E / (
        mass_kg * 299792458.0**2
    ) * (omega / omega_c) ** 2


def hot_maxwellian_flr_coefficients(
    *,
    omega: float,
    B: np.ndarray,
    n_parallel: complex,
    electron_temperature_ev: float,
    electron_density_m3: float,
    ion_temperatures_ev: Sequence[float],
    ion_densities_m3: Sequence[float],
    ion_masses_kg: Sequence[float],
    ion_charges_e: Sequence[int],
    asymptotic_argument: float = 9.0,
) -> ToricFLRCoefficients:
    """Evaluate TORIC ``czihrm``, ``clbe`` and ``cxie`` coefficients.

    For real ``n_parallel`` this follows ``t4_dieltn``'s collisionless
    ``t4_czetar`` path and the same Numba approximation used by Petra-M.  For
    a genuinely complex ``n_parallel`` it uses the analytic complex
    ``t4_czetag`` continuation, which is needed when the local field is a
    superposition of evanescent/near-field roots.  The TORIC lower bound
    ``anpar_min=1e-9`` is retained instead of throwing away the point.
    """

    n_parallel = complex(n_parallel)
    complex_branch = abs(n_parallel.imag) > 0.0
    if complex_branch:
        npar_value = n_parallel
    else:
        npar_value = complex(max(abs(n_parallel.real), 1.0e-9), 0.0)
    if asymptotic_argument <= 0.0:
        raise ValueError("asymptotic_argument must be positive")

    # Import lazily: the real-valued branch uses Petra-M's Numba kernel, while
    # the complex branch is deliberately independent of Numba.
    zfunc = None
    if not complex_branch:
        try:
            from .numba_zfunc import zfunc as numba_zfunc
        except ImportError as exc:  # pragma: no cover - runtime dependent
            raise ImportError(
                "the real Maxwellian coefficient path requires the optional "
                "Numba RF dependencies"
            ) from exc
        zfunc = numba_zfunc

    B = np.asarray(B, dtype=float)
    bmag = float(np.linalg.norm(B))
    if bmag <= 0.0:
        raise ValueError("B must be nonzero")
    ti = _as_species(ion_temperatures_ev, "ion_temperatures_ev")
    ni = _as_species(ion_densities_m3, "ion_densities_m3")
    mi = _as_species(ion_masses_kg, "ion_masses_kg")
    qi = _as_species(ion_charges_e, "ion_charges_e")
    if not (len(ti) == len(ni) == len(mi) == len(qi)):
        raise ValueError("ion arrays must have the same length")

    coeff = cold_harmonic_flr_coefficients(
        omega=omega,
        B=B,
        electron_temperature_ev=electron_temperature_ev,
        electron_density_m3=electron_density_m3,
        ion_temperatures_ev=ti,
        ion_densities_m3=ni,
        ion_masses_kg=mi,
        ion_charges_e=qi,
    )

    c = 299792458.0
    beta_e = MU0 * electron_density_m3 * electron_temperature_ev * Q_E / (bmag * bmag)
    zce = Q_E * bmag / (M_E * omega)
    vte = np.sqrt(2.0 * electron_temperature_ev * Q_E / (M_E * c * c))
    xele = 1.0 / (npar_value * vte)
    if not complex_branch and xele.real > asymptotic_argument:
        # TORIC's real asymptotic branch stores the leading limits.
        cfze = 1.0
        cdze = 1.0
    else:
        if complex_branch:
            ze, zpe = _plasma_dispersion_with_derivative(xele, asymptotic_argument)
        else:
            ze = zfunc(xele.real)
            zpe = -2.0 * (1.0 + xele.real * ze)
        cfze = -xele * ze
        cdze = xele * xele * zpe

    lambda_i = beta_e / (1.0 + 2.0 * zce)
    clbe = beta_e * cfze
    for temp, dens, mass, charge in zip(ti, ni, mi, qi):
        beta_i = MU0 * dens * temp * Q_E / (bmag * bmag)
        zci = charge * Q_E * bmag / (mass * omega)
        vti = np.sqrt(2.0 * temp * Q_E / (mass * c * c))
        x0 = 1.0 / (npar_value * vti)
        zeta = x0 * (1.0 - 2.0 * zci)
        if not complex_branch and abs(zeta) > asymptotic_argument:
            czihrm = 1.0 / (1.0 - 2.0 * zci)
        else:
            czihrm = -x0 * (
                _plasma_dispersion_with_derivative(zeta, asymptotic_argument)[0]
                if complex_branch
                else zfunc(zeta.real)
            )
        lambda_i += beta_i * czihrm
        clbe += beta_i

    return ToricFLRCoefficients(
        rho=coeff.rho,
        lambda_i=complex(lambda_i),
        lambda_e=complex(clbe),
        xi_e=complex(beta_e * zce * cdze),
    )
