"""Local Maxwellian translation of TORIC ``t4_dieltn``.

This module implements the collisionless Maxwellian branch with
``iqlmin=0`` and ``icoll=0``.  The optional ``toroidal_qtorkz`` input
reproduces TORIC's ``iqtor=1`` effective-parallel-wavenumber broadening.  It
is intentionally separate from
Petra-M's all-harmonic local hot tensor: TORIC's ``t4_dieltn`` coefficients
are the local ``R,L,S,D,P`` values and the first-harmonic FLR coefficients
used by ``t4_direl_flr``/``t4_operev``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .toric_flr_coefficients import (
    M_E,
    MU0,
    Q_E,
    ToricFLRCoefficients,
    _plasma_dispersion_with_derivative,
    plasma_dispersion_zeta,
)
from .toric_hot import (
    Array,
    ToricLocalResponse,
    local_field_aligned_basis,
    rotate_local_tensor,
    stix_tensor,
)


EPS0 = 8.8541878128e-12
LIGHT_SPEED = 299792458.0
ANPAR_MIN = 1.0e-9
X_Z_ASYM = 9.0
TORIC_ELCHAR_STATC = 4.8032e-10
TORIC_ELMASS_G = 9.1095e-28
TORIC_PTMASS_G = 1.6726e-24
TORIC_ELMCSQ_KEV = 511.0
TORIC_VLIGHT_CM_S = 2.9979e10


PointValue = Any


def _point_value(value: PointValue, point: np.ndarray) -> Any:
    """Evaluate a constant or a pointwise input provider."""

    return value(point) if callable(value) else value


@dataclass(frozen=True)
class ToricDieltnCoefficients:
    """Pointwise coefficients produced by the supported ``t4_dieltn`` path."""

    R: complex
    L: complex
    S: complex
    D: complex
    P: complex
    flr: ToricFLRCoefficients
    czi_fundamental: tuple[complex, ...]
    czi_second_harmonic: tuple[complex, ...]
    cfze: complex
    cdze: complex


@dataclass(frozen=True)
class ToricDieltnPointwiseEvaluator:
    """Pointwise wrapper for the local TORIC ``t4_dieltn`` response.

    Each field may be a constant or a callable receiving the physical point
    as ``numpy.array([R, Z])`` (or the full point supplied by the mesh).  This
    keeps the exact local response independent of Petra-M's variable system:
    a caller can bind these providers to equilibrium/interpolation data and
    then use the same evaluator from NumPy tests or an MFEM coefficient.

    The evaluator implements the collisionless Maxwellian subset only.  It
    does not infer a flux-coordinate metric from ``B``; the optional
    ``kperp_direction``/``reference_direction`` providers only define the
    local basis used to rotate the tensor.
    """

    omega: PointValue
    B: PointValue
    n_parallel: PointValue
    electron_temperature_ev: PointValue
    electron_density_m3: PointValue
    ion_temperatures_ev: PointValue
    ion_densities_m3: PointValue
    ion_masses_kg: PointValue
    ion_charges_e: PointValue
    kperp_direction: PointValue = None
    reference_direction: PointValue = None

    def __call__(self, point: Sequence[float]) -> tuple["ToricDieltnCoefficients", ToricLocalResponse]:
        point = np.asarray(point, dtype=float)
        return evaluate_toric_dieltn_response(
            omega=float(_point_value(self.omega, point)),
            B=np.asarray(_point_value(self.B, point), dtype=float),
            n_parallel=complex(_point_value(self.n_parallel, point)),
            electron_temperature_ev=float(
                _point_value(self.electron_temperature_ev, point)
            ),
            electron_density_m3=float(
                _point_value(self.electron_density_m3, point)
            ),
            ion_temperatures_ev=_point_value(self.ion_temperatures_ev, point),
            ion_densities_m3=_point_value(self.ion_densities_m3, point),
            ion_masses_kg=_point_value(self.ion_masses_kg, point),
            ion_charges_e=_point_value(self.ion_charges_e, point),
            kperp_direction=(
                None
                if self.kperp_direction is None
                else _point_value(self.kperp_direction, point)
            ),
            reference_direction=(
                None
                if self.reference_direction is None
                else _point_value(self.reference_direction, point)
            ),
        )


def _species(values: Sequence[float], name: str) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if result.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    return result


def _zeta_factor(zeta: complex, denominator: complex, *, complex_branch: bool) -> complex:
    """Return TORIC's ``-x Z(x*denominator)`` or its asymptotic limit."""

    argument = zeta * denominator
    if not complex_branch and abs(argument) > X_Z_ASYM:
        return 1.0 / denominator
    return -zeta * plasma_dispersion_zeta(argument)


def _electron_factors(xele: complex, *, complex_branch: bool) -> tuple[complex, complex]:
    if not complex_branch and xele.real > X_Z_ASYM:
        # t4_dieltn's real asymptotic branch sets both stored factors to one.
        return 1.0 + 0.0j, 1.0 + 0.0j
    if complex_branch:
        zeta, derivative = _plasma_dispersion_with_derivative(xele, X_Z_ASYM)
    else:
        zeta, derivative = _plasma_dispersion_with_derivative(xele.real, X_Z_ASYM)
    return -xele * zeta, xele * xele * derivative


def toric_tbroic_x0(
    x0: complex,
    *,
    n_parallel: complex,
    thermal_speed: float,
    qtorkz: float,
) -> complex:
    """Return TORIC ``tbroic``'s broadened inverse parallel scale.

    ``x0`` is ``1/(|N_parallel| v_t)`` in the real production branch.
    TORIC replaces it by ``x0*tau_m`` near a toroidal ion-cyclotron
    resonance.  The algebraically equivalent expression for ``tau_m`` below
    avoids cancellation when ``gamma_tor`` is small.
    """

    qtorkz = float(qtorkz)
    if qtorkz < 0.0:
        raise ValueError("toroidal qtorkz must be nonnegative")
    if qtorkz == 0.0:
        return complex(x0)
    if abs(complex(n_parallel).imag) > 0.0:
        raise ValueError(
            "TORIC iqtor broadening is defined for the real n_parallel branch"
        )
    signed_nparallel = float(complex(n_parallel).real)
    if signed_nparallel != 0.0:
        gamma_tor = float(complex(x0).real) * qtorkz / abs(signed_nparallel)
        tau_m = 2.0 / (np.sqrt(1.0 + 4.0 * gamma_tor) + 1.0)
        return complex(x0) * tau_m
    return complex(1.0 / np.sqrt(qtorkz * float(thermal_speed)))


def toric_dieltn_coefficients(
    *,
    omega: float,
    B: Array,
    n_parallel: complex,
    electron_temperature_ev: float,
    electron_density_m3: float,
    ion_temperatures_ev: Sequence[float],
    ion_densities_m3: Sequence[float],
    ion_masses_kg: Sequence[float],
    ion_charges_e: Sequence[int],
    include_flr: bool = True,
    production_constants: bool = False,
    toroidal_qtorkz: Sequence[Sequence[float]] | None = None,
) -> ToricDieltnCoefficients:
    """Evaluate the collisionless Maxwellian ``t4_dieltn`` coefficients.

    The returned ``R``/``L``/``P`` follow the TORIC source directly:

    ``R = 1 - wp_e²/(1-zce) - Σ wp_i²/(1+zci)``

    ``L = 1 - wp_e²/(1+zce) - Σ wp_i²*czi_fundamental``

    ``P = 1 - wp_e²*x_e²*Z'(x_e)``.

    Here ``zce=|Omega_e|/omega`` and ``zci=Omega_i/omega``.  The thermal
    resonant factors use the analytic complex plasma-dispersion function when
    ``n_parallel`` is complex.
    """

    if omega <= 0.0:
        raise ValueError("omega must be positive")
    B = np.asarray(B, dtype=float)
    if B.shape != (3,):
        raise ValueError("B must have shape (3,)")
    bmag = float(np.linalg.norm(B))
    if bmag <= 0.0:
        raise ValueError("B must be nonzero")
    if electron_temperature_ev <= 0.0 or electron_density_m3 < 0.0:
        raise ValueError("electron temperature must be positive and density nonnegative")

    ti = _species(ion_temperatures_ev, "ion_temperatures_ev")
    ni = _species(ion_densities_m3, "ion_densities_m3")
    mi = _species(ion_masses_kg, "ion_masses_kg")
    qi = _species(ion_charges_e, "ion_charges_e")
    if not (len(ti) == len(ni) == len(mi) == len(qi)):
        raise ValueError("ion arrays must have the same length")
    if np.any(ti <= 0.0) or np.any(ni < 0.0) or np.any(mi <= 0.0):
        raise ValueError("ion temperatures/masses must be positive and densities nonnegative")

    if toroidal_qtorkz is None:
        qtorkz = None
    else:
        qtorkz = np.asarray(toroidal_qtorkz, dtype=float)
        if qtorkz.shape != (len(ti), 2):
            raise ValueError("toroidal_qtorkz must have shape (nion, 2)")
        if np.any(~np.isfinite(qtorkz)) or np.any(qtorkz < 0.0):
            raise ValueError("toroidal_qtorkz must be finite and nonnegative")

    n_parallel = complex(n_parallel)
    complex_branch = abs(n_parallel.imag) > 0.0
    npar = n_parallel if complex_branch else complex(max(abs(n_parallel.real), ANPAR_MIN), 0.0)

    if production_constants:
        # Reproduce the historical constants and cgs initialization in
        # t4_mod_kinddef/t4_gloini.  This branch is required for a strict
        # end-to-end comparison with a production TORIC run; the ordinary SI
        # branch below remains useful for modern-CODATA standalone studies.
        density_unit = electron_density_m3 / 1.0e19
        temperature_kev = electron_temperature_ev / 1.0e3
        xompe2 = (
            4.0e13
            * np.pi
            * TORIC_ELCHAR_STATC**2
            / (TORIC_ELMASS_G * omega**2)
        )
        xomce = (
            1.0e4
            * TORIC_ELCHAR_STATC
            / (TORIC_ELMASS_G * TORIC_VLIGHT_CM_S * omega)
        )
        xbeta = xompe2 / (TORIC_ELMCSQ_KEV * xomce**2)
        omega_pe2 = xompe2 * density_unit
        zce = xomce * bmag
        beta_e = xbeta * density_unit * temperature_kev / (bmag * bmag)
        te_norm = np.sqrt(2.0 * temperature_kev / TORIC_ELMCSQ_KEV)
    else:
        omega_pe2 = electron_density_m3 * Q_E**2 / (EPS0 * M_E * omega**2)
        omega_ce = Q_E * bmag / M_E
        zce = omega_ce / omega
        # TORIC xbeta = xompe2/(elmcsq*xomce**2) converts to
        # mu0*n*T/B**2 in SI.  This is the pressure-to-magnetic-energy-density
        # ratio used by t4_gloini, not the often quoted 2*mu0*p/B**2.
        beta_e = (
            MU0
            * electron_density_m3
            * electron_temperature_ev
            * Q_E
            / (bmag * bmag)
        )
        te_norm = np.sqrt(
            2.0
            * electron_temperature_ev
            * Q_E
            / (M_E * LIGHT_SPEED**2)
        )
    xele = 1.0 / (npar * te_norm)
    cfze, cdze = _electron_factors(xele, complex_branch=complex_branch)

    R = 1.0 - omega_pe2 / (1.0 - zce)
    L = 1.0 - omega_pe2 / (1.0 + zce)
    czi_fundamental: list[complex] = []
    czi_second: list[complex] = []
    rho = beta_e / (1.0 - 2.0 * zce)
    lambda_i = beta_e / (1.0 + 2.0 * zce)
    lambda_e = beta_e * cfze

    for ion_index, (temp, dens, mass, charge) in enumerate(zip(ti, ni, mi, qi)):
        if production_constants:
            atomic_mass = (mass * 1.0e3) / TORIC_PTMASS_G
            ion_density_unit = dens / 1.0e19
            ion_temperature_kev = temp / 1.0e3
            xomph2 = TORIC_ELMASS_G * xompe2 / TORIC_PTMASS_G
            xomch = TORIC_ELMASS_G * xomce / TORIC_PTMASS_G
            zci = charge * xomch * bmag / atomic_mass
            omega_pi2 = (
                charge * charge * xomph2 * ion_density_unit / atomic_mass
            )
            beta_i = (
                xbeta
                * ion_density_unit
                * ion_temperature_kev
                / (bmag * bmag)
            )
            xvthsq = (
                TORIC_ELMASS_G
                * (2.0 / TORIC_ELMCSQ_KEV)
                / TORIC_PTMASS_G
            )
            vt_i = np.sqrt(
                xvthsq * ion_temperature_kev / atomic_mass
            )
        else:
            omega_ci = charge * Q_E * bmag / mass
            zci = omega_ci / omega
            omega_pi2 = (
                dens * (charge * Q_E) ** 2 / (EPS0 * mass * omega**2)
            )
            beta_i = MU0 * dens * temp * Q_E / (bmag * bmag)
            vt_i = np.sqrt(
                2.0 * temp * Q_E / (mass * LIGHT_SPEED**2)
            )
        x0 = 1.0 / (npar * vt_i)
        if qtorkz is None:
            x0_fundamental = x0
            x0_second = x0
        else:
            x0_fundamental = toric_tbroic_x0(
                x0,
                n_parallel=n_parallel,
                thermal_speed=vt_i,
                qtorkz=qtorkz[ion_index, 0],
            )
            x0_second = toric_tbroic_x0(
                x0,
                n_parallel=n_parallel,
                thermal_speed=vt_i,
                qtorkz=qtorkz[ion_index, 1],
            )

        czi1 = _zeta_factor(
            x0_fundamental,
            1.0 - zci,
            complex_branch=complex_branch,
        )
        czi_fundamental.append(complex(czi1))
        if include_flr:
            czi2 = _zeta_factor(
                x0_second,
                1.0 - 2.0 * zci,
                complex_branch=complex_branch,
            )
        else:
            czi2 = 0.0j
        czi_second.append(complex(czi2))

        R -= omega_pi2 / (1.0 + zci)
        L -= omega_pi2 * czi1
        rho += beta_i / (1.0 + 2.0 * zci)
        lambda_i += beta_i * czi2
        lambda_e += beta_i

    S = 0.5 * (R + L)
    D = 0.5 * (R - L)
    P = 1.0 - omega_pe2 * cdze
    flr = ToricFLRCoefficients(
        rho=complex(rho),
        lambda_i=complex(lambda_i),
        lambda_e=complex(lambda_e),
        xi_e=complex(beta_e * zce * cdze),
    )
    return ToricDieltnCoefficients(
        R=complex(R),
        L=complex(L),
        S=complex(S),
        D=complex(D),
        P=complex(P),
        flr=flr,
        czi_fundamental=tuple(czi_fundamental),
        czi_second_harmonic=tuple(czi_second),
        cfze=complex(cfze),
        cdze=complex(cdze),
    )


def evaluate_toric_dieltn_response(
    *,
    omega: float,
    B: Array,
    n_parallel: complex,
    electron_temperature_ev: float,
    electron_density_m3: float,
    ion_temperatures_ev: Sequence[float],
    ion_densities_m3: Sequence[float],
    ion_masses_kg: Sequence[float],
    ion_charges_e: Sequence[int],
    kperp_direction: Array | None = None,
    reference_direction: Array | None = None,
) -> tuple[ToricDieltnCoefficients, ToricLocalResponse]:
    """Return the TORIC local tensor and the rotated physical response."""

    coeffs = toric_dieltn_coefficients(
        omega=omega,
        B=B,
        n_parallel=n_parallel,
        electron_temperature_ev=electron_temperature_ev,
        electron_density_m3=electron_density_m3,
        ion_temperatures_ev=ion_temperatures_ev,
        ion_densities_m3=ion_densities_m3,
        ion_masses_kg=ion_masses_kg,
        ion_charges_e=ion_charges_e,
    )
    Q = local_field_aligned_basis(
        B,
        kperp_direction=kperp_direction,
        reference_direction=reference_direction,
    )
    K_local = stix_tensor(coeffs.S, coeffs.D, coeffs.P)
    response = ToricLocalResponse(
        K_local=K_local,
        K_physical=rotate_local_tensor(K_local, Q),
        Q=Q,
        flr=coeffs.flr,
    )
    return coeffs, response
