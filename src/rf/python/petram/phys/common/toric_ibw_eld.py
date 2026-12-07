"""Independent TORIC-style electron Landau damping of ion Bernstein waves.

This module is a Cartesian/Python transcription of the local mathematics in
``t4_mod_ibweld``.  It takes already constructed physical coefficients and
does not read a TORIC solution, modal archive, boundary trace, or Schur map.
The result is the ``celdbw`` coefficient added to both ion-FLR branches in
the global weak operator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .toric_flr import approximate_flr_roots


@dataclass(frozen=True)
class ToricIBWELDDiagnostics:
    """Per-theta state returned by :func:`toric_ibw_eld_surface`."""

    flr_roots: np.ndarray
    ibw_hot_roots: np.ndarray
    qlbmax: np.ndarray
    status: np.ndarray
    converged: np.ndarray


def _scaled_modified_bessel(
    argument: complex, maximum_harmonic: int = 201
) -> tuple[np.ndarray, np.ndarray, int]:
    """Translate TORIC ``t4_cibess``.

    The returned arrays are ``exp(-z) I_n(z)`` and
    ``exp(-z) dI_n(z)/dz``.  Keeping the original recursion makes the ELD
    path independent of a SciPy/AMOS implementation and preserves TORIC's
    harmonic truncation decisions.
    """

    z = complex(argument)
    functions = np.zeros(maximum_harmonic + 1, dtype=np.complex128)
    derivatives = np.zeros_like(functions)
    modulus_one = abs(z.real) + abs(z.imag)
    if (
        modulus_one > 150.0
        or (z.real > 0.0 and z.imag > 70.0)
        or (z.real < -10.0 and modulus_one > 60.0)
    ):
        return functions, derivatives, -1
    if modulus_one < 1.0e-15:
        functions[0] = 1.0
        derivatives[1] = 0.5
        return functions, derivatives, 2

    if z.real > 0.0:
        recursion_argument = z
        highest = int(0.5 * modulus_one) + 21
        sign = 1.0
        tolerance = 1.0e-9
    else:
        recursion_argument = -z
        highest = int(2.5 * modulus_one) + 11
        sign = -1.0
        tolerance = 1.0e-15
    highest = min(highest, maximum_harmonic)

    ratio = 0.0j
    continued = 0.0j
    index = highest
    while True:
        continued = 1.0 + ratio * continued
        ratio = recursion_argument / (
            recursion_argument * ratio + 2.0 * index
        )
        index -= 1
        if index <= maximum_harmonic:
            derivatives[index] = ratio
        if index <= 0:
            break

    functions[0] = 1.0 / (1.0 + 2.0 * ratio * continued)
    nonzero_highest = highest
    for index in range(1, highest + 1):
        functions[index] = (
            sign * derivatives[index - 1] * functions[index - 1]
        )
        if abs(functions[index].real) + abs(functions[index].imag) > tolerance:
            nonzero_highest = index

    derivatives[nonzero_highest] = (
        nonzero_highest * functions[nonzero_highest] / z
    )
    for offset in range(1, nonzero_highest + 1):
        index = nonzero_highest - offset
        derivatives[index] = functions[index + 1] + index * functions[index] / z

    if z.real < 0.0:
        scale = np.exp(-2.0 * z)
        functions[: nonzero_highest + 1] *= scale
        derivatives[: nonzero_highest + 1] *= scale
    return functions, derivatives, nonzero_highest


def _eledir(
    nperp2: complex,
    *,
    nparallel_abs: float,
    epsilon_p: complex,
    qlbd: np.ndarray,
    homcy: np.ndarray,
    omega_pi2: np.ndarray,
    zci: np.ndarray,
    czi_fundamental: np.ndarray,
    czi_second: np.ndarray,
    maximum_harmonic: int,
) -> tuple[complex, complex, bool]:
    """Evaluate the quasi-electrostatic IBW dispersion relation."""

    nperp2 = complex(nperp2)
    nparallel2 = float(nparallel_abs) ** 2
    if nparallel2 != 0.0:
        electron = nparallel2 * epsilon_p / (nperp2 - epsilon_p)
        electron_derivative = -electron / (nperp2 - epsilon_p)
    else:
        electron = 0.0j
        electron_derivative = 0.0j

    value = complex(electron)
    derivative = complex(electron_derivative)
    for species in range(qlbd.size):
        larmor_argument = qlbd[species] * nperp2
        bessel, bessel_derivative, highest = _scaled_modified_bessel(
            larmor_argument, maximum_harmonic
        )
        if highest < 2:
            return value, derivative, False
        if highest >= maximum_harmonic:
            if abs(bessel[highest]) + abs(bessel[highest - 1]) > 1.0e-5:
                return value, derivative, False

        homcy2 = homcy[species] ** 2
        opcysq = omega_pi2[species] * homcy2
        qv1 = czi_fundamental[species] + 1.0 / (1.0 + zci[species])
        qv2 = czi_second[species] + 1.0 / (2.0 + zci[species])
        p_sum = bessel[0] + bessel[1] * qv1 + bessel[2] * qv2
        q_sum = (
            bessel_derivative[0]
            + bessel_derivative[1] * qv1
            + bessel_derivative[2] * qv2
        )
        for harmonic in range(highest, 2, -1):
            denominator = homcy2 - float(harmonic * harmonic)
            if abs(denominator) < 1.0e-9:
                denominator = 1.0e-9
            factor = 2.0 * homcy2 / denominator
            p_sum += bessel[harmonic] * factor
            q_sum += bessel_derivative[harmonic] * factor

        if abs(larmor_argument) == 0.0:
            return value, derivative, False
        ion = opcysq * (1.0 - p_sum) / larmor_argument
        ion_derivative = (
            opcysq
            * qlbd[species]
            * (
                (p_sum - 1.0) / larmor_argument
                + (p_sum - q_sum)
            )
            / larmor_argument
        )
        value += ion
        derivative += ion_derivative
    return value, derivative, True


def _newton_ibw_root(
    guesses: Sequence[complex],
    *,
    nparallel_abs: float,
    epsilon_p: complex,
    qlbd: np.ndarray,
    homcy: np.ndarray,
    omega_pi2: np.ndarray,
    zci: np.ndarray,
    czi_fundamental: np.ndarray,
    czi_second: np.ndarray,
    maximum_harmonic: int,
) -> tuple[complex, bool]:
    """Reproduce ``nsqibw``'s ordered Newton attempts."""

    first_guess = complex(guesses[0])
    for initial in guesses:
        root = complex(initial)
        previous_value = complex(1.0e9, 0.0)
        initial_ceiling = 100.0 * abs(previous_value)
        increases = -1
        last_modulus = 0.0
        for _ in range(20):
            value, derivative, valid = _eledir(
                root,
                nparallel_abs=nparallel_abs,
                epsilon_p=epsilon_p,
                qlbd=qlbd,
                homcy=homcy,
                omega_pi2=omega_pi2,
                zci=zci,
                czi_fundamental=czi_fundamental,
                czi_second=czi_second,
                maximum_harmonic=maximum_harmonic,
            )
            if not valid or abs(derivative) == 0.0:
                break
            old_modulus = last_modulus
            step = -value / derivative
            root += step
            last_modulus = abs(value)
            if last_modulus > old_modulus:
                increases += 1
            if increases >= 5 and last_modulus > initial_ceiling:
                break
            if abs(step) / (1.0 + abs(root)) <= 1.0e-3:
                if root.real > 0.0:
                    return root, True
                break
            previous_value = value
    return first_guess, False


def toric_ibw_eld_surface(
    *,
    nparallel: np.ndarray,
    epsilon_r: np.ndarray,
    epsilon_l: np.ndarray,
    epsilon_p: np.ndarray,
    rho: np.ndarray,
    lambda_i: np.ndarray,
    lambda_e: np.ndarray,
    xi_e: np.ndarray,
    qlbd: np.ndarray,
    homcy: np.ndarray,
    omega_pi2: np.ndarray,
    zci: np.ndarray,
    czi_fundamental: np.ndarray,
    czi_second: np.ndarray,
    xcyc_fundamental: np.ndarray,
    largest_larmor_species: int,
    lowest_cyclotron_species: int,
    hydrogen_plasma_ratio: float,
    previous_surface_roots: np.ndarray | None = None,
    maximum_harmonic: int = 201,
    up_down_symmetric: bool = True,
) -> tuple[np.ndarray, ToricIBWELDDiagnostics]:
    """Compute one mode's independent ``celdbw(theta)``.

    Arrays indexed only by theta have shape ``(ntheta,)``.  Species/theta
    arrays have shape ``(nspecies, ntheta)``.  ``previous_surface_roots`` is
    optional and is only an initial guess; the output is always checked by
    the local dispersion relation.
    """

    nparallel = np.asarray(nparallel, dtype=float)
    ntheta = nparallel.size
    theta_arrays = [
        np.asarray(value, dtype=np.complex128)
        for value in (
            epsilon_r,
            epsilon_l,
            epsilon_p,
            rho,
            lambda_i,
            lambda_e,
            xi_e,
        )
    ]
    if any(value.shape != (ntheta,) for value in theta_arrays):
        raise ValueError("all dielectric arrays must have shape (ntheta,)")
    epsilon_r, epsilon_l, epsilon_p, rho, lambda_i, lambda_e, xi_e = theta_arrays
    qlbd = np.asarray(qlbd, dtype=float)
    homcy = np.asarray(homcy, dtype=float)
    zci = np.asarray(zci, dtype=float)
    czi_fundamental = np.asarray(czi_fundamental, dtype=np.complex128)
    czi_second = np.asarray(czi_second, dtype=np.complex128)
    xcyc_fundamental = np.asarray(xcyc_fundamental, dtype=float)
    species_shape = qlbd.shape
    if len(species_shape) != 2 or species_shape[1] != ntheta:
        raise ValueError("species arrays must have shape (nspecies, ntheta)")
    for value in (homcy, zci, czi_fundamental, czi_second, xcyc_fundamental):
        if value.shape != species_shape:
            raise ValueError("inconsistent species/theta array shape")
    omega_pi2 = np.asarray(omega_pi2, dtype=float)
    if omega_pi2.shape != (species_shape[0],):
        raise ValueError("omega_pi2 must have shape (nspecies,)")

    if previous_surface_roots is not None:
        previous_surface_roots = np.asarray(
            previous_surface_roots, dtype=np.complex128
        )
        if previous_surface_roots.shape != (ntheta,):
            raise ValueError("previous_surface_roots must have shape (ntheta,)")

    half_count = ntheta // 2 + 1 if up_down_symmetric else ntheta
    celdbw = np.zeros(ntheta, dtype=np.complex128)
    roots = np.zeros((ntheta, 3), dtype=np.complex128)
    hot_roots = np.zeros(ntheta, dtype=np.complex128)
    qlbmax = np.zeros(ntheta, dtype=float)
    status = np.zeros(ntheta, dtype=np.int64)
    converged = np.zeros(ntheta, dtype=bool)

    for theta_index in range(half_count):
        S = 0.5 * (epsilon_r[theta_index] + epsilon_l[theta_index])
        dispersion = approximate_flr_roots(
            nparallel[theta_index] ** 2,
            epsilon_r[theta_index],
            epsilon_l[theta_index],
            S,
            epsilon_p[theta_index],
            rho[theta_index],
            lambda_i[theta_index],
            jobflr=2,
            lambda_e=lambda_e[theta_index],
            xi_e=xi_e[theta_index],
            hydrogen_plasma_ratio=hydrogen_plasma_ratio,
        )
        roots[theta_index] = (
            dispersion["fw"],
            dispersion["sw"],
            dispersion["bw"],
        )
        bw_root = complex(dispersion["bw"])
        if bw_root.real <= 0.0:
            status[theta_index] = 0
            continue
        qlbmax[theta_index] = (
            qlbd[largest_larmor_species, theta_index] * bw_root.real
        )
        status[theta_index] = 1
        if homcy[lowest_cyclotron_species, theta_index] < 0.99:
            status[theta_index] = -9
            continue
        if qlbmax[theta_index] <= 0.051:
            status[theta_index] = -8
            continue
        if abs(roots[theta_index, 0].imag) > abs(bw_root.imag):
            status[theta_index] = -7
            continue

        near_fundamental_factor = None
        for species in range(species_shape[0]):
            xcyc = xcyc_fundamental[species, theta_index]
            if abs(xcyc) < 2.5 and xcyc > 0.0:
                status[theta_index] = 2
                near_fundamental_factor = (xcyc / 2.5) ** 2
                break

        guesses: list[complex] = []
        if previous_surface_roots is not None:
            candidate = previous_surface_roots[theta_index]
            if candidate != 0.0:
                guesses.append(complex(candidate))
        if theta_index > 0 and converged[theta_index - 1]:
            guesses.append(complex(hot_roots[theta_index - 1]))
        guesses.append(bw_root)
        root, success = _newton_ibw_root(
            guesses,
            nparallel_abs=abs(nparallel[theta_index]),
            epsilon_p=epsilon_p[theta_index],
            qlbd=qlbd[:, theta_index],
            homcy=homcy[:, theta_index],
            omega_pi2=omega_pi2,
            zci=zci[:, theta_index],
            czi_fundamental=czi_fundamental[:, theta_index],
            czi_second=czi_second[:, theta_index],
            maximum_harmonic=maximum_harmonic,
        )
        hot_roots[theta_index] = root
        converged[theta_index] = success
        if success:
            damping = (
                S / (root - epsilon_p[theta_index])
            ).imag * np.exp(
                -0.2 / (qlbmax[theta_index] - 0.05) ** 2 + 0.001
            )
            if damping > 0.0:
                success = False
                converged[theta_index] = False
        if not success:
            if theta_index > 0:
                damping = celdbw[theta_index - 1].imag
            else:
                damping = 0.0
                status[theta_index] = 0
        if near_fundamental_factor is not None:
            hsq = near_fundamental_factor
            damping *= (2.0 - hsq) * np.exp(1.0 - 1.0 / hsq)
        celdbw[theta_index] = 1j * damping

    if up_down_symmetric:
        for theta_index in range(1, ntheta // 2):
            mirror = ntheta - theta_index
            celdbw[mirror] = celdbw[theta_index]
            roots[mirror] = roots[theta_index]
            hot_roots[mirror] = hot_roots[theta_index]
            qlbmax[mirror] = qlbmax[theta_index]
            status[mirror] = status[theta_index]
            converged[mirror] = converged[theta_index]

    return celdbw, ToricIBWELDDiagnostics(
        flr_roots=roots,
        ibw_hot_roots=hot_roots,
        qlbmax=qlbmax,
        status=status,
        converged=converged,
    )


__all__ = [
    "ToricIBWELDDiagnostics",
    "toric_ibw_eld_surface",
]
