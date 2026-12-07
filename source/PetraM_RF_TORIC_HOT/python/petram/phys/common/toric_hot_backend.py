"""Runtime adapters for the Petra-M/TORIC local-hot backends.

The vendor Petra-M kinetic Maxwellian routine already evaluates the full local
hot tensor in the field-aligned basis.  This adapter gives that routine a
stable interface while the exact ``t4_dieltn`` coefficient translation is
being completed.  Keeping the import lazy allows the basis/root unit tests to
run without the optional Numba runtime.

The first adapter is intentionally named ``compatibility``: its tensor is not
claimed to be bitwise identical to TORIC's ``t4_dieltn`` implementation.  The
separate ``evaluate_toric_dieltn_backend`` entry point implements the
collisionless Maxwellian coefficient subset and is the controlled route for
complex local ``n_parallel`` values.  It still does not include TORIC's
toroidal broadening, collisions, or non-Maxwellian tail.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .toric_hot import (
    Array,
    ToricFLRCoefficients,
    ToricLocalResponse,
    local_field_aligned_basis,
    rotate_local_tensor,
)
from .toric_flr_coefficients import (
    cold_harmonic_flr_coefficients,
    hot_maxwellian_flr_coefficients,
)


@dataclass(frozen=True)
class MaxwellianHotInput:
    """SI inputs for the existing Petra-M Maxwellian hot evaluator."""

    omega: float
    B: Array
    ion_temperatures_ev: Sequence[float]
    ion_densities_m3: Sequence[float]
    ion_masses_kg: Sequence[float]
    ion_charges_e: Sequence[int]
    electron_temperature_ev: float
    electron_density_m3: float
    n_parallel: complex
    n_perpendicular: complex
    n_harmonics: int = 20
    use_hot_flr_coefficients: bool = False


def evaluate_compatibility_tensor(
    data: MaxwellianHotInput,
    *,
    kperp_direction: Optional[Array] = None,
    reference_direction: Optional[Array] = None,
) -> ToricLocalResponse:
    """Evaluate the local hot tensor and rotate it to the physical basis.

    The vendor routine currently accepts real normalized indices.  Complex
    local roots are therefore supported by the root module and diagnostics,
    but passing complex indices into this compatibility evaluator requires a
    later complex-valued kinetic backend.
    """

    if np.iscomplexobj(data.n_parallel) or np.iscomplexobj(data.n_perpendicular):
        if np.imag(data.n_parallel) != 0.0 or np.imag(data.n_perpendicular) != 0.0:
            raise NotImplementedError(
                "the compatibility Numba backend currently accepts real "
                "N_parallel/N_perp; use the complex-root diagnostics or the "
                "exact TORIC backend when it is enabled"
            )

    try:
        from .rf_dispersion_lkplasma_numba import epsilonr_pl_hot_std
    except ImportError as exc:  # pragma: no cover - depends on Petra runtime
        raise ImportError(
            "the compatibility hot backend requires the Petra-M Numba RF "
            "dependencies"
        ) from exc

    B = np.asarray(data.B, dtype=np.float64)
    K_local = epsilonr_pl_hot_std(
        float(data.omega),
        B,
        np.asarray(data.ion_temperatures_ev, dtype=np.float64),
        np.asarray(data.ion_densities_m3, dtype=np.float64),
        np.asarray(data.ion_masses_kg, dtype=np.float64),
        np.asarray(data.ion_charges_e, dtype=np.int32),
        float(data.electron_temperature_ev),
        float(data.electron_density_m3),
        float(np.real(data.n_parallel)),
        float(np.real(data.n_perpendicular)),
        int(data.n_harmonics),
        np.ones((len(data.ion_masses_kg) + 1, 8), dtype=np.int32),
        True,
    )
    Q = local_field_aligned_basis(
        B,
        kperp_direction=kperp_direction,
        reference_direction=reference_direction,
    )
    if data.use_hot_flr_coefficients:
        flr = hot_maxwellian_flr_coefficients(
            omega=data.omega,
            B=B,
            n_parallel=float(np.real(data.n_parallel)),
            electron_temperature_ev=data.electron_temperature_ev,
            electron_density_m3=data.electron_density_m3,
            ion_temperatures_ev=data.ion_temperatures_ev,
            ion_densities_m3=data.ion_densities_m3,
            ion_masses_kg=data.ion_masses_kg,
            ion_charges_e=data.ion_charges_e,
        )
    else:
        flr = cold_harmonic_flr_coefficients(
            omega=data.omega,
            B=B,
            electron_temperature_ev=data.electron_temperature_ev,
            electron_density_m3=data.electron_density_m3,
            ion_temperatures_ev=data.ion_temperatures_ev,
            ion_densities_m3=data.ion_densities_m3,
            ion_masses_kg=data.ion_masses_kg,
            ion_charges_e=data.ion_charges_e,
            n_perpendicular=data.n_perpendicular,
        )
    return ToricLocalResponse(
        K_local=np.asarray(K_local, dtype=np.complex128),
        K_physical=rotate_local_tensor(K_local, Q),
        Q=Q,
        flr=flr,
    )


def evaluate_toric_dieltn_backend(
    data: MaxwellianHotInput,
    *,
    kperp_direction: Optional[Array] = None,
    reference_direction: Optional[Array] = None,
):
    """Evaluate the supported collisionless Maxwellian ``t4_dieltn`` path.

    Unlike :func:`evaluate_compatibility_tensor`, this path accepts complex
    ``n_parallel`` and returns the local TORIC ``R,L,S,D,P`` coefficients
    alongside the rotated response.  It deliberately does not claim to
    include TORIC's toroidal broadening, collisions, or non-Maxwellian tail.
    """

    from .toric_dieltn import evaluate_toric_dieltn_response

    return evaluate_toric_dieltn_response(
        omega=data.omega,
        B=data.B,
        n_parallel=data.n_parallel,
        electron_temperature_ev=data.electron_temperature_ev,
        electron_density_m3=data.electron_density_m3,
        ion_temperatures_ev=data.ion_temperatures_ev,
        ion_densities_m3=data.ion_densities_m3,
        ion_masses_kg=data.ion_masses_kg,
        ion_charges_e=data.ion_charges_e,
        kperp_direction=kperp_direction,
        reference_direction=reference_direction,
    )
