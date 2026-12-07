"""TORIC hot-material channel algebra and exact modal weak operator.

The local audit state is channel-major,

``X = (E, G_eta, G_psi)``,

where every entry is a three-component vector in TORIC's local
``(psi, eta, parallel)`` basis.  Thus the local material matrix is 9-by-9.
The derivative constraints that define ``G_eta`` and ``G_psi`` remain in the
sparse mixed finite-element system; this module only builds its energy block.

TTMP and mixed-electron terms can be represented directly by this 9-channel
local kernel.  TORIC's FLR radial weak form cross-contracts test and trial
poloidal multipliers, so its production representation is instead the exact
6-channel full modal matrix returned by
``build_toric_poloidal_hot_modal_kernel``.  The 6 channels are
``(E_component, dE_component/dpsi)`` for three local vector components; the
poloidal derivatives are applied exactly in modal space.

The signs match ``t4_operev``: the zero-order R/L/P dielectric is subtracted,
while ion-FLR, TTMP, and mixed-electron terms are added.  To reproduce TORIC's
theta-coordinate matrix, pass ``coefficient_measure=trjac``.  For the full
modal kernel the theta-dependent measure must be included here, before the
test-mode transform; its outer Galerkin bridge then uses only constant
``dtheta*dpsi`` weights.  The trial-mode-only local kernel may instead keep a
theta-dependent physical-volume measure in the outer pointwise quadrature.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .toric_poloidal_spectral import (
    ToricPoloidalModalKernel,
    ToricPoloidalSpectralKernel,
)
from .toric_rotdiv import toric_copflr
from .toric_ttmp_weak_form import (
    toric_channel_matrices_to_dense,
    toric_mixed_electron_channel_matrices,
    toric_ttmp_channel_matrices,
)


_CIRCULAR = np.asarray(
    ([1.0, 1.0j, 0.0], [1.0, -1.0j, 0.0]), dtype=np.complex128
)


@dataclass(frozen=True)
class ToricPoloidalBandedModalKernel:
    """Sparse list of retained six-channel poloidal modal blocks.

    ``blocks[p]`` is the matrix coupling trial mode ``trial_indices[p]`` to
    test mode ``test_indices[p]``.  Keeping the modal pairs explicitly avoids
    constructing the dense ``nmodes**2`` tensor before applying a bandwidth
    mask.  This representation is intended for direct sparse finite-element
    assembly and for matrix-free modal contractions.
    """

    theta: np.ndarray
    modes: np.ndarray
    test_indices: np.ndarray
    trial_indices: np.ndarray
    blocks: np.ndarray
    bandwidth: int
    component: str

    def __post_init__(self):
        theta = np.asarray(self.theta, dtype=float)
        modes = np.asarray(self.modes, dtype=int)
        test = np.asarray(self.test_indices, dtype=np.int64)
        trial = np.asarray(self.trial_indices, dtype=np.int64)
        blocks = np.asarray(self.blocks, dtype=np.complex128)
        # Reuse the authoritative periodic-grid and anti-aliasing checks.
        ToricPoloidalSpectralKernel(
            theta,
            modes,
            np.zeros((modes.size, theta.size, 1, 1), dtype=np.complex128),
        )
        if test.ndim != 1 or trial.ndim != 1 or test.shape != trial.shape:
            raise ValueError("test_indices and trial_indices must be equal 1-D arrays")
        if blocks.shape != (test.size, 6, 6):
            raise ValueError(f"blocks must have shape {(test.size, 6, 6)}")
        if np.any(test < 0) or np.any(test >= modes.size):
            raise ValueError("test_indices contains an out-of-range index")
        if np.any(trial < 0) or np.any(trial >= modes.size):
            raise ValueError("trial_indices contains an out-of-range index")
        bandwidth = int(self.bandwidth)
        if bandwidth < 0:
            raise ValueError("bandwidth must be non-negative")
        if np.any(np.abs(modes[test] - modes[trial]) > bandwidth):
            raise ValueError("a retained modal pair exceeds bandwidth")
        pairs = np.stack((test, trial), axis=1)
        if pairs.size and np.unique(pairs, axis=0).shape[0] != pairs.shape[0]:
            raise ValueError("retained modal pairs must be unique")
        if not np.isfinite(blocks).all():
            raise ValueError("blocks contains non-finite values")
        object.__setattr__(self, "theta", theta)
        object.__setattr__(self, "modes", modes)
        object.__setattr__(self, "test_indices", test)
        object.__setattr__(self, "trial_indices", trial)
        object.__setattr__(self, "blocks", blocks)
        object.__setattr__(self, "bandwidth", bandwidth)
        object.__setattr__(self, "component", str(self.component))

    def apply_modal(self, modal_field):
        """Apply retained blocks without materializing a dense modal tensor."""

        modal_field = np.asarray(modal_field, dtype=np.complex128)
        expected = (self.modes.size, 6)
        if modal_field.shape != expected:
            raise ValueError(f"modal_field must have shape {expected}")
        result = np.zeros(expected, dtype=np.complex128)
        action = np.einsum("pij,pj->pi", self.blocks, modal_field[self.trial_indices])
        np.add.at(result, self.test_indices, action)
        return result

    def to_dense(self):
        """Return the audit-only ``(test,6,trial,6)`` dense tensor."""

        result = np.zeros(
            (self.modes.size, 6, self.modes.size, 6), dtype=np.complex128
        )
        result[self.test_indices, :, self.trial_indices, :] = self.blocks
        return result


def _finite_array(value, shape, name, *, dtype=np.complex128):
    value = np.asarray(value, dtype=dtype)
    if value.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} contains non-finite values")
    return value


def toric_local_dielectric(epsilon_R, epsilon_L, epsilon_P):
    """Return TORIC's local ``(psi,eta,parallel)`` dielectric tensor."""

    epsilon_s = 0.5 * (complex(epsilon_R) + complex(epsilon_L))
    epsilon_d = 0.5 * (complex(epsilon_R) - complex(epsilon_L))
    return np.asarray(
        (
            (epsilon_s, -1.0j * epsilon_d, 0.0j),
            (1.0j * epsilon_d, epsilon_s, 0.0j),
            (0.0j, 0.0j, complex(epsilon_P)),
        ),
        dtype=np.complex128,
    )


def toric_raw_ctj_to_branches(raw_ctj):
    """Map raw ``ctjflr(plus/minus,channel)`` to TORIC circular branches."""

    raw = _finite_array(raw_ctj, (2, 3), "raw_ctj")
    branches = np.zeros((2, 3, 3, 3), dtype=np.complex128)
    for polarization in range(2):
        for channel in range(3):
            branches[polarization, 0, :, channel] = (
                raw[polarization, channel] * _CIRCULAR[polarization]
            )
    return branches


def toric_flr_channel_matrices(
    raw_ctj,
    lambda_i,
    rho,
    *,
    celdbw=0.0j,
    coefficient_measure=1.0,
    Q=None,
):
    r"""Return ion-FLR/IBW matrices by test/trial derivative channel.

    For circular branch :math:`s=+,-`,

    .. math::

       K^{ab}_s = {J\over2}(c_s+c_{eld}) A_{s,a}^\dagger A_{s,b}.

    ``Q`` maps local vector components to physical components.  Leaving it
    unset returns the local-coordinate matrix used by the ring spectral
    kernel.
    """

    branches = toric_raw_ctj_to_branches(raw_ctj)
    if Q is None:
        Q = np.eye(3)
    Q = _finite_array(Q, (3, 3), "Q")
    coefficients = np.asarray(
        [complex(lambda_i) + complex(celdbw), complex(rho) + complex(celdbw)],
        dtype=np.complex128,
    )
    measure = complex(coefficient_measure)
    if not np.isfinite(coefficients).all() or not np.isfinite(measure):
        raise ValueError("FLR coefficients and measure must be finite")

    channels = np.zeros((3, 3, 3, 3), dtype=np.complex128)
    for polarization in range(2):
        mapped = np.asarray(
            [branches[polarization, :, :, channel] @ Q.T for channel in range(3)]
        )
        alpha = 0.5 * measure * coefficients[polarization]
        for test_channel in range(3):
            for trial_channel in range(3):
                channels[test_channel, trial_channel] += alpha * (
                    np.conjugate(mapped[test_channel]).T @ mapped[trial_channel]
                )
    return channels


def toric_hot_channel_matrices(
    *,
    raw_ctj,
    corote,
    lambda_i,
    rho,
    clbe,
    cxie,
    akparn,
    akparm,
    epsilon_R=None,
    epsilon_L=None,
    epsilon_P=None,
    celdbw=0.0j,
    coefficient_measure=1.0,
    Q=None,
):
    """Return signed zero-order, FLR, TTMP, mixed, and total channel blocks."""

    measure = complex(coefficient_measure)
    if abs(measure.imag) > 0.0:
        raise ValueError("coefficient_measure must be real")
    measure = float(measure.real)
    flr = toric_flr_channel_matrices(
        raw_ctj,
        lambda_i,
        rho,
        celdbw=celdbw,
        coefficient_measure=measure,
        Q=Q,
    )
    ttmp = toric_ttmp_channel_matrices(
        corote, clbe, measure, Q=Q
    )
    mixed = toric_mixed_electron_channel_matrices(
        corote, cxie, akparn, akparm, measure, Q=Q
    )
    zero_order = np.zeros_like(flr)
    supplied = (epsilon_R is not None, epsilon_L is not None, epsilon_P is not None)
    if any(supplied) and not all(supplied):
        raise ValueError("epsilon_R, epsilon_L, and epsilon_P must be supplied together")
    if all(supplied):
        dielectric = toric_local_dielectric(epsilon_R, epsilon_L, epsilon_P)
        if Q is not None:
            basis = _finite_array(Q, (3, 3), "Q")
            dielectric = basis @ dielectric @ basis.T
        zero_order[0, 0] = -measure * dielectric
    total = zero_order + flr + ttmp + mixed
    return {
        "zero_order": zero_order,
        "flr": flr,
        "ttmp": ttmp,
        "mixed_electron": mixed,
        "total": total,
    }


def _mode_theta_array(value, nmodes, ntheta, name):
    value = np.asarray(value, dtype=np.complex128)
    if value.ndim == 0:
        value = np.full((nmodes, ntheta), value, dtype=np.complex128)
    elif value.shape == (ntheta,):
        value = np.broadcast_to(value[None, :], (nmodes, ntheta)).copy()
    elif value.shape != (nmodes, ntheta):
        raise ValueError(
            f"{name} must be scalar or have shape {(ntheta,)} or {(nmodes, ntheta)}"
        )
    if not np.isfinite(value).all():
        raise ValueError(f"{name} contains non-finite values")
    return value


def build_toric_poloidal_hot_kernel(
    theta,
    modes,
    *,
    raw_ctj,
    corote,
    lambda_i,
    rho,
    clbe,
    cxie,
    akparn,
    akparm,
    epsilon_R=None,
    epsilon_L=None,
    epsilon_P=None,
    celdbw=None,
    ibw_landau_enabled=False,
    coefficient_measure=1.0,
    Q=None,
    return_components=False,
):
    """Build the complete 9-channel trial-mode-dependent ring kernel.

    Mode-dependent scalar inputs accept shape ``(nmodes,ntheta)``.  Geometry
    inputs ``raw_ctj``, ``corote``, and optional ``Q`` are theta-only.  When
    ``ibw_landau_enabled`` is true, omitting ``celdbw`` is an error rather
    than silently dropping TORIC's IBW electron Landau term.
    """

    theta = np.asarray(theta, dtype=float)
    modes = np.asarray(modes, dtype=int)
    nmodes = modes.size
    ntheta = theta.size
    raw_ctj = _finite_array(raw_ctj, (ntheta, 2, 3), "raw_ctj")
    corote = _finite_array(corote, (ntheta, 2, 3), "corote")
    if Q is not None:
        Q = _finite_array(Q, (ntheta, 3, 3), "Q")
    if celdbw is None:
        if ibw_landau_enabled:
            raise ValueError(
                "celdbw is required when ibw_landau_enabled=True"
            )
        celdbw = 0.0j

    scalar_names = {
        "lambda_i": lambda_i,
        "rho": rho,
        "clbe": clbe,
        "cxie": cxie,
        "akparn": akparn,
        "akparm": akparm,
        "celdbw": celdbw,
        "coefficient_measure": coefficient_measure,
    }
    supplied_epsilon = (
        epsilon_R is not None,
        epsilon_L is not None,
        epsilon_P is not None,
    )
    if any(supplied_epsilon) and not all(supplied_epsilon):
        raise ValueError("epsilon_R, epsilon_L, and epsilon_P must be supplied together")
    if all(supplied_epsilon):
        scalar_names.update(
            epsilon_R=epsilon_R, epsilon_L=epsilon_L, epsilon_P=epsilon_P
        )
    arrays = {
        name: _mode_theta_array(value, nmodes, ntheta, name)
        for name, value in scalar_names.items()
    }
    if np.max(np.abs(arrays["coefficient_measure"].imag)) > 0.0:
        raise ValueError("coefficient_measure must be real")

    component_names = (
        "zero_order", "flr", "ttmp", "mixed_electron", "total"
    )
    components = {
        name: np.zeros((nmodes, ntheta, 9, 9), dtype=np.complex128)
        for name in component_names
    }
    for mode_index in range(nmodes):
        for theta_index in range(ntheta):
            kwargs = {
                name: value[mode_index, theta_index]
                for name, value in arrays.items()
            }
            point = toric_hot_channel_matrices(
                raw_ctj=raw_ctj[theta_index],
                corote=corote[theta_index],
                Q=None if Q is None else Q[theta_index],
                **kwargs,
            )
            for name in component_names:
                components[name][mode_index, theta_index] = (
                    toric_channel_matrices_to_dense(point[name])
                )
    kernel = ToricPoloidalSpectralKernel(
        theta, modes, components["total"]
    )
    if return_components:
        return kernel, components
    return kernel


def toric_radial_state_embedding(mode):
    """Map six ``(component,function/radial)`` values into nine channels."""

    result = np.zeros((9, 6), dtype=np.complex128)
    for component in range(3):
        function = 2 * component
        derivative = function + 1
        result[component, function] = 1.0
        result[3 + component, function] = complex(mode)
        result[6 + component, derivative] = 1.0
    return result


def _collapse_nine_channel_galerkin(matrix, modes):
    modes = np.asarray(modes, dtype=int)
    expected = (modes.size, 9, modes.size, 9)
    matrix = _finite_array(matrix, expected, "nine-channel Galerkin matrix")
    result = np.zeros((modes.size, 6, modes.size, 6), dtype=np.complex128)
    embeddings = [toric_radial_state_embedding(mode) for mode in modes]
    for test_index, left in enumerate(embeddings):
        for trial_index, right in enumerate(embeddings):
            result[test_index, :, trial_index, :] = (
                np.conjugate(left).T
                @ matrix[test_index, :, trial_index, :]
                @ right
            )
    return result


def toric_flr_modal_matrix(
    theta,
    modes,
    *,
    raw_ctj,
    lambda_i,
    rho,
    celdbw,
    coefficient_measure=1.0,
):
    """Return TORIC's literal FLR matrix in six radial-state channels."""

    theta = np.asarray(theta, dtype=float)
    modes = np.asarray(modes, dtype=int)
    nmodes = modes.size
    ntheta = theta.size
    raw_ctj = _finite_array(raw_ctj, (ntheta, 2, 3), "raw_ctj")
    lambda_i = _mode_theta_array(lambda_i, nmodes, ntheta, "lambda_i")
    rho = _mode_theta_array(rho, nmodes, ntheta, "rho")
    celdbw = _mode_theta_array(celdbw, nmodes, ntheta, "celdbw")
    measure = _mode_theta_array(
        coefficient_measure, nmodes, ntheta, "coefficient_measure"
    )
    if np.max(np.abs(measure.imag)) > 0.0:
        raise ValueError("coefficient_measure must be real")

    scalar = np.zeros((2, nmodes, ntheta, 3, 3), dtype=np.complex128)
    for polarization, coefficient in enumerate(
        (lambda_i + celdbw, rho + celdbw)
    ):
        left = np.conjugate(raw_ctj[:, polarization, :, None])
        right = raw_ctj[:, polarization, None, :]
        scalar[polarization] = (
            0.5 * measure[:, :, None, None] * coefficient[:, :, None, None]
            * left[None, :, :, :] * right[None, :, :, :]
        )
    spectrum = np.fft.fft(scalar, axis=2) / ntheta
    result = np.zeros((nmodes, 6, nmodes, 6), dtype=np.complex128)
    for test_index, test_mode in enumerate(modes):
        for trial_index, trial_mode in enumerate(modes):
            harmonic = int(test_mode - trial_mode) % ntheta
            cop = toric_copflr(
                spectrum[0, trial_index, harmonic],
                spectrum[1, trial_index, harmonic],
                int(test_mode),
                int(trial_mode),
            )
            for test_component in range(2):
                for trial_component in range(2):
                    if test_component == trial_component:
                        block = cop[0]
                    elif (test_component, trial_component) == (0, 1):
                        block = cop[1]
                    else:
                        block = -cop[1]
                    for test_derivative in range(2):
                        for trial_derivative in range(2):
                            row = 2 * test_component + test_derivative
                            column = 2 * trial_component + trial_derivative
                            result[test_index, row, trial_index, column] = block[
                                test_derivative, trial_derivative
                            ]
    return result


def build_toric_poloidal_hot_banded_modal_kernel(
    theta,
    modes,
    *,
    bandwidth,
    component="total",
    raw_ctj,
    corote,
    lambda_i,
    rho,
    clbe,
    cxie,
    akparn,
    akparm,
    epsilon_R=None,
    epsilon_L=None,
    epsilon_P=None,
    celdbw=None,
    ibw_landau_enabled=False,
    coefficient_measure=1.0,
):
    """Build one TORIC hot component directly on retained modal pairs.

    This is algebraically identical to building the dense modal kernel and
    then applying ``abs(m_test-m_trial) <= bandwidth``.  Unlike that audit
    path, the omitted pairs are never allocated or contracted.  ``component``
    may be ``zero_order``, ``flr``, ``ttmp``, ``mixed_electron``, or ``total``.

    The implementation deliberately processes one trial mode at a time.  Its
    temporary storage is therefore ``O(ntheta * 9**2)`` and its retained
    output is ``O(nmodes * bandwidth * 6**2)``, rather than
    ``O(nmodes**2 * 6**2)``.
    """

    theta = np.asarray(theta, dtype=float)
    modes = np.asarray(modes, dtype=int)
    nmodes = modes.size
    ntheta = theta.size
    bandwidth = int(bandwidth)
    valid_components = {
        "zero_order", "flr", "ttmp", "mixed_electron", "total"
    }
    if component not in valid_components:
        raise ValueError(
            f"component must be one of {sorted(valid_components)}, got {component!r}"
        )
    if bandwidth < 0:
        raise ValueError("bandwidth must be non-negative")
    # The constructor performs the same theta-grid, mode-uniqueness, and
    # Fourier anti-aliasing checks as the dense reference implementation.
    ToricPoloidalSpectralKernel(
        theta,
        modes,
        np.zeros((nmodes, ntheta, 1, 1), dtype=np.complex128),
    )
    raw_ctj = _finite_array(raw_ctj, (ntheta, 2, 3), "raw_ctj")
    corote = _finite_array(corote, (ntheta, 2, 3), "corote")
    if celdbw is None:
        if ibw_landau_enabled:
            raise ValueError("celdbw is required when ibw_landau_enabled=True")
        celdbw = 0.0j

    scalar_names = {
        "lambda_i": lambda_i,
        "rho": rho,
        "clbe": clbe,
        "cxie": cxie,
        "akparn": akparn,
        "akparm": akparm,
        "celdbw": celdbw,
        "coefficient_measure": coefficient_measure,
    }
    supplied_epsilon = (
        epsilon_R is not None,
        epsilon_L is not None,
        epsilon_P is not None,
    )
    if any(supplied_epsilon) and not all(supplied_epsilon):
        raise ValueError("epsilon_R, epsilon_L, and epsilon_P must be supplied together")
    if all(supplied_epsilon):
        scalar_names.update(
            epsilon_R=epsilon_R, epsilon_L=epsilon_L, epsilon_P=epsilon_P
        )
    arrays = {
        name: _mode_theta_array(value, nmodes, ntheta, name)
        for name, value in scalar_names.items()
    }
    if np.max(np.abs(arrays["coefficient_measure"].imag)) > 0.0:
        raise ValueError("coefficient_measure must be real")

    local_names = ("zero_order", "ttmp", "mixed_electron")
    include_local = component in local_names or component == "total"
    include_flr = component in ("flr", "total")
    embeddings = [toric_radial_state_embedding(mode) for mode in modes]
    test_indices = []
    trial_indices = []
    retained_blocks = []

    for trial_index, trial_mode in enumerate(modes):
        selected_tests = np.flatnonzero(
            np.abs(modes - int(trial_mode)) <= bandwidth
        )
        local_fourier = None
        if include_local:
            local_theta = np.zeros((ntheta, 9, 9), dtype=np.complex128)
            for theta_index in range(ntheta):
                kwargs = {
                    name: value[trial_index, theta_index]
                    for name, value in arrays.items()
                }
                point = toric_hot_channel_matrices(
                    raw_ctj=raw_ctj[theta_index],
                    corote=corote[theta_index],
                    **kwargs,
                )
                if component == "total":
                    channels = (
                        point["zero_order"]
                        + point["ttmp"]
                        + point["mixed_electron"]
                    )
                else:
                    channels = point[component]
                local_theta[theta_index] = toric_channel_matrices_to_dense(channels)
            local_fourier = np.fft.fft(local_theta, axis=0) / ntheta

        flr_spectrum = None
        if include_flr:
            flr_scalar = np.zeros((2, ntheta, 3, 3), dtype=np.complex128)
            coefficients = (
                arrays["lambda_i"][trial_index] + arrays["celdbw"][trial_index],
                arrays["rho"][trial_index] + arrays["celdbw"][trial_index],
            )
            trial_measure = arrays["coefficient_measure"][trial_index]
            for polarization, coefficient in enumerate(coefficients):
                left = np.conjugate(raw_ctj[:, polarization, :, None])
                right = raw_ctj[:, polarization, None, :]
                flr_scalar[polarization] = (
                    0.5
                    * trial_measure[:, None, None]
                    * coefficient[:, None, None]
                    * left
                    * right
                )
            flr_spectrum = np.fft.fft(flr_scalar, axis=1) / ntheta

        for test_index in selected_tests:
            test_mode = int(modes[test_index])
            harmonic = (test_mode - int(trial_mode)) % ntheta
            block = np.zeros((6, 6), dtype=np.complex128)
            if local_fourier is not None:
                block += (
                    np.conjugate(embeddings[test_index]).T
                    @ local_fourier[harmonic]
                    @ embeddings[trial_index]
                )
            if flr_spectrum is not None:
                cop = toric_copflr(
                    flr_spectrum[0, harmonic],
                    flr_spectrum[1, harmonic],
                    test_mode,
                    int(trial_mode),
                )
                for test_component in range(2):
                    for trial_component in range(2):
                        if test_component == trial_component:
                            flr_block = cop[0]
                        elif (test_component, trial_component) == (0, 1):
                            flr_block = cop[1]
                        else:
                            flr_block = -cop[1]
                        row = slice(2 * test_component, 2 * test_component + 2)
                        column = slice(2 * trial_component, 2 * trial_component + 2)
                        block[row, column] += flr_block
            test_indices.append(int(test_index))
            trial_indices.append(int(trial_index))
            retained_blocks.append(block)

    return ToricPoloidalBandedModalKernel(
        theta=theta,
        modes=modes,
        test_indices=np.asarray(test_indices, dtype=np.int64),
        trial_indices=np.asarray(trial_indices, dtype=np.int64),
        blocks=np.asarray(retained_blocks, dtype=np.complex128),
        bandwidth=bandwidth,
        component=component,
    )


def build_toric_poloidal_hot_modal_kernel(
    theta,
    modes,
    *,
    raw_ctj,
    corote,
    lambda_i,
    rho,
    clbe,
    cxie,
    akparn,
    akparm,
    epsilon_R=None,
    epsilon_L=None,
    epsilon_P=None,
    celdbw=None,
    ibw_landau_enabled=False,
    coefficient_measure=1.0,
    return_components=False,
):
    """Build the exact signed TORIC hot weak operator in full modal space."""

    if celdbw is None and ibw_landau_enabled:
        raise ValueError("celdbw is required when ibw_landau_enabled=True")
    if celdbw is None:
        celdbw = 0.0j
    local_kernel, local = build_toric_poloidal_hot_kernel(
        theta,
        modes,
        raw_ctj=raw_ctj,
        corote=corote,
        lambda_i=lambda_i,
        rho=rho,
        clbe=clbe,
        cxie=cxie,
        akparn=akparn,
        akparm=akparm,
        epsilon_R=epsilon_R,
        epsilon_L=epsilon_L,
        epsilon_P=epsilon_P,
        celdbw=celdbw,
        ibw_landau_enabled=ibw_landau_enabled,
        coefficient_measure=coefficient_measure,
        return_components=True,
    )
    del local_kernel
    components = {}
    for name in ("zero_order", "ttmp", "mixed_electron"):
        galerkin = ToricPoloidalSpectralKernel(
            theta, modes, local[name]
        ).galerkin_matrix()
        components[name] = _collapse_nine_channel_galerkin(galerkin, modes)
    components["flr"] = toric_flr_modal_matrix(
        theta,
        modes,
        raw_ctj=raw_ctj,
        lambda_i=lambda_i,
        rho=rho,
        celdbw=celdbw,
        coefficient_measure=coefficient_measure,
    )
    components["total"] = sum(
        components[name]
        for name in ("zero_order", "flr", "ttmp", "mixed_electron")
    )
    kernel = ToricPoloidalModalKernel(theta, modes, components["total"])
    if return_components:
        return kernel, components
    return kernel


__all__ = [
    "ToricPoloidalBandedModalKernel",
    "toric_local_dielectric",
    "toric_raw_ctj_to_branches",
    "toric_flr_channel_matrices",
    "toric_hot_channel_matrices",
    "build_toric_poloidal_hot_kernel",
    "toric_radial_state_embedding",
    "toric_flr_modal_matrix",
    "build_toric_poloidal_hot_banded_modal_kernel",
    "build_toric_poloidal_hot_modal_kernel",
]
