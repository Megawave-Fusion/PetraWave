"""Memory-bounded matrix-free TORIC hot operator for Petra-M EM2Da.

The explicit reference assembler forms ``B.H @ K @ B`` at every radial
quadrature ring.  This module applies exactly the same operator without
forming its dense poloidal coupling.  In serial, each ring sampler is
compressed to the finite-element true dofs that have support on that ring.

For a uniform theta grid the analysis and synthesis matrices are

``F[m,t] = exp(-i*m*theta[t]) / N`` and
``S[t,m] = exp(+i*m*theta[t])``.

Consequently ``F.H = S/N``.  The scatter weight used below is therefore
``radial_weight/N``; the common complex ``energy_scale`` is carried by the
bridge sign.  This reproduces the explicit weak matrix

``energy_scale * radial_weight * (F B).H K (F B)``

without an extra or missing theta normalization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from petram.mfem_config import use_parallel

from .toric_poloidal_2da_assembly import (
    _stage_matrix,
    _validate_radial_nodes,
    ring_geometry,
)
from .toric_poloidal_hot import toric_local_dielectric
from .toric_poloidal_mfem import (
    Toric2DaRadialStateRingSampler,
    ToricDistributedPoloidalGalerkinBridge,
    ToricParallel2DaRadialStateRingSampler,
)


class _UniformOffsetModalKernel:
    """Six-channel modal kernel on a uniform, possibly offset theta grid.

    The general spectral facade historically requires ``theta[0] == 0`` for
    FFT-indexed pointwise coefficients.  The strict modal matrix used here
    is already assembled in test/trial mode space and uses explicit complex
    exponentials, so a common half-cell offset is both valid and required to
    match the explicit EM2Da ring quadrature.
    """

    def __init__(self, theta, modes, modal_matrix):
        self.theta = np.asarray(theta, dtype=float)
        self.modes = np.asarray(modes, dtype=int)
        self.modal_matrix = np.asarray(modal_matrix, dtype=np.complex128)
        expected = (self.modes.size, 6, self.modes.size, 6)
        if self.modal_matrix.shape != expected:
            raise ValueError(f"modal matrix must have shape {expected}")
        if self.theta.ndim != 1 or self.theta.size < 2:
            raise ValueError("theta must be a one-dimensional periodic grid")
        spacing = 2.0 * np.pi / self.theta.size
        if not np.allclose(
            np.diff(self.theta), spacing, rtol=0.0, atol=2.0e-13
        ):
            raise ValueError("theta grid must be uniformly spaced")
        if self.theta[0] < 0.0 or self.theta[-1] >= 2.0 * np.pi:
            raise ValueError("theta grid must lie in [0,2*pi)")
        if self.theta.size < 2 * int(np.max(np.abs(self.modes))) + 1:
            raise ValueError("theta grid aliases the retained modes")
        if not np.isfinite(self.modal_matrix).all():
            raise ValueError("modal matrix contains non-finite values")
        self._synthesis_phase = np.exp(
            1.0j * np.outer(self.modes, self.theta)
        )

    @property
    def input_size(self) -> int:
        return 6

    @property
    def output_size(self) -> int:
        return 6

    def apply_modal_to_theta(self, modal_field):
        modal_field = np.asarray(modal_field, dtype=np.complex128)
        expected = (self.modes.size, 6)
        if modal_field.shape != expected:
            raise ValueError(f"modal field must have shape {expected}")
        response = np.einsum(
            "aobj,bj->ao", self.modal_matrix, modal_field
        )
        return np.einsum("ao,at->to", response, self._synthesis_phase)

    def synthesize_modal_to_theta(self, modal_field):
        """Synthesize modal channels without applying the hot matrix."""

        modal_field = np.asarray(modal_field, dtype=np.complex128)
        expected = (self.modes.size, 6)
        if modal_field.shape != expected:
            raise ValueError(f"modal field must have shape {expected}")
        return np.einsum(
            "ao,at->to", modal_field, self._synthesis_phase
        )


class ToricCompressed2DaRingSampler:
    """Serial six-channel sampler storing only ring-active true dofs."""

    def __init__(self, sampler: Toric2DaRadialStateRingSampler) -> None:
        samples = np.asarray(sampler.samples, dtype=np.complex128)
        if samples.ndim != 3 or samples.shape[1] != 6:
            raise ValueError("serial EM2Da sampler must have six channels")
        active = np.flatnonzero(np.any(samples != 0.0, axis=(0, 1)))
        if active.size == 0:
            raise RuntimeError("ring sampler has no active true dofs")
        self.active_true_dofs = active.astype(np.int64, copy=False)
        self.samples = np.ascontiguousarray(samples[:, :, active])
        self.local_true_size = int(samples.shape[2])
        self.maximum_point_mapping_error = float(
            sampler.maximum_point_mapping_error
        )
        self.point_location_source = str(sampler.point_location_source)
        self.block_offsets = np.asarray(sampler.block_offsets, dtype=np.int64)
        self.uncompressed_complex_entries = int(samples.size)
        self.stored_complex_entries = int(self.samples.size)

    @property
    def ntheta(self) -> int:
        return int(self.samples.shape[0])

    def sample(self, local_true_dofs: np.ndarray) -> np.ndarray:
        local_true_dofs = np.asarray(local_true_dofs)
        if local_true_dofs.shape != (self.local_true_size,):
            raise ValueError(
                f"local_true_dofs must have shape {(self.local_true_size,)}"
            )
        return np.einsum(
            "tcd,d->tc",
            self.samples,
            local_true_dofs[self.active_true_dofs],
        )

    def adjoint(
        self, values: np.ndarray, weights: np.ndarray | float = 1.0
    ) -> np.ndarray:
        values = np.asarray(values)
        if values.shape != (self.ntheta, 6):
            raise ValueError(f"values must have shape {(self.ntheta, 6)}")
        weight_array = np.asarray(weights)
        if weight_array.ndim == 0:
            weight_array = np.full(self.ntheta, weight_array)
        if weight_array.shape != (self.ntheta,):
            raise ValueError(f"weights must have shape {(self.ntheta,)}")
        active_result = np.einsum(
            "tcd,tc,t->d",
            np.conjugate(self.samples),
            values,
            weight_array,
        )
        result = np.zeros(self.local_true_size, dtype=active_result.dtype)
        result[self.active_true_dofs] = active_result
        return result


@dataclass(frozen=True)
class Toric2DaMatrixFreeAudit:
    stage: str
    radial_cells: int
    radial_gauss_order: int
    theta_points: int
    rings: int
    local_true_size: int
    maximum_point_mapping_error_m: float
    sampling_backend: str
    stored_complex_entries: int
    uncompressed_complex_entries: int

    def as_dict(self) -> dict[str, Any]:
        compression = self.stored_complex_entries / max(
            self.uncompressed_complex_entries, 1
        )
        return {
            "stage": self.stage,
            "radial_cells": self.radial_cells,
            "radial_gauss_order": self.radial_gauss_order,
            "theta_points": self.theta_points,
            "rings": self.rings,
            "local_true_size": self.local_true_size,
            "maximum_point_mapping_error_m": (
                self.maximum_point_mapping_error_m
            ),
            "sampling_backend": self.sampling_backend,
            "stored_complex_entries": self.stored_complex_entries,
            "uncompressed_complex_entries": self.uncompressed_complex_entries,
            "stored_over_uncompressed": float(compression),
            "estimated_sampler_storage_bytes": int(
                self.stored_complex_entries * np.dtype(np.complex128).itemsize
            ),
        }


class Toric2DaSpectralMatrixFreeBridge:
    """Exact matrix-free five-state hot-energy action for EM2Da."""

    def __init__(
        self,
        provider: Any,
        et_fes: Any,
        ref_fes: Any,
        g_psi_fes: Any,
        *,
        radial_nodes: np.ndarray | None = None,
        theta_points: int | None = None,
        radial_gauss_order: int = 3,
        stage: str = "mixed",
        energy_scale: complex = 1.0,
        theta_offset: float = 0.5,
        compress_serial_samples: bool = True,
    ) -> None:
        self.provider = provider
        self.stage = str(stage).lower()
        self.energy_scale = complex(energy_scale)
        self.radial_nodes = _validate_radial_nodes(
            provider,
            provider.psi_nodes if radial_nodes is None else radial_nodes,
        )
        if int(radial_gauss_order) != radial_gauss_order or not (
            1 <= int(radial_gauss_order) <= 12
        ):
            raise ValueError("radial_gauss_order must be an integer in [1,12]")
        self.radial_gauss_order = int(radial_gauss_order)
        if theta_points is None:
            theta_points = int(provider.theta_nodes.size)
        if int(theta_points) != theta_points or int(theta_points) < 1:
            raise ValueError("theta_points must be a positive integer")
        self.theta_points = int(theta_points)
        maximum_mode = int(np.max(np.abs(np.asarray(provider.modes, dtype=int))))
        if self.theta_points < 2 * maximum_mode + 1:
            raise ValueError("theta quadrature aliases the retained TORIC modes")
        self.theta = (
            2.0
            * np.pi
            * (np.arange(self.theta_points, dtype=float) + float(theta_offset))
            / self.theta_points
        )

        operators = []
        samplers = []
        weights = []
        ring_psi = []
        radial_weights = []
        gauss_nodes, gauss_weights = np.polynomial.legendre.leggauss(
            self.radial_gauss_order
        )
        maximum_mapping_error = 0.0
        stored_entries = 0
        uncompressed_entries = 0
        backends = set()
        for radial_cell in range(self.radial_nodes.size - 1):
            lower = float(self.radial_nodes[radial_cell])
            upper = float(self.radial_nodes[radial_cell + 1])
            center = 0.5 * (lower + upper)
            half_width = 0.5 * (upper - lower)
            for gauss_node, gauss_weight in zip(gauss_nodes, gauss_weights):
                psi = center + half_width * float(gauss_node)
                radial_weight = half_width * float(gauss_weight)
                points, bases = ring_geometry(provider, psi, self.theta)
                if use_parallel:
                    sampler = ToricParallel2DaRadialStateRingSampler(
                        et_fes, ref_fes, g_psi_fes, points, bases
                    )
                    backend = "parallel-distributed-dense-local-maps"
                    # Parallel samplers store separate local maps rather than
                    # one six-channel tensor.  Report their actual footprint.
                    entries = int(
                        sampler.et_local_samples.size
                        + sampler.ref_local_samples.size
                        + 3 * sampler.g_local_samples.size
                    )
                    stored_entries += entries
                    uncompressed_entries += int(
                        self.theta_points * 6 * sampler.local_true_size
                    )
                else:
                    dense = Toric2DaRadialStateRingSampler(
                        et_fes, ref_fes, g_psi_fes, points, bases
                    )
                    if compress_serial_samples:
                        sampler = ToricCompressed2DaRingSampler(dense)
                        backend = "serial-ring-active-compressed"
                        stored_entries += sampler.stored_complex_entries
                        uncompressed_entries += (
                            sampler.uncompressed_complex_entries
                        )
                    else:
                        sampler = dense
                        sampler.local_true_size = sampler.ndof
                        backend = "serial-dense"
                        stored_entries += int(sampler.samples.size)
                        uncompressed_entries += int(sampler.samples.size)
                backends.add(backend)
                maximum_mapping_error = max(
                    maximum_mapping_error,
                    float(sampler.maximum_point_mapping_error),
                )
                matrix = _stage_matrix(provider, psi, self.stage).reshape(
                    provider.modes.size, 6, provider.modes.size, 6
                )
                operators.append(
                    _UniformOffsetModalKernel(
                        self.theta, provider.modes, matrix
                    )
                )
                samplers.append(sampler)
                # F.H = synthesis/N.  Carry energy_scale in bridge.sign.
                weights.append(radial_weight / self.theta_points)
                ring_psi.append(float(psi))
                radial_weights.append(float(radial_weight))

        self.bridge = ToricDistributedPoloidalGalerkinBridge(
            operators,
            samplers,
            weights,
            sign=self.energy_scale,
        )
        self._operators = tuple(operators)
        self._samplers = tuple(samplers)
        self._scatter_weights = np.asarray(weights, dtype=float)
        self._ring_psi = np.asarray(ring_psi, dtype=float)
        self._radial_weights = np.asarray(radial_weights, dtype=float)
        self._analysis_offset_phase = np.exp(
            -1.0j
            * np.asarray(provider.modes, dtype=int)
            * float(self.theta[0])
        )
        extended_dtype = np.clongdouble
        self._analysis_phase_extended = np.exp(
            -1.0j
            * np.outer(np.asarray(provider.modes, dtype=int), self.theta)
        ).astype(extended_dtype)
        self._synthesis_phase_extended = np.exp(
            1.0j
            * np.outer(np.asarray(provider.modes, dtype=int), self.theta)
        ).astype(extended_dtype)
        modal_block_size = int(provider.modes.size * 6)
        self.spectral_offsets = np.arange(
            len(samplers) + 1, dtype=np.int64
        ) * modal_block_size
        self.spectral_size = int(self.spectral_offsets[-1])
        self._balanced_modal_factor_cache = None
        self.local_size = int(self.bridge.local_size)
        self.audit = Toric2DaMatrixFreeAudit(
            stage=self.stage,
            radial_cells=int(self.radial_nodes.size - 1),
            radial_gauss_order=self.radial_gauss_order,
            theta_points=self.theta_points,
            rings=len(samplers),
            local_true_size=self.local_size,
            maximum_point_mapping_error_m=maximum_mapping_error,
            sampling_backend=",".join(sorted(backends)),
            stored_complex_entries=stored_entries,
            uncompressed_complex_entries=uncompressed_entries,
        )

    def matvec(self, vector: np.ndarray) -> np.ndarray:
        return self.bridge.matvec(vector)

    def matvec_component(
        self, vector: np.ndarray, component: str
    ) -> np.ndarray:
        """Apply one non-cumulative TORIC hot-response component.

        The production bridge stores only the selected cumulative stage in
        ``self._operators``.  Rebuilding four complete bridges merely to
        inspect zero-order, FLR, TTMP, and mixed-electron contributions would
        duplicate the (potentially multi-gigabyte) FE ring samplers.  This
        diagnostic action reuses those exact samplers and quadrature weights,
        while asking the provider for one component matrix at each ring.

        No approximation or changed normalization is introduced: summing the
        four component actions must reproduce ``matvec`` when the bridge stage
        is ``mixed``.  Callers should enforce that identity before drawing a
        physical conclusion from the split.
        """

        vector = np.asarray(vector, dtype=np.complex128)
        if vector.shape != (self.local_size,):
            raise ValueError(f"vector must have shape {(self.local_size,)}")
        component = str(component)
        result = np.zeros(self.local_size, dtype=np.complex128)
        modes = np.asarray(self.provider.modes, dtype=int)
        expected = (modes.size, 6, modes.size, 6)
        synthesis = np.exp(1.0j * np.outer(modes, self.theta))
        for psi, sampler, weight in zip(
            self._ring_psi, self._samplers, self._scatter_weights
        ):
            sampled = sampler.sample(vector)
            modal = self.bridge._selected_spectrum(
                sampled, modes, self.theta
            )
            matrix = np.asarray(
                self.provider.modal_matrix_at_psi(
                    float(psi), component=component
                ),
                dtype=np.complex128,
            ).reshape(expected)
            response_modal = np.einsum("aobj,bj->ao", matrix, modal)
            response_theta = np.einsum(
                "ao,at->to", response_modal, synthesis
            )
            result += self.energy_scale * sampler.adjoint(
                response_theta, weight
            )
        return result

    def matvec_ring_samples(self, ring_samples: np.ndarray) -> np.ndarray:
        """Scatter the mixed hot action of prescribed exact ring states.

        ``ring_samples`` contains the six physical local channels on the
        bridge's own quadrature rings and theta grid.  This diagnostic bypasses
        FE trial interpolation while retaining the identical modal matrices,
        test-space samplers, quadrature weights, and physical normalization.
        It is therefore useful for separating trial-representation error from
        an operator-embedding error.  It is not a production solve path.
        """

        samples = np.asarray(ring_samples, dtype=np.complex128)
        expected = (len(self._operators), self.theta_points, 6)
        if samples.shape != expected:
            raise ValueError(f"ring_samples must have shape {expected}")
        result = np.zeros(self.local_size, dtype=np.complex128)
        for operator, sampler, weight, sampled in zip(
            self._operators,
            self._samplers,
            self._scatter_weights,
            samples,
        ):
            modal = self.bridge._selected_spectrum(
                sampled, operator.modes, operator.theta
            )
            response = operator.apply_modal_to_theta(modal)
            result += self.energy_scale * sampler.adjoint(response, weight)
        return result

    def matvec_component_ring_samples(
        self, ring_samples: np.ndarray, component: str
    ) -> np.ndarray:
        """Scatter one hot component for prescribed exact ring states.

        This is the exact-ring analogue of :meth:`matvec_component`.  It is a
        diagnostic path only: trial interpolation is bypassed, while the
        production test samplers, ring weights, Fourier convention, and
        normalization remain unchanged.
        """

        samples = np.asarray(ring_samples, dtype=np.complex128)
        expected_samples = (
            len(self._operators), self.theta_points, 6
        )
        if samples.shape != expected_samples:
            raise ValueError(
                f"ring_samples must have shape {expected_samples}"
            )
        component = str(component)
        modes = np.asarray(self.provider.modes, dtype=int)
        expected_matrix = (modes.size, 6, modes.size, 6)
        synthesis = np.exp(1.0j * np.outer(modes, self.theta))
        result = np.zeros(self.local_size, dtype=np.complex128)
        for psi, sampler, weight, sampled in zip(
            self._ring_psi,
            self._samplers,
            self._scatter_weights,
            samples,
        ):
            modal = self.bridge._selected_spectrum(
                sampled, modes, self.theta
            )
            matrix = np.asarray(
                self.provider.modal_matrix_at_psi(
                    float(psi), component=component
                ),
                dtype=np.complex128,
            ).reshape(expected_matrix)
            response_modal = np.einsum("aobj,bj->ao", matrix, modal)
            response_theta = np.einsum(
                "ao,at->to", response_modal, synthesis
            )
            result += self.energy_scale * sampler.adjoint(
                response_theta, weight
            )
        return result

    def matvec_extended(self, vector: np.ndarray) -> np.ndarray:
        """Apply the same operator with extended-precision accumulation.

        Coefficients remain the audited complex128 physical data.  Promoting
        only the contractions and final subtraction is sufficient for
        classical iterative refinement of the very ill-conditioned saddle
        system, without changing the represented operator.
        """

        dtype = np.clongdouble
        vector = np.asarray(vector, dtype=dtype)
        if vector.shape != (self.local_size,):
            raise ValueError(f"vector must have shape {(self.local_size,)}")
        result = np.zeros(self.local_size, dtype=dtype)
        modes = np.asarray(self.provider.modes, dtype=int)
        analysis_phase = self._analysis_phase_extended
        synthesis_phase = self._synthesis_phase_extended
        inverse_ntheta = dtype(1.0 / self.theta_points)
        for operator, sampler, weight in zip(
            self._operators, self._samplers, self._scatter_weights
        ):
            sampled = sampler.sample(vector)
            modal = np.einsum(
                "mt,tc->mc", analysis_phase, sampled
            ) * inverse_ntheta
            modal_response = np.einsum(
                "aobj,bj->ao",
                operator.modal_matrix.astype(dtype),
                modal,
            )
            theta_response = np.einsum(
                "ao,at->to", modal_response, synthesis_phase
            )
            result += dtype(self.energy_scale) * sampler.adjoint(
                theta_response, dtype(weight)
            )
        return result

    def analysis(self, vector: np.ndarray) -> np.ndarray:
        """Apply the stacked modal analysis map ``C``."""

        vector = np.asarray(vector, dtype=np.complex128)
        if vector.shape != (self.local_size,):
            raise ValueError(f"vector must have shape {(self.local_size,)}")
        blocks = []
        for operator, sampler in zip(self._operators, self._samplers):
            sampled = sampler.sample(vector)
            spectrum = np.fft.fft(sampled, axis=0) / sampled.shape[0]
            modal = np.stack(
                [spectrum[int(mode) % sampled.shape[0]] for mode in operator.modes]
            ) * self._analysis_offset_phase[:, None]
            blocks.append(np.asarray(modal, dtype=np.complex128).reshape(-1))
        return np.concatenate(blocks)

    def analysis_extended(self, vector: np.ndarray) -> np.ndarray:
        """Apply ``C`` with complex256 contractions and cached phases."""

        dtype = np.clongdouble
        vector = np.asarray(vector, dtype=dtype)
        if vector.shape != (self.local_size,):
            raise ValueError(f"vector must have shape {(self.local_size,)}")
        inverse_ntheta = dtype(1.0 / self.theta_points)
        blocks = []
        for sampler in self._samplers:
            sampled = sampler.sample(vector)
            modal = np.einsum(
                "mt,tc->mc", self._analysis_phase_extended, sampled
            ) * inverse_ntheta
            blocks.append(np.asarray(modal, dtype=dtype).reshape(-1))
        return np.concatenate(blocks)

    def apply_modal_energy(self, modal_vector: np.ndarray) -> np.ndarray:
        """Apply block diagonal ``D`` in ``H = C.H D C``."""

        modal_vector = np.asarray(modal_vector, dtype=np.complex128)
        if modal_vector.shape != (self.spectral_size,):
            raise ValueError(
                f"modal_vector must have shape {(self.spectral_size,)}"
            )
        result = np.empty_like(modal_vector)
        ntheta = float(self.theta_points)
        for ring, operator in enumerate(self._operators):
            start = int(self.spectral_offsets[ring])
            stop = int(self.spectral_offsets[ring + 1])
            block = modal_vector[start:stop].reshape(
                operator.modes.size, 6
            )
            radial_weight = self._scatter_weights[ring] * ntheta
            response = np.einsum(
                "aobj,bj->ao", operator.modal_matrix, block
            )
            result[start:stop] = (
                self.energy_scale * radial_weight * response
            ).reshape(-1)
        return result

    def adjoint_analysis(self, modal_vector: np.ndarray) -> np.ndarray:
        """Apply the exact stacked adjoint ``C.H`` without ``D``."""

        modal_vector = np.asarray(modal_vector, dtype=np.complex128)
        if modal_vector.shape != (self.spectral_size,):
            raise ValueError(
                f"modal_vector must have shape {(self.spectral_size,)}"
            )
        result = np.zeros(self.local_size, dtype=np.complex128)
        inverse_ntheta = 1.0 / float(self.theta_points)
        for ring, (operator, sampler) in enumerate(
            zip(self._operators, self._samplers)
        ):
            start = int(self.spectral_offsets[ring])
            stop = int(self.spectral_offsets[ring + 1])
            block = modal_vector[start:stop].reshape(
                operator.modes.size, 6
            )
            theta_values = operator.synthesize_modal_to_theta(block)
            result += sampler.adjoint(theta_values, inverse_ntheta)
        return result

    def adjoint_analysis_extended(self, modal_vector: np.ndarray) -> np.ndarray:
        """Apply ``C.H`` with complex256 contractions and cached phases."""

        dtype = np.clongdouble
        modal_vector = np.asarray(modal_vector, dtype=dtype)
        if modal_vector.shape != (self.spectral_size,):
            raise ValueError(
                f"modal_vector must have shape {(self.spectral_size,)}"
            )
        result = np.zeros(self.local_size, dtype=dtype)
        inverse_ntheta = dtype(1.0 / self.theta_points)
        for ring, (operator, sampler) in enumerate(
            zip(self._operators, self._samplers)
        ):
            start = int(self.spectral_offsets[ring])
            stop = int(self.spectral_offsets[ring + 1])
            block = modal_vector[start:stop].reshape(
                operator.modes.size, 6
            )
            theta_values = np.einsum(
                "ao,at->to", block, self._synthesis_phase_extended
            )
            result += sampler.adjoint(theta_values, inverse_ntheta)
        return result

    def _balanced_modal_factors(self):
        """Return block SVD factors ``D=L R`` without rank truncation."""

        if self._balanced_modal_factor_cache is None:
            left = []
            right = []
            reconstruction_errors = []
            ntheta = float(self.theta_points)
            for ring, operator in enumerate(self._operators):
                radial_weight = self._scatter_weights[ring] * ntheta
                modal_size = int(operator.modes.size * 6)
                matrix = (
                    self.energy_scale
                    * radial_weight
                    * operator.modal_matrix.reshape(modal_size, modal_size)
                )
                u_matrix, singular_values, vh_matrix = np.linalg.svd(
                    matrix, full_matrices=False
                )
                square_root = np.sqrt(singular_values)
                left_factor = u_matrix * square_root[None, :]
                right_factor = square_root[:, None] * vh_matrix
                reconstructed = left_factor @ right_factor
                reconstruction_errors.append(
                    float(
                        np.linalg.norm(reconstructed - matrix)
                        / max(np.linalg.norm(matrix), np.finfo(float).tiny)
                    )
                )
                left.append(left_factor)
                right.append(right_factor)
            self._balanced_modal_factor_cache = (
                tuple(left),
                tuple(right),
                max(reconstruction_errors, default=0.0),
            )
        return self._balanced_modal_factor_cache

    @property
    def balanced_factor_reconstruction_error(self) -> float:
        return float(self._balanced_modal_factors()[2])

    def factor_analysis(self, vector: np.ndarray) -> np.ndarray:
        """Apply balanced ``V=R C`` for ``H=U V``."""

        modal = self.analysis(vector)
        _left, right, _error = self._balanced_modal_factors()
        result = np.empty_like(modal)
        for ring, right_factor in enumerate(right):
            start = int(self.spectral_offsets[ring])
            stop = int(self.spectral_offsets[ring + 1])
            result[start:stop] = right_factor @ modal[start:stop]
        return result

    def factor_adjoint(self, factor_vector: np.ndarray) -> np.ndarray:
        """Apply balanced ``U=C.H L`` for ``H=U V``."""

        factor_vector = np.asarray(factor_vector, dtype=np.complex128)
        if factor_vector.shape != (self.spectral_size,):
            raise ValueError(
                f"factor_vector must have shape {(self.spectral_size,)}"
            )
        left, _right, _error = self._balanced_modal_factors()
        modal = np.empty_like(factor_vector)
        for ring, left_factor in enumerate(left):
            start = int(self.spectral_offsets[ring])
            stop = int(self.spectral_offsets[ring + 1])
            modal[start:stop] = left_factor @ factor_vector[start:stop]
        return self.adjoint_analysis(modal)

    @staticmethod
    def _periodic_interpolate(theta_source, values, theta_target):
        theta_source = np.asarray(theta_source, dtype=float)
        values = np.asarray(values, dtype=np.complex128)
        theta_target = np.asarray(theta_target, dtype=float)
        extended_theta = np.concatenate(
            (theta_source, [theta_source[0] + 2.0 * np.pi])
        )
        extended_values = np.concatenate((values, values[:1]))
        wrapped = (
            (theta_target - theta_source[0]) % (2.0 * np.pi)
            + theta_source[0]
        )
        return np.interp(wrapped, extended_theta, extended_values.real) + (
            1.0j
            * np.interp(wrapped, extended_theta, extended_values.imag)
        )

    def assemble_sparse_pointwise_local_hot(self):
        """Assemble a sparse pointwise zero-order hot preconditioner.

        This is deliberately *not* used as the physical operator.  It keeps
        the exact local TORIC dielectric and native FE basis, but omits the
        retained-mode projection that makes the production spectral action
        globally dense in theta.  It is therefore a scalable numerical
        preconditioner for the exact outer matrix-free operator.
        """

        from scipy.sparse import coo_matrix

        if self.audit.sampling_backend != "serial-ring-active-compressed":
            raise NotImplementedError(
                "sparse pointwise local assembly currently requires serial "
                "compressed ring samplers"
            )
        rows = []
        columns = []
        data = []
        source_theta = np.asarray(self.provider.theta_nodes, dtype=float)
        channel_indices = np.asarray((0, 2, 4), dtype=int)
        for ring, sampler in enumerate(self._samplers):
            psi = float(self._ring_psi[ring])
            coefficient = self.provider.coefficient_arrays_at_psi(psi)
            geometry = self.provider.geometry_arrays_at_psi(psi)
            # The TORIC zero-order dielectric retains a weak trial-m
            # dependence through k_parallel.  A pointwise FE matrix cannot
            # represent that dependence; its modal mean is used only as a
            # scalable preconditioner.  The exact outer action still keeps
            # every trial mode separately.
            epsilon_r_source = np.mean(
                np.asarray(coefficient["epsilon_R"]), axis=0
            )
            epsilon_l_source = np.mean(
                np.asarray(coefficient["epsilon_L"]), axis=0
            )
            epsilon_p_source = np.mean(
                np.asarray(coefficient["epsilon_P"])
                + np.asarray(coefficient["ezvacf"]),
                axis=0,
            )
            epsilon_r = self._periodic_interpolate(
                source_theta, epsilon_r_source, self.theta
            )
            epsilon_l = self._periodic_interpolate(
                source_theta, epsilon_l_source, self.theta
            )
            epsilon_p = self._periodic_interpolate(
                source_theta,
                epsilon_p_source,
                self.theta,
            )
            measure = self._periodic_interpolate(
                source_theta, geometry["trjac"], self.theta
            ).real
            ring_scale = (
                self.energy_scale
                * self._radial_weights[ring]
                / float(self.theta_points)
            )
            for theta_index in range(self.theta_points):
                sample = sampler.samples[theta_index]
                active_local = np.flatnonzero(
                    np.any(np.abs(sample) > 0.0, axis=0)
                )
                if active_local.size == 0:
                    continue
                local_sample = sample[:, active_local]
                dielectric = toric_local_dielectric(
                    epsilon_r[theta_index],
                    epsilon_l[theta_index],
                    epsilon_p[theta_index],
                )
                local_matrix = np.zeros((6, 6), dtype=np.complex128)
                local_matrix[np.ix_(channel_indices, channel_indices)] = (
                    -measure[theta_index] * dielectric
                )
                contribution = ring_scale * (
                    local_sample.conj().T
                    @ local_matrix
                    @ local_sample
                )
                global_indices = sampler.active_true_dofs[active_local]
                row_grid, column_grid = np.meshgrid(
                    global_indices, global_indices, indexing="ij"
                )
                rows.append(row_grid.reshape(-1))
                columns.append(column_grid.reshape(-1))
                data.append(contribution.reshape(-1))
        if not data:
            raise RuntimeError("pointwise local hot preconditioner is empty")
        matrix = coo_matrix(
            (
                np.concatenate(data),
                (np.concatenate(rows), np.concatenate(columns)),
            ),
            shape=(self.local_size, self.local_size),
            dtype=np.complex128,
        ).tocsr()
        matrix.eliminate_zeros()
        return matrix


__all__ = [
    "ToricCompressed2DaRingSampler",
    "Toric2DaMatrixFreeAudit",
    "Toric2DaSpectralMatrixFreeBridge",
]
