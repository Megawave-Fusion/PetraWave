"""Sparse EM2Da assembly of a strict TORIC fixed-n poloidal operator.

The pointwise TORIC interface cannot represent an ``ibpol=1`` archive: the
material response depends on the trial poloidal mode.  This module keeps that
dependence explicit.  At every radial quadrature ring it builds the map

    [Et, rEf, G_psi_x, G_psi_y, G_psi_z] -> u(m, channel)

and assembles ``B.H @ K @ B`` directly into the five Petra-M finite-element
blocks.  The assembly is sparse in radius and nonlocal only in the poloidal
direction.  No finite difference of a finite-element field is used.

The current explicit assembler is deliberately serial.  It is the audited
reference/backend for formal Petra-M engine integration; large production
runs should use the matrix-free bridge rather than materialising the dense
poloidal coupling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from petram.mfem_config import use_parallel

from .toric_modal_archive_provider import STAGE_COMPONENTS
from .toric_poloidal_mfem import (
    Toric2DaRadialStateRingSampler,
    ToricParallel2DaRadialStateRingSampler,
)


STATE_NAMES = ("Et", "rEf", "G_psi_x", "G_psi_y", "G_psi_z")


def fourier_analysis(theta: np.ndarray, modes: np.ndarray) -> np.ndarray:
    """Return TORIC's exp(-i*m*theta)/N analysis on six channels."""

    theta = np.asarray(theta, dtype=float)
    modes = np.asarray(modes, dtype=int)
    if theta.ndim != 1 or modes.ndim != 1:
        raise ValueError("theta and modes must be one-dimensional")
    if theta.size < 2 * int(np.max(np.abs(modes))) + 1:
        raise ValueError("theta quadrature aliases the retained TORIC modes")
    scalar = np.exp(-1.0j * np.outer(modes, theta)) / theta.size
    return np.kron(scalar, np.eye(6, dtype=np.complex128))


def ring_geometry(provider: Any, psi: float, theta: np.ndarray):
    """Evaluate the physical R-Z ring and local cylindrical basis."""

    points = np.empty((theta.size, 2), dtype=float)
    bases = np.empty((theta.size, 3, 3), dtype=float)
    for index, angle in enumerate(theta):
        state = provider.geometry_at_flux(float(psi), float(angle), 0.0)
        points[index] = (
            float(provider.value("R", psi, angle).real),
            float(provider.value("Z", psi, angle).real),
        )
        bases[index] = np.asarray(state["Q"], dtype=float)
    return points, bases


def _validate_radial_nodes(provider: Any, radial_nodes: np.ndarray) -> np.ndarray:
    nodes = np.asarray(radial_nodes, dtype=float)
    if nodes.ndim != 1 or nodes.size < 2 or np.any(np.diff(nodes) <= 0.0):
        raise ValueError("radial_nodes must be finite and strictly increasing")
    if not np.isfinite(nodes).all():
        raise ValueError("radial_nodes must be finite")
    tolerance = 128.0 * np.finfo(float).eps
    if (
        abs(nodes[0] - float(provider.psi_min)) > tolerance
        or abs(nodes[-1] - float(provider.psi_max)) > tolerance
    ):
        raise ValueError("radial_nodes must span the modal-provider annulus")
    return nodes


def _stage_matrix(provider: Any, psi: float, stage: str) -> np.ndarray:
    try:
        STAGE_COMPONENTS[str(stage).lower()]
    except KeyError as exc:
        raise ValueError(f"unknown TORIC stage {stage!r}") from exc
    matrix = np.asarray(
        provider.modal_matrix_at_psi(float(psi), stage=str(stage).lower()),
        dtype=np.complex128,
    )
    size = int(provider.modes.size * 6)
    if matrix.size != size * size:
        raise ValueError("the modal matrix has an inconsistent channel shape")
    return matrix.reshape(size, size)


@dataclass(frozen=True)
class Toric2DaSpectralAssemblyAudit:
    stage: str
    radial_cells: int
    radial_gauss_order: int
    theta_points: int
    rings: int
    maximum_point_mapping_error_m: float
    block_sizes: tuple[int, ...]
    block_nnz: dict[str, int]
    sampling_backend: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "radial_cells": self.radial_cells,
            "radial_gauss_order": self.radial_gauss_order,
            "theta_points": self.theta_points,
            "rings": self.rings,
            "maximum_point_mapping_error_m": (
                self.maximum_point_mapping_error_m
            ),
            "block_sizes": list(self.block_sizes),
            "block_nnz": dict(self.block_nnz),
            "sampling_backend": self.sampling_backend,
        }


class Toric2DaSpectralBlockAssembly:
    """Five-by-five sparse hot-energy blocks for one strict TORIC stage."""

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
    ) -> None:
        self.parallel_rank_one = False
        if use_parallel:
            from mpi4py import MPI

            if MPI.COMM_WORLD.size != 1:
                raise NotImplementedError(
                    "explicit strict EM2Da modal assembly supports one MPI "
                    "rank only; use the distributed matrix-free bridge for "
                    "production MPI"
                )
            self.parallel_rank_one = True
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
        self.theta = (
            2.0
            * np.pi
            * (np.arange(self.theta_points, dtype=float) + float(theta_offset))
            / self.theta_points
        )
        self.analysis = fourier_analysis(self.theta, provider.modes)
        self.block_sizes = (
            int(et_fes.GetTrueVSize()),
            int(ref_fes.GetTrueVSize()),
            int(g_psi_fes.GetTrueVSize()),
            int(g_psi_fes.GetTrueVSize()),
            int(g_psi_fes.GetTrueVSize()),
        )
        self._blocks, self.audit = self._assemble(
            et_fes, ref_fes, g_psi_fes
        )

    @staticmethod
    def _active_columns(matrix: np.ndarray) -> np.ndarray:
        return np.flatnonzero(np.any(matrix != 0.0, axis=0)).astype(np.int64)

    @staticmethod
    def _rank_one_direct_sample_blocks(sampler):
        """Return exact sampled true-dof maps without column probing.

        On one MPI rank MFEM normally exposes identical local and true dof
        orderings.  We do not assume that silently: the direct maps are
        accepted only after comparison with the production sampler on a
        deterministic complex probe.  A nontrivial prolongation therefore
        falls back to the slower, universally valid column-probe path.
        """

        spaces = (sampler.et_fes, sampler.ref_fes, sampler.g_psi_fes)
        if any(
            int(space.GetVSize()) != int(space.GetTrueVSize())
            for space in spaces
        ):
            return None
        ntheta = int(sampler.ntheta)
        sizes = np.diff(sampler.block_offsets).astype(int)
        maps = []
        et = np.zeros((ntheta, 6, sizes[0]), dtype=np.complex128)
        et[:, 0::2, :] = sampler.et_local_samples
        maps.append(et.reshape(ntheta * 6, sizes[0]))
        ref = np.zeros((ntheta, 6, sizes[1]), dtype=np.complex128)
        ref[:, 0::2, :] = sampler.ref_local_samples
        maps.append(ref.reshape(ntheta * 6, sizes[1]))
        for component in range(3):
            gmap = np.zeros(
                (ntheta, 6, sizes[2 + component]), dtype=np.complex128
            )
            gmap[:, 2 * component + 1, :] = sampler.g_local_samples
            maps.append(gmap.reshape(ntheta * 6, sizes[2 + component]))

        rng = np.random.default_rng(20261021 + ntheta)
        probe = rng.normal(size=sampler.local_true_size) + 1.0j * rng.normal(
            size=sampler.local_true_size
        )
        direct = np.zeros(ntheta * 6, dtype=np.complex128)
        for block, matrix in enumerate(maps):
            start = int(sampler.block_offsets[block])
            stop = int(sampler.block_offsets[block + 1])
            direct += matrix @ probe[start:stop]
        sampled = sampler.sample(probe).reshape(-1)
        relative = np.linalg.norm(direct - sampled) / max(
            np.linalg.norm(sampled), np.finfo(float).tiny
        )
        if relative > 2.0e-13:
            return None
        return maps

    def _assemble(self, et_fes: Any, ref_fes: Any, g_psi_fes: Any):
        entries = {
            (row, column): [[], [], []]
            for row in range(len(STATE_NAMES))
            for column in range(len(STATE_NAMES))
        }
        gauss_nodes, gauss_weights = np.polynomial.legendre.leggauss(
            self.radial_gauss_order
        )
        maximum_mapping_error = 0.0
        rings = 0
        sampling_backends = set()
        expected_offsets = np.concatenate(
            ([0], np.cumsum(self.block_sizes, dtype=np.int64))
        )
        for radial_cell in range(self.radial_nodes.size - 1):
            lower = float(self.radial_nodes[radial_cell])
            upper = float(self.radial_nodes[radial_cell + 1])
            center = 0.5 * (lower + upper)
            half_width = 0.5 * (upper - lower)
            for gauss_node, gauss_weight in zip(gauss_nodes, gauss_weights):
                psi = center + half_width * float(gauss_node)
                radial_weight = half_width * float(gauss_weight)
                points, bases = ring_geometry(self.provider, psi, self.theta)
                try:
                    if self.parallel_rank_one:
                        sampler = ToricParallel2DaRadialStateRingSampler(
                            et_fes,
                            ref_fes,
                            g_psi_fes,
                            points,
                            bases,
                        )
                    else:
                        sampler = Toric2DaRadialStateRingSampler(
                            et_fes,
                            ref_fes,
                            g_psi_fes,
                            points,
                            bases,
                        )
                except ValueError as exc:
                    raise ValueError(
                        "failed to locate a TORIC quadrature ring in the "
                        "Petra-M mesh: "
                        f"radial_cell={radial_cell}, lower_psi={lower:.17g}, "
                        f"upper_psi={upper:.17g}, psi={psi:.17g}, "
                        f"gauss_node={float(gauss_node):.17g}, "
                        f"theta_points={self.theta_points}"
                    ) from exc
                if not np.array_equal(sampler.block_offsets, expected_offsets):
                    raise RuntimeError("sampler and Petra-M state block order differ")
                maximum_mapping_error = max(
                    maximum_mapping_error,
                    float(sampler.maximum_point_mapping_error),
                )
                direct_blocks = (
                    self._rank_one_direct_sample_blocks(sampler)
                    if self.parallel_rank_one
                    else None
                )
                if direct_blocks is not None:
                    sampling_backends.add("rank-one-direct-verified")
                    modal_samples = []
                    active_columns = []
                    for block, sampled in enumerate(direct_blocks):
                        active = self._active_columns(sampled)
                        if active.size == 0:
                            raise RuntimeError(
                                "ring has no active columns in "
                                f"{STATE_NAMES[block]}"
                            )
                        active_columns.append(active)
                        modal_samples.append(
                            self.analysis @ sampled[:, active]
                        )
                elif self.parallel_rank_one:
                    sampling_backends.add("rank-one-column-probe")
                    columns = []
                    probe = np.zeros(
                        sampler.local_true_size, dtype=np.complex128
                    )
                    for column in range(sampler.local_true_size):
                        probe[column] = 1.0
                        columns.append(sampler.sample(probe).reshape(-1))
                        probe[column] = 0.0
                    flattened = np.column_stack(columns)
                else:
                    sampling_backends.add("serial-direct")
                    flattened = sampler.samples.reshape(
                        self.theta_points * 6, sampler.ndof
                    )
                if direct_blocks is None:
                    modal_samples = []
                    active_columns = []
                    for block in range(len(STATE_NAMES)):
                        start = int(expected_offsets[block])
                        stop = int(expected_offsets[block + 1])
                        sampled = flattened[:, start:stop]
                        active = self._active_columns(sampled)
                        if active.size == 0:
                            raise RuntimeError(
                                f"ring has no active columns in {STATE_NAMES[block]}"
                            )
                        active_columns.append(active)
                        modal_samples.append(
                            self.analysis @ sampled[:, active]
                        )

                kernel = _stage_matrix(self.provider, psi, self.stage)
                responses = [kernel @ value for value in modal_samples]
                factor = self.energy_scale * radial_weight
                for row, test in enumerate(modal_samples):
                    row_index = active_columns[row]
                    for column, response in enumerate(responses):
                        column_index = active_columns[column]
                        local = factor * (np.conjugate(test).T @ response)
                        rr = np.repeat(row_index, column_index.size)
                        cc = np.tile(column_index, row_index.size)
                        data = local.reshape(-1)
                        nonzero = data != 0.0
                        storage = entries[(row, column)]
                        storage[0].append(rr[nonzero])
                        storage[1].append(cc[nonzero])
                        storage[2].append(data[nonzero])
                rings += 1

        blocks: dict[tuple[str, str], csr_matrix] = {}
        block_nnz: dict[str, int] = {}
        for row, row_name in enumerate(STATE_NAMES):
            for column, column_name in enumerate(STATE_NAMES):
                row_parts, column_parts, data_parts = entries[(row, column)]
                matrix = coo_matrix(
                    (
                        np.concatenate(data_parts),
                        (np.concatenate(row_parts), np.concatenate(column_parts)),
                    ),
                    shape=(self.block_sizes[row], self.block_sizes[column]),
                    dtype=np.complex128,
                ).tocsr()
                matrix.sum_duplicates()
                matrix.eliminate_zeros()
                blocks[(row_name, column_name)] = matrix
                block_nnz[f"{row_name}<-{column_name}"] = int(matrix.nnz)
        audit = Toric2DaSpectralAssemblyAudit(
            stage=self.stage,
            radial_cells=int(self.radial_nodes.size - 1),
            radial_gauss_order=self.radial_gauss_order,
            theta_points=self.theta_points,
            rings=rings,
            maximum_point_mapping_error_m=maximum_mapping_error,
            block_sizes=self.block_sizes,
            block_nnz=block_nnz,
            sampling_backend=",".join(sorted(sampling_backends)),
        )
        return blocks, audit

    def block(self, test_name: str, trial_name: str) -> csr_matrix:
        try:
            return self._blocks[(str(test_name), str(trial_name))]
        except KeyError as exc:
            raise KeyError(
                f"unknown strict TORIC state block {test_name}<-{trial_name}"
            ) from exc

    def full_matrix(self) -> csr_matrix:
        from scipy.sparse import bmat

        return bmat(
            [
                [self.block(row, column) for column in STATE_NAMES]
                for row in STATE_NAMES
            ],
            format="csr",
        )


__all__ = [
    "STATE_NAMES",
    "Toric2DaSpectralAssemblyAudit",
    "Toric2DaSpectralBlockAssembly",
    "fourier_analysis",
    "ring_geometry",
]
