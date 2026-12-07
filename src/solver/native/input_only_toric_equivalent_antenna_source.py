"""Production routines selected from input_only_toric_equivalent_antenna_source.py for the standalone distribution."""

from __future__ import annotations

from dataclasses import dataclass

from pathlib import Path

from typing import Any, Iterable

import numpy as np

from independent_analytic_input import TWO_PI, sha256

from toric_equvac_input_geometry import ToricEquvacInputGeometry

from petram.phys.common.toric_antenna_source import ToricAntennaSource, toric_local_basis

@dataclass(frozen=True)
class InputOnlyToricEquivalentSourceRecord:
    """Source plus immutable input-only reconstruction diagnostics."""

    source: ToricAntennaSource
    geometry: ToricEquvacInputGeometry
    source_ntt: int
    mesh_theta_cells: int
    retained_modes: np.ndarray
    sampled_antjy: np.ndarray
    sampled_metric_factor: np.ndarray
    sampled_weighted_current: np.ndarray
    retained_coefficients: np.ndarray

    def provenance(self) -> dict[str, Any]:
        mesh = self.geometry.mesh
        return {
            "schema": "INPUT_ONLY_TORIC_EQUIVALENT_ANTENNA_SOURCE_V1",
            "case": self.geometry.case,
            "source_input": str(self.geometry.input_path),
            "source_input_sha256": sha256(self.geometry.input_path),
            "source_ntt": int(self.source_ntt),
            "mesh_theta_cells": int(self.mesh_theta_cells),
            "retained_modes": self.retained_modes.tolist(),
            "retained_coefficients_real": self.retained_coefficients.real.tolist(),
            "retained_coefficients_imag": self.retained_coefficients.imag.tolist(),
            "effective_radial_mesh": {
                "nelm": int(mesh.nelm),
                "nelpla": int(mesh.nelpla),
                "nelvac": int(mesh.nelvac),
                "jpsant_one_based": int(mesh.jpsant_one_based),
                "psiant_requested": float(mesh.psiant_requested),
                "psiant_effective": float(mesh.psiant_effective),
                "psimax_requested": float(mesh.psimax_requested),
                "psimax_effective": float(mesh.psimax_effective),
            },
            "current_direction": (
                "TORIC local eta = cos(pitch)*e_theta - sin(pitch)*e_phi"
            ),
            "weak_source_normalization": (
                "K_eta=(k0^2/J0)*sum_m(c_m exp(i m theta))/"
                "(R*ds_polygon/dtheta)"
            ),
            "source_construction": (
                "sample antjy on the source NTT grid; divide by "
                "trhs*tntovj; FFT with exp(-i*m*theta); retain the requested "
                "m band; map to the exact mesh polygon"
            ),
            "solution_derived_input_used": False,
            "toric_field_matrix_trace_or_solution_used": False,
            "diagnostic_role": (
                "independent input-only source with TORIC-equivalent weak "
                "normalization; suitable for the strict end-to-end benchmark"
            ),
        }


def _fft_coefficients(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    samples = np.asarray(values, dtype=np.complex128)
    if samples.ndim != 1 or samples.size < 8 or samples.size % 2:
        raise ValueError("source samples must have one even dimension >= 8")
    modes = np.arange(-samples.size // 2, samples.size // 2, dtype=int)
    coefficients = np.fft.fftshift(np.fft.fft(samples) / samples.size)
    return modes, coefficients


def build_input_only_toric_equivalent_source(
    provider: Any,
    case: str,
    input_path: str | Path,
    retained_modes: Iterable[int],
    *,
    source_ntt: int | None = None,
    mesh_theta_cells: int = 64,
    amplitude: float = 1.0,
) -> InputOnlyToricEquivalentSourceRecord:
    """Build a strict TORIC-equivalent source using only namelist input."""

    geometry = ToricEquvacInputGeometry(case, input_path)
    input_ntt = int(geometry.values["ntt"])
    ntt = input_ntt if source_ntt is None else int(source_ntt)
    mesh_count = int(mesh_theta_cells)
    modes = np.asarray(tuple(int(mode) for mode in retained_modes), dtype=int)
    if ntt < 2 * modes.size or ntt % 2:
        raise ValueError("source_ntt must be even and at least twice NMOD")
    if mesh_count < modes.size + 1 or mesh_count % 2:
        raise ValueError("mesh_theta_cells must resolve the retained mode band")
    if not np.array_equal(modes, np.arange(modes[0], modes[-1] + 1)):
        raise ValueError("retained modes must be one contiguous interval")
    if not np.isfinite(float(amplitude)):
        raise ValueError("source amplitude must be finite")

    antjy, weighted, source_metric = geometry.discrete_current_density(ntt)
    full_modes_source, full_coefficients_source = _fft_coefficients(weighted)
    lookup = {int(mode): index for index, mode in enumerate(full_modes_source)}
    missing = [int(mode) for mode in modes if int(mode) not in lookup]
    if missing:
        raise ValueError(f"source FFT does not contain retained modes {missing}")
    retained_coefficients = np.asarray(
        [full_coefficients_source[lookup[int(mode)]] for mode in modes],
        dtype=np.complex128,
    )

    theta_mesh = TWO_PI * np.arange(mesh_count, dtype=float) / mesh_count
    mesh_metric = geometry.antenna_metric(theta_mesh)
    pitch_sine, pitch_cosine, _, _ = provider._pitch(1.0)
    basis = toric_local_basis(
        mesh_metric["tdxt"],
        mesh_metric["tdzt"],
        float(pitch_sine),
        float(pitch_cosine),
    )

    # ToricAntennaSource requires full arrays with one entry per polygon
    # vertex.  The strict weak map uses the separately stored retained band;
    # zero placeholders make accidental use of an unresolved full spectrum
    # impossible.
    full_modes_mesh = np.arange(-mesh_count // 2, mesh_count // 2, dtype=int)
    full_coefficients_mesh = np.zeros(mesh_count, dtype=np.complex128)
    retained_im = np.arange(1, modes.size + 1, dtype=int)
    retained_indices = 1 + 2 * (1 + (retained_im - 1) * 3)
    source = ToricAntennaSource(
        theta_nodes=theta_mesh,
        metric_factor_nodes=(mesh_metric["trhs"] * mesh_metric["tntovj"]),
        local_basis_nodes=basis,
        full_modes=full_modes_mesh,
        full_coefficients=full_coefficients_mesh,
        retained_modes=modes,
        retained_coefficients=retained_coefficients,
        retained_rhs=1.0j * retained_coefficients,
        retained_im=retained_im,
        retained_rhs_indices_1based=retained_indices,
        antenna_rz_nodes=mesh_metric["rz_m"],
        nvrb=3,
        normalization_ampere_per_metre=float(amplitude),
    )
    return InputOnlyToricEquivalentSourceRecord(
        source=source,
        geometry=geometry,
        source_ntt=ntt,
        mesh_theta_cells=mesh_count,
        retained_modes=modes,
        sampled_antjy=np.asarray(antjy, dtype=float),
        sampled_metric_factor=np.asarray(
            source_metric["trhs"] * source_metric["tntovj"], dtype=float
        ),
        sampled_weighted_current=np.asarray(weighted, dtype=float),
        retained_coefficients=retained_coefficients,
    )

