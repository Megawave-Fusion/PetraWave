"""Check the mixed FLR weak identity after a linear-PML map."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import petram.mfem_config as mfem_config

mfem_config.use_parallel = True

from mpi4py import MPI
import mfem.par as mfem

from petram.phys.common.toric_flr_3d_mixed import (
    Toric3DAuxiliaryDerivativeAssembler,
)
from petram.phys.em3d.em3d_toric_hot import EM3D_ToricFLR


class _LinearPML:
    stretch = 0.4j
    stretch_dir = np.asarray([True, False, False])
    ref_point_coord = np.zeros(3)
    pml_width = np.ones(3)
    s_order = 1.0


class _ConstantField(mfem.VectorPyCoefficient):
    def __init__(self):
        mfem.VectorPyCoefficient.__init__(self, 3)

    def EvalValue(self, x):
        return np.asarray([1.0, 0.0, 0.0])


def _global_l2(vector, comm):
    value = float(vector.Norml2()) ** 2
    return float(np.sqrt(comm.allreduce(value, op=MPI.SUM)))


def _residual_norms(blocks, e_values, aux_fes, comm):
    norms = []
    for matrix in blocks.weak_matrices.values():
        residual = mfem.Vector(aux_fes.GetTrueVSize())
        matrix.Mult(e_values, residual)
        norms.append(_global_l2(residual, comm))
    return norms


def main():
    comm = MPI.COMM_WORLD
    if comm.size != 1:
        raise RuntimeError("run this smoke with exactly one MPI rank")

    domain = object.__new__(EM3D_ToricFLR)
    domain.model_name = "TORIC-FLR"
    domain.toric_flr_discretization = "mixed"
    domain._toric_flr_operator = {
        "ctj_plus": np.zeros((3, 3, 3), dtype=np.complex128),
        "ctj_minus": np.zeros((3, 3, 3), dtype=np.complex128),
        "Q": np.eye(3),
        "grad_eta": np.asarray([1.0, 0.0, 0.0]),
        "grad_psi": np.asarray([0.0, 0.0, 1.0]),
        "rho": 0.0j,
        "lambda_i": 0.0j,
    }
    pml = _LinearPML()
    domain.has_pml = lambda: True
    domain.get_pml = lambda: [pml]
    mapped = domain._mapped_toric_flr_operator()

    point = np.asarray([0.5, 0.25, 0.25])
    direction = np.asarray(mapped["grad_eta"](point), dtype=np.complex128)
    divergence = complex(mapped["div_grad_eta"](point))
    stretch = 1.0 + pml.stretch * point[0]
    expected_direction = np.asarray([1.0 / stretch, 0.0, 0.0])
    expected_divergence = -pml.stretch / (stretch * stretch)

    serial_mesh = mfem.Mesh.MakeCartesian3D(
        1, 1, 1, mfem.Element.TETRAHEDRON, 1.0, 1.0, 1.0
    )
    mesh = mfem.ParMesh(comm, serial_mesh)
    e_fec = mfem.ND_FECollection(1, 3)
    aux_fec = mfem.H1_FECollection(1, 3)
    e_fes = mfem.ParFiniteElementSpace(mesh, e_fec)
    aux_fes = mfem.ParFiniteElementSpace(mesh, aux_fec)
    # The reciprocal linear-PML coefficient is not polynomial.  Use a high
    # order tetrahedral rule so the cancellation test measures the mapping,
    # rather than low-order quadrature error.
    ir = mfem.IntRules.Get(mfem.Geometry.TETRAHEDRON, 16)
    boundary_ir = mfem.IntRules.Get(mfem.Geometry.TRIANGLE, 16)
    field = mfem.ParGridFunction(e_fes)
    field.ProjectCoefficient(_ConstantField())
    e_values = mfem.Vector(e_fes.GetTrueVSize())
    field.GetTrueDofs(e_values)

    full = {}
    volume = {}
    for mode in ("real", "imag"):
        full_blocks = Toric3DAuxiliaryDerivativeAssembler(
            e_fes,
            aux_fes,
            (mapped["grad_eta"], mapped["grad_psi"]),
            direction_divergences=(
                mapped["div_grad_eta"],
                mapped["div_grad_psi"],
            ),
            include_boundary_flux=True,
            realimag=mode,
            ir=ir,
            boundary_ir=boundary_ir,
        ).assemble()
        volume_blocks = Toric3DAuxiliaryDerivativeAssembler(
            e_fes,
            aux_fes,
            (mapped["grad_eta"], mapped["grad_psi"]),
            direction_divergences=(
                mapped["div_grad_eta"],
                mapped["div_grad_psi"],
            ),
            include_boundary_flux=False,
            realimag=mode,
            ir=ir,
            boundary_ir=boundary_ir,
        ).assemble()
        full[mode] = max(_residual_norms(full_blocks, e_values, aux_fes, comm))
        volume[mode] = max(_residual_norms(volume_blocks, e_values, aux_fes, comm))

    result = {
        "mpi_size": comm.size,
        "mapped_direction_error": float(np.max(np.abs(direction - expected_direction))),
        "mapped_divergence_error": float(abs(divergence - expected_divergence)),
        "full_boundary_residual": full,
        "volume_only_control_residual": volume,
    }
    output = Path(__file__).resolve().parents[3] / (
        "benchmarks/external_hot/results/pml_mixed_smoke.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if (
        result["mapped_direction_error"] > 1.0e-13
        or result["mapped_divergence_error"] > 1.0e-13
        or max(full.values()) > 1.0e-10
        or max(volume.values()) < 1.0e-6
    ):
        raise AssertionError(f"PML mixed weak identity failed: {result}")


if __name__ == "__main__":
    main()
