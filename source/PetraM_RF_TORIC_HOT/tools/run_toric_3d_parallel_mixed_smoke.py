"""Small parallel-MFEM smoke test for the TORIC FLR mixed assembly.

The test is intentionally small.  It checks that the local volume-element
boundary flux can be assembled into a ``ParMixedBilinearForm`` and restricted
to true test/trial DOFs without shape or ownership errors.  It can be run
with one or more MPI ranks.
"""

from __future__ import annotations

import json

import numpy as np

import petram.mfem_config as mfem_config

mfem_config.use_parallel = True

from mpi4py import MPI
import mfem.par as mfem

from petram.phys.common.toric_flr_3d_mixed import (
    Toric3DAuxiliaryDerivativeAssembler,
    Toric3DFLRMixedAssembler,
)


class _ConstantField(mfem.VectorPyCoefficient):
    def __init__(self):
        mfem.VectorPyCoefficient.__init__(self, 3)

    def EvalValue(self, x):
        return np.asarray([1.0, 0.0, 0.0])


def _true_values(grid_function, fes):
    values = mfem.Vector(fes.GetTrueVSize())
    grid_function.GetTrueDofs(values)
    return values


def _global_l2(vector, comm):
    local_squared = float(vector.Norml2()) ** 2
    return float(np.sqrt(comm.allreduce(local_squared, op=MPI.SUM)))


def _log(comm, message):
    if comm.rank == 0:
        print(message, flush=True)


def main() -> None:
    comm = MPI.COMM_WORLD

    _log(comm, "parallel-smoke: build meshes")
    serial_mesh = mfem.Mesh.MakeCartesian3D(
        1, 1, 1, mfem.Element.TETRAHEDRON, 1.0, 1.0, 1.0
    )
    mesh = mfem.ParMesh(comm, serial_mesh)
    e_fec = mfem.ND_FECollection(1, 3)
    aux_fec = mfem.H1_FECollection(1, 3)
    e_fes = mfem.ParFiniteElementSpace(mesh, e_fec)
    aux_fes = mfem.ParFiniteElementSpace(mesh, aux_fec)
    directions = (np.asarray([1.0, 0.0, 0.0]), np.asarray([0.0, 0.0, 1.0]))

    _log(comm, "parallel-smoke: assemble full")
    full = Toric3DAuxiliaryDerivativeAssembler(
        e_fes, aux_fes, directions, include_boundary_flux=True
    ).assemble()
    _log(comm, "parallel-smoke: assemble volume")
    volume = Toric3DAuxiliaryDerivativeAssembler(
        e_fes, aux_fes, directions, include_boundary_flux=False
    ).assemble()
    # A linear-PML map makes the directional coefficient complex.  Assemble
    # its imaginary component explicitly; the full boundary identity must
    # still annihilate a constant field, while the volume-only control must
    # retain the uncancelled surface term.
    complex_directions = (
        np.asarray([1.0 + 0.2j, 0.0, 0.0]),
        np.asarray([0.0, 0.0, 1.0 + 0.1j]),
    )
    complex_full = Toric3DAuxiliaryDerivativeAssembler(
        e_fes,
        aux_fes,
        complex_directions,
        include_boundary_flux=True,
        realimag="imag",
    ).assemble()
    complex_volume = Toric3DAuxiliaryDerivativeAssembler(
        e_fes,
        aux_fes,
        complex_directions,
        include_boundary_flux=False,
        realimag="imag",
    ).assemble()

    _log(comm, "parallel-smoke: project field")
    field = mfem.ParGridFunction(e_fes)
    field.ProjectCoefficient(_ConstantField())
    e_values = _true_values(field, e_fes)
    full_residual = mfem.Vector(aux_fes.GetTrueVSize())
    volume_residual = mfem.Vector(aux_fes.GetTrueVSize())
    complex_full_residual = mfem.Vector(aux_fes.GetTrueVSize())
    complex_volume_residual = mfem.Vector(aux_fes.GetTrueVSize())
    full.weak_matrices[(0, 0)].Mult(e_values, full_residual)
    volume.weak_matrices[(0, 0)].Mult(e_values, volume_residual)
    complex_full.weak_matrices[(0, 0)].Mult(e_values, complex_full_residual)
    complex_volume.weak_matrices[(0, 0)].Mult(
        e_values, complex_volume_residual
    )
    _log(comm, "parallel-smoke: compute result")
    complex_full_norm = _global_l2(complex_full_residual, comm)
    complex_volume_norm = _global_l2(complex_volume_residual, comm)
    if complex_full_norm > 1.0e-11 or complex_volume_norm <= 1.0e-8:
        raise AssertionError(
            "complex PML-direction boundary cancellation failed: "
            f"full={complex_full_norm}, volume={complex_volume_norm}"
        )

    ctj = np.zeros((3, 3, 3), dtype=np.complex128)
    ctj[:, :, 0] = np.eye(3)
    ctj[:, :, 1] = 0.1 * np.eye(3)
    ctj[:, :, 2] = 0.2 * np.eye(3)
    base_form = mfem.ParBilinearForm(e_fes)
    base_form.AddDomainIntegrator(
        mfem.VectorFEMassIntegrator(mfem.ConstantCoefficient(0.25))
    )
    base_form.Assemble()
    base_form.Finalize()
    base_matrix = base_form.ParallelAssemble()
    mixed = Toric3DFLRMixedAssembler(
        e_fes,
        aux_fes,
        ctj_plus=ctj,
        ctj_minus=ctj,
        Q=np.eye(3),
        grad_eta=directions[0],
        grad_psi=directions[1],
        rho=0.3,
        lambda_i=0.2,
        include_boundary_flux=True,
    ).assemble(base_matrix=base_matrix)
    mixed_operator = mixed["operator"]
    mixed_complex = Toric3DFLRMixedAssembler(
        e_fes,
        aux_fes,
        ctj_plus=ctj,
        ctj_minus=ctj,
        Q=np.eye(3),
        grad_eta=complex_directions[0],
        grad_psi=complex_directions[1],
        rho=0.3,
        lambda_i=0.2,
        include_boundary_flux=True,
    ).assemble(mode="imag")

    result = {
        "mpi_size": comm.size,
        "e_true_vsize": int(e_fes.GetTrueVSize()),
        "aux_true_vsize": int(aux_fes.GetTrueVSize()),
        "full_matrix_shape": [
            int(full.weak_matrices[(0, 0)].Height()),
            int(full.weak_matrices[(0, 0)].Width()),
        ],
        "full_constant_residual": _global_l2(full_residual, comm),
        "volume_constant_residual": _global_l2(volume_residual, comm),
        "complex_imag_full_residual": complex_full_norm,
        "complex_imag_volume_residual": complex_volume_norm,
        "full_boundary_matrix_is_none": full.boundary_matrices[(0, 0)] is None,
        "mixed_block_shape": [
            int(mixed_operator.Height()),
            int(mixed_operator.Width()),
        ],
        "mixed_offsets": mixed["offsets"],
        "mixed_complex_imag_block_shape": [
            int(mixed_complex["operator"].Height()),
            int(mixed_complex["operator"].Width()),
        ],
    }
    if comm.rank == 0:
        print(json.dumps(result, indent=2, sort_keys=True))

    if result["full_constant_residual"] > 1.0e-11:
        raise RuntimeError("parallel exact boundary flux did not cancel constant residual")
    if result["volume_constant_residual"] < 1.0e-6:
        raise RuntimeError("parallel volume-only control unexpectedly has zero residual")


if __name__ == "__main__":
    main()
