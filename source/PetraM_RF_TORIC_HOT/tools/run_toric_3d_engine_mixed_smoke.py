"""Smoke test for the opt-in Petra-M engine-level TORIC mixed blocks.

This is deliberately smaller than a Petra-M solver run.  It creates an
``EM3D`` root with a mixed ``EM3D_ToricFLR`` domain, allocates the same one-E
plus twelve-H1 spaces that ``Engine.allocate_fespace`` would create, and
assembles every diagonal/off-diagonal block through the domain hooks used by
``fill_bf`` and ``fill_mixed``.  It also checks the antenna-RHS contract:
the E vector occupies block 0 and all auxiliary blocks start at zero.

Run with the distributed PyMFEM environment, for example::

    mpirun -np 2 python run_toric_3d_engine_mixed_smoke.py
"""

from __future__ import annotations

import json

import numpy as np

import petram.mfem_config as mfem_config

mfem_config.use_parallel = True

from mpi4py import MPI
import mfem.par as mfem

from petram.phys.common.toric_flr_3d_mixed import (
    make_toric_flr_block_vector,
)
from petram.phys.common.toric_ttmp_weak_form import (
    toric_mixed_electron_blocks,
    toric_ttmp_blocks,
)
from petram.phys.em3d.em3d_model import EM3D, EM3D_DefDomain
from petram.phys.em3d.em3d_toric_hot import EM3D_ToricFLR


def _constant_operator():
    ctj = np.zeros((3, 3, 3), dtype=np.complex128)
    ctj[:, :, 0] = np.eye(3)
    ctj[:, :, 1] = 0.1 * np.eye(3)
    ctj[:, :, 2] = 0.2 * np.eye(3)
    corote = np.asarray(
        [[0.8 + 0.1j, -0.2 + 0.05j, 0.3 - 0.04j],
         [0.1 - 0.06j, 0.7 + 0.02j, -0.15 + 0.08j]],
        dtype=np.complex128,
    )
    ttmp_blocks = toric_ttmp_blocks(corote, 0.04 + 0.01j, 1.0, Q=np.eye(3))
    mixed_blocks = toric_mixed_electron_blocks(
        corote, 0.02 - 0.005j, 0.9, -0.3, 1.0, Q=np.eye(3)
    )
    return dict(
        ctj_plus=ctj,
        ctj_minus=ctj,
        Q=np.eye(3),
        grad_eta=np.asarray([1.0, 0.0, 0.0]),
        grad_psi=np.asarray([0.0, 0.0, 1.0]),
        rho=0.2,
        lambda_i=0.3,
        celdbw=0.0j,
        ttmp_blocks=ttmp_blocks,
        mixed_electron_blocks=mixed_blocks,
    )


def _make_root():
    root = EM3D()
    root.ind_vars = "x, y, z"
    root.dep_vars_suffix = ""
    root._global_ns = {}
    root._local_ns = {}
    domains = root.add_node(name="Domain", cls=EM3D_DefDomain)
    domain = domains.add_node(name="Hot", cls=EM3D_ToricFLR)
    domain._sel_index = [-1]
    domain._global_ns = root._global_ns
    domain._local_ns = root._local_ns
    domain.set_toric_flr_operator(
        discretization="mixed",
        **_constant_operator(),
    )
    return root, domain


def _assemble_diagonal(domain, fes, index):
    form = mfem.ParBilinearForm(fes[index])
    if index == 0:
        # This stands for Petra-M's already assembled curl-curl/local-hot
        # terms.  The test then adds the mixed FLR E-E branch to the same
        # diagonal form.
        form.AddDomainIntegrator(
            mfem.VectorFEMassIntegrator(mfem.ConstantCoefficient(0.25))
        )
        domain._add_mixed_energy_integrators(
            form,
            test_index=index,
            trial_index=index,
            test_kind="E",
            trial_kind="E",
            channel_test=0,
            channel_trial=0,
            real=True,
        )
    else:
        domain.add_bf_contribution(None, form, real=True, kfes=index)
    form.Assemble()
    form.Finalize()
    return form.ParallelAssemble()


def _assemble_mixed(domain, row_fes, col_fes, row, col, engine):
    form = mfem.ParMixedBilinearForm(col_fes, row_fes)
    domain.add_mix_contribution(engine, form, row, col, False, real=True)
    form.Assemble()
    form.Finalize()
    return form.ParallelAssemble()


def main():
    comm = MPI.COMM_WORLD
    root, domain = _make_root()
    names = root.dep_vars
    if len(names) != 13:
        raise AssertionError(f"expected 13 mixed variables, got {names}")
    if root.get_fec()[0][1] != "ND_FECollection":
        raise AssertionError("E must remain an H(curl) finite element space")
    if any(kind != "H1_FECollection" for _, kind in root.get_fec()[1:]):
        raise AssertionError("all auxiliary/multiplier spaces must be H1")

    serial_mesh = mfem.Mesh.MakeCartesian3D(
        1, 1, 1, mfem.Element.TETRAHEDRON, 1.0, 1.0, 1.0
    )
    mesh = mfem.ParMesh(comm, serial_mesh)
    fecs = [mfem.ND_FECollection(1, 3)] + [
        mfem.H1_FECollection(1, 3) for _ in range(12)
    ]
    fes = [mfem.ParFiniteElementSpace(mesh, fec) for fec in fecs]
    engine_stub = type("EngineStub", (), {})()
    engine_stub.fespaces = {name: space for name, space in zip(names, fes)}

    diagonal_shapes = []
    for index in (0, 1, 4):
        matrix = _assemble_diagonal(domain, fes, index)
        diagonal_shapes.append([int(matrix.Height()), int(matrix.Width())])

    locations = domain.get_mixedbf_loc()
    mixed_shapes = {}
    for row, col, is_trans, is_conj in locations:
        ri = names.index(row)
        ci = names.index(col)
        matrix = _assemble_mixed(
            domain, fes[ri], fes[ci], row, col, engine_stub
        )
        mixed_shapes[f"{row}<-{col}"] = [
            int(matrix.Height()), int(matrix.Width())
        ]

    e_rhs = mfem.Vector(fes[0].GetTrueVSize())
    e_rhs.Assign(1.0)
    offsets = [0]
    for space in fes:
        offsets.append(offsets[-1] + int(space.GetTrueVSize()))
    system_stub = {"offsets": offsets, "block_names": names}
    rhs = make_toric_flr_block_vector(system_stub, e_rhs=e_rhs)
    rhs.SyncToBlocks()
    if rhs.GetBlock(0).Norml2() <= 0.0:
        raise AssertionError("E/antenna RHS was not placed in block 0")
    if any(rhs.GetBlock(i).Norml2() != 0.0 for i in range(1, 13)):
        raise AssertionError("auxiliary RHS blocks must be zero")

    result = {
        "mpi_size": comm.size,
        "variables": names,
        "diagonal_shapes": diagonal_shapes,
        "mixed_block_count": len(locations),
        "mixed_shapes_sample": dict(
            list(mixed_shapes.items())[:3]
            + list(mixed_shapes.items())[-3:]
        ),
        "global_block_offsets": offsets,
        "rhs_size": int(rhs.Size()),
    }
    if comm.rank == 0:
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
