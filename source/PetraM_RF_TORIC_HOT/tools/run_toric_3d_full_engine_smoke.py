"""End-to-end Petra-M ``ParallelEngine`` regression for mixed FLR.

This uses a generated six-tetrahedron mesh.  It exercises the actual
``preprocess_modeldata -> StdSolver`` lifecycle, rather than calling the TORIC
domain hooks with hand-built forms.  The tiny assembled block system is also
passed through Petra-M's configured SuperLU path; the run is only a wiring and
shape regression, not a physical production result.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import petram.mfem_config as mfem_config

mfem_config.use_parallel = True

from mpi4py import MPI
import mfem.par as mfem

from petram.engine import ParallelEngine
from petram.geom.geom_model import MFEM_GeomRoot
from petram.init_model import InitSetting
from petram.mesh.mesh_model import MeshFile, MeshGroup
from petram.mfem_model import (
    MFEM_GeneralRoot,
    MFEM_InitRoot,
    MFEM_MeshRoot,
    MFEM_ModelRoot,
    MFEM_PhysRoot,
    MFEM_SolverRoot,
)
from petram.phys.em3d.em3d_model import EM3D, EM3D_DefBdry, EM3D_DefDomain, EM3D_DefPair
from petram.phys.em3d.em3d_toric_hot import EM3D_ToricFLR
from petram.solver.std_solver_model import StdSolver
from petram.solver.superlu_model import SuperLU


ROOT = Path(__file__).resolve().parents[3]
MESH = Path("/tmp/petram_toric_engine_mixed_smoke.mesh")


def _operator():
    ctj = np.zeros((3, 3, 3), dtype=np.complex128)
    ctj[:, :, 0] = np.eye(3)
    ctj[:, :, 1] = 0.1 * np.eye(3)
    ctj[:, :, 2] = 0.2 * np.eye(3)
    return dict(
        ctj_plus=ctj,
        ctj_minus=ctj,
        Q=np.eye(3),
        # Mimic the complex S^{-T} direction produced by a linear PML.  This
        # makes the real/imag mixed-derivative path part of the end-to-end
        # engine regression rather than testing it only in a standalone form.
        grad_eta=np.asarray([1.0 + 0.2j, 0.0, 0.0]),
        grad_psi=np.asarray([0.0, 0.0, 1.0 + 0.1j]),
        rho=0.2,
        lambda_i=0.3,
        celdbw=0.0j,
    )


def _spatial_local_tensor(point):
    """Nonconstant tensor used to exercise the production provider path."""

    x, y, z = np.asarray(point, dtype=float).reshape(3)
    return np.asarray(
        [
            [2.0 + 0.1 * x, -0.2j, 0.01 * z],
            [0.2j, 2.5 + 0.1 * y, 0.0j],
            [0.01 * z, 0.0j, 3.0 + 0.05 * x],
        ],
        dtype=np.complex128,
    )


def make_model():
    root = MFEM_ModelRoot()
    root.root_path = str(ROOT)

    general = root.add_node(name="General", cls=MFEM_GeneralRoot)
    general.ns_name = "global"
    general.dataset = {}
    root.add_node(name="Geometry", cls=MFEM_GeomRoot)

    mesh_root = root.add_node(name="Mesh", cls=MFEM_MeshRoot)
    mesh_group = mesh_root.add_node(name="MeshGroup1", cls=MeshGroup)
    mesh_file = mesh_group.add_node(name="MeshFile1", cls=MeshFile)
    mesh_file.path = str(MESH)

    phys_root = root.add_node(name="Phys", cls=MFEM_PhysRoot)
    em = phys_root.add_node(name="EM3D1", cls=EM3D)
    em.freq_txt = "27e6"
    em.ind_vars = "x, y, z"
    em.sel_index = "all"
    em.sel_index_txt = "all"

    domains = em.add_node(name="Domain", cls=EM3D_DefDomain)
    domains.sel_index = ["remaining"]
    domains.sel_index_txt = "remaining"
    hot = domains.add_node(name="ToricMixed", cls=EM3D_ToricFLR)
    hot.sel_index = ["all"]
    hot.sel_index_txt = "all"
    hot.toric_flr_job = 0
    hot.toric_flr_boundary_flux = True
    hot.bext_txt = "[0., 0., 1.]"
    hot.dens_e_txt = "1e19"
    hot.temperature_e_txt = "100."
    hot.dens_i_txt = "1e19"
    hot.temperatures_i_txt = "100."
    hot.temperatures_c_txt = "100."
    hot.mass_txt = "[1.]"
    hot.charge_q_txt = "[1]"
    hot.kpa_kpe_txt = "(3., 7.)"
    hot.kpe_vec_txt = "(1., .2, .1)"
    hot.set_toric_local_tensor_provider(_spatial_local_tensor)
    hot.set_toric_flr_operator(discretization="mixed", **_operator())

    em.add_node(name="Boundary", cls=EM3D_DefBdry)
    em.add_node(name="Pair", cls=EM3D_DefPair)

    init_root = root.add_node(name="InitialValue", cls=MFEM_InitRoot)
    init = init_root.add_node(name="InitSetting1", cls=InitSetting)
    init.init_value_txt = "0.0"
    init.phys_model = "EM3D1"
    init.init_path = "~/"

    solver_root = root.add_node(name="Solver", cls=MFEM_SolverRoot)
    standard = solver_root.add_node(name="StdSolver1", cls=StdSolver)
    standard.phys_model = "EM3D1"
    standard.init_setting = "InitSetting1"
    standard.clear_wdir = False
    standard.skip_solve = True
    direct = standard.add_node(name="SuperLU1", cls=SuperLU)
    direct.write_mat = False
    # SuperLU's parallel wrapper requires this flag even for a tiny smoke;
    # the actual solve is still not a production result, only a consistency
    # check that the assembled 13-block operator can pass through the solver.
    direct.use_dist_sol = True
    return root


def main():
    # Do not use the historical local-cylinder mesh here: it is intentionally
    # a much larger regression input.  This end-to-end engine check only needs
    # a six-tetrahedron Cartesian mesh, generated once by rank 0.
    if MPI.COMM_WORLD.rank == 0:
        tiny = mfem.Mesh.MakeCartesian3D(
            1, 1, 1, mfem.Element.TETRAHEDRON, 1.0, 1.0, 1.0
        )
        tiny.Print(str(MESH))
    MPI.COMM_WORLD.Barrier()
    model = make_model()
    model["General"].run()
    engine = ParallelEngine(model=model)
    engine.build_ns()
    solvers = engine.preprocess_modeldata()
    if len(solvers) != 1:
        raise AssertionError(f"expected one solver, got {len(solvers)}")
    # SolveStep owns the StdSolver child in current Petra-M releases.  The
    # child is configured with ``skip_solve`` for the normal driver lifecycle;
    # the direct wrapper may still factor this tiny matrix, which is useful for
    # catching block-size and RHS/solution-layout errors.
    solvers[0].run(engine)
    names = list(engine.dep_vars)
    result = {
        "mpi_size": MPI.COMM_WORLD.size,
        "dep_vars": names,
        "n_dep_vars": len(names),
        "n_fes_vars": len(engine.fes_vars),
        "assembled": bool(engine.is_assembled),
        "spatial_local_tensor_provider": True,
        "block_names": list(engine.assembled_blocks[-1]),
    }
    if MPI.COMM_WORLD.rank == 0:
        output = ROOT / "benchmarks/external_hot/results/production_engine_smoke.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
    if MPI.COMM_WORLD.rank == 0:
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
