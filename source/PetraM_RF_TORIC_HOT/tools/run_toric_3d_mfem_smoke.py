"""Small serial MFEM smoke test for the two new EM3D TORIC domains."""

from __future__ import annotations

import numpy as np
import mfem.ser as mfem

from petram.phys.common.toric_3d import (
    Toric3DPoint,
    Toric3DFLRBackend,
    Toric3DMatrixCoefficient,
    Toric3DSSFWBackend,
    profile_from_vtable,
)
from petram.phys.common.toric_flr_3d_mfem import Toric3DFLRIntegrator
from petram.helper.phys_module_util import get_phys_constraints
from petram.phys.em3d.em3d_model import EM3D, EM3D_DefDomain
from petram.phys.em3d.em3d_toric_hot import (
    EM3D_ToricFLR,
    EM3D_ToricSSFW,
)


def assemble_mass(fes, coefficient):
    form = mfem.BilinearForm(fes)
    form.AddDomainIntegrator(mfem.VectorFEMassIntegrator(coefficient))
    form.Assemble()
    form.Finalize()
    matrix = form.SpMat()
    return {
        "ndof": fes.GetNDofs(),
        "nnz": matrix.NumNonZeroElems(),
        "data": np.asarray(matrix.GetDataArray()).copy(),
    }


def assemble_domain(fes, cls):
    root = EM3D()
    root_values = root.attribute_set({})
    for key, value in root_values.items():
        setattr(root, key, value)
    root.freq_txt = "27e6"
    root.ind_vars = "x, y, z"
    root._global_ns = {
        "massu": {"D": 2.0, "H": 1.0},
        "chargez": {"D": 1, "H": 1},
    }
    root._local_ns = {}

    domains = root.add_node(name="Domain", cls=EM3D_DefDomain)
    domain = domains.add_node(name="Hot", cls=cls)
    values = domain.attribute_set({})
    for key, value in values.items():
        setattr(domain, key, value)
    domain._sel_index = [-1]
    domain.sel_index_txt = "all"
    domain._global_ns = root._global_ns
    domain._local_ns = {}
    domain.bext_txt = "[0., 0., 1.]"
    domain.dens_e_txt = "1e19"
    domain.temperature_e_txt = "100."
    domain.dens_i_txt = "1e19"
    domain.temperatures_i_txt = "100."
    domain.temperatures_c_txt = "100."
    domain.mass_txt = "[1.]"
    domain.charge_q_txt = "[1]"
    domain.kpa_kpe_txt = "(3., 7.)"
    domain.kpe_vec_txt = "(1., .2, .1)"
    root.vt.preprocess_params(root)
    domain.vt.preprocess_params(domain)
    domain.vt3.preprocess_params(domain)

    form = mfem.BilinearForm(fes)
    domain.add_bf_contribution(None, form, real=True, kfes=0)
    form.Assemble()
    form.Finalize()
    matrix = form.SpMat()
    data = np.asarray(matrix.GetDataArray()).copy()
    return {
        "ndof": fes.GetNDofs(),
        "nnz": matrix.NumNonZeroElems(),
        "finite": bool(np.isfinite(data).all()),
    }


def main():
    omega = 2.0 * np.pi * 27.0e6
    point = Toric3DPoint.from_values(
        B=[0.0, 0.0, 1.0],
        electron_density_m3=1.0e19,
        electron_temperature_ev=100.0,
        ion_densities_m3=[1.0e19],
        ion_temperatures_ev=[100.0],
        kpa_kpe=[3.0, 7.0],
        kpe_vec=[1.0, 0.2, 0.1],
        ion_masses_kg=[3.343583719e-27],
        ion_charges_e=[1],
    )
    profile = profile_from_vtable(
        (
            point.B,
            point.electron_density_m3,
            point.electron_temperature_ev,
            point.ion_densities_m3,
            point.ion_temperatures_ev,
            point.electron_temperature_ev,
            [point.ion_masses_kg[0] / 1.66053906660e-27],
            point.ion_charges_e,
            point.kpa_kpe,
            point.kpe_vec,
        ),
        ["x", "y", "z"],
        {},
        {},
    )
    mesh = mfem.Mesh.MakeCartesian3D(
        1, 1, 1, mfem.Element.TETRAHEDRON
    )
    fec = mfem.ND_FECollection(1, 3)
    fes = mfem.FiniteElementSpace(mesh, fec)

    results = {}
    for name, backend in (
        ("FLR", Toric3DFLRBackend()),
        ("SSFW", Toric3DSSFWBackend()),
    ):
        coefficient = Toric3DMatrixCoefficient(profile, backend, omega)
        assembled = assemble_mass(fes, coefficient)
        results[name] = {
            "ndof": assembled["ndof"],
            "nnz": assembled["nnz"],
            "finite": bool(np.isfinite(assembled["data"]).all()),
        }

    results["EM3D_domain_FLR"] = assemble_domain(fes, EM3D_ToricFLR)
    results["EM3D_domain_SSFW"] = assemble_domain(fes, EM3D_ToricSSFW)

    ctj = np.zeros((3, 3, 3), dtype=np.complex128)
    ctj[:, :, 0] = np.eye(3)
    ctj[0, 0, 2] = 0.25
    flr_form = mfem.BilinearForm(fes)
    flr_form.AddDomainIntegrator(
        Toric3DFLRIntegrator(
            ctj,
            np.zeros_like(ctj),
            np.eye(3),
            np.array([0.0, 1.0, 0.0]),
            np.array([1.0, 0.0, 0.0]),
            rho=0.0,
            lambda_i=2.0,
        )
    )
    flr_form.Assemble()
    flr_form.Finalize()
    flr_matrix = flr_form.SpMat()
    flr_data = np.asarray(flr_matrix.GetDataArray())
    results["explicit_flr_operator"] = {
        "ndof": fes.GetNDofs(),
        "nnz": flr_matrix.NumNonZeroElems(),
        "finite": bool(np.isfinite(flr_data).all()),
    }

    constraints = get_phys_constraints("em3d")["domain"]
    names = {cls.__name__ for cls in constraints}
    results["registration"] = {
        "EM3D_ToricFLR": "EM3D_ToricFLR" in names,
        "EM3D_ToricSSFW": "EM3D_ToricSSFW" in names,
    }
    for key, value in results.items():
        print(key, value)

    if not all(
        value.get("finite", True) for value in results.values()
        if isinstance(value, dict)
    ):
        raise RuntimeError("non-finite matrix entry in the 3-D TORIC smoke test")
    if not all(results["registration"].values()):
        raise RuntimeError("one of the new EM3D domains was not registered")


if __name__ == "__main__":
    main()
