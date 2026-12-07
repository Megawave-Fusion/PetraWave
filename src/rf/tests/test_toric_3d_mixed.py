import unittest

import numpy as np

try:
    import petram.mfem_config as mfem_config

    mfem_config.use_parallel = False
    import mfem.ser as mfem
    MFEM_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - optional MFEM test
    mfem = None
    MFEM_IMPORT_ERROR = repr(exc)


@unittest.skipIf(
    mfem is None,
    "PyMFEM test environment is unavailable: " + str(MFEM_IMPORT_ERROR),
)
class Toric3DMixedTests(unittest.TestCase):
    def test_toric_eta_channel_has_minus_i_derivative_factor(self):
        from petram.phys.common.toric_flr_3d_mfem import _operator

        ctj = np.zeros((3, 3, 3), dtype=np.complex128)
        ctj[0, 0, 1] = 2.5
        _, derivative = _operator(
            ctj,
            np.eye(3),
            np.asarray([1.0, 0.0, 0.0]),
            np.asarray([0.0, 0.0, 1.0]),
        )
        self.assertEqual(derivative[0, 0, 0], -2.5j)
        self.assertEqual(derivative[2, 0, 0], 0.0j)

    def test_curvilinear_tangent_and_fourier_phase_manufactured_solution(self):
        """Distinguish dx/dq from grad(q) and enforce m=-i*d/deta."""

        from petram.phys.common.toric_flr_3d_mixed import (
            Toric3DAuxiliaryDerivativeAssembler,
            _sparse_to_csr,
        )

        alpha = 0.35

        # Non-orthogonal coordinates:
        #   x=eta, y=psi+alpha*eta^2, z=zeta.
        # Hence dx/deta=(1,2*alpha*x,0), dx/dpsi=(0,1,0), while
        # grad(eta)=(1,0,0).  The manufactured scalar component f=y is
        # physically linear, with d_eta f=2*alpha*x and d_psi f=1.
        def tangent_eta(point):
            x = float(np.asarray(point)[0])
            return np.asarray([1.0, 2.0 * alpha * x, 0.0])

        class ManufacturedField(mfem.VectorPyCoefficient):
            def __init__(self):
                mfem.VectorPyCoefficient.__init__(self, 3)

            def EvalValue(self, point):
                _, y, _ = np.asarray(point)
                return np.asarray([y, 0.0, 0.0])

        class EtaDerivative(mfem.PyCoefficient):
            def __init__(self):
                mfem.PyCoefficient.__init__(self)

            def EvalValue(self, point):
                return 2.0 * alpha * float(np.asarray(point)[0])

        mesh = mfem.Mesh.MakeCartesian3D(
            2, 2, 1, mfem.Element.TETRAHEDRON, 1.0, 1.0, 1.0
        )
        e_fec = mfem.ND_FECollection(2, 3)
        aux_fec = mfem.H1_FECollection(2, 3)
        e_fes = mfem.FiniteElementSpace(mesh, e_fec)
        aux_fes = mfem.FiniteElementSpace(mesh, aux_fec)
        field = mfem.GridFunction(e_fes)
        field.ProjectCoefficient(ManufacturedField())
        e_values = np.asarray(field.GetDataArray(), dtype=float).copy()
        constant = mfem.GridFunction(aux_fes)
        constant.Assign(1.0)
        one = np.asarray(constant.GetDataArray(), dtype=float).copy()
        eta_derivative = mfem.GridFunction(aux_fes)
        eta_derivative.ProjectCoefficient(EtaDerivative())
        eta_exact = np.asarray(
            eta_derivative.GetDataArray(), dtype=float
        ).copy()

        common = dict(
            e_fes=e_fes,
            aux_fes=aux_fes,
            directions=(tangent_eta, np.asarray([0.0, 1.0, 0.0])),
            direction_divergences=(0.0, 0.0),
            include_boundary_flux=True,
        )
        real = Toric3DAuxiliaryDerivativeAssembler(
            realimag="real",
            direction_factors=(-1.0j, 1.0),
            **common,
        ).assemble()
        imag = Toric3DAuxiliaryDerivativeAssembler(
            realimag="imag",
            direction_factors=(-1.0j, 1.0),
            **common,
        ).assemble()

        def complex_weak(idir):
            return (
                _sparse_to_csr(real.weak_matrices[(idir, 0)])
                + 1.0j * _sparse_to_csr(imag.weak_matrices[(idir, 0)])
            )

        mass_eta = _sparse_to_csr(real.mass_matrices[0])
        mass_psi = _sparse_to_csr(real.mass_matrices[3])
        eta_scale = max(
            float(np.linalg.norm(mass_eta.dot(eta_exact))), 1.0e-30
        )
        psi_scale = max(float(np.linalg.norm(mass_psi.dot(one))), 1.0e-30)
        eta_residual = float(
            np.linalg.norm(
                mass_eta.dot(-1.0j * eta_exact)
                - complex_weak(0).dot(e_values)
            )
            / eta_scale
        )
        psi_residual = float(
            np.linalg.norm(mass_psi.dot(one) - complex_weak(1).dot(e_values))
            / psi_scale
        )

        wrong_direction = Toric3DAuxiliaryDerivativeAssembler(
            e_fes,
            aux_fes,
            (np.asarray([1.0, 0.0, 0.0]), np.asarray([0.0, 1.0, 0.0])),
            direction_factors=(-1.0j, 1.0),
            include_boundary_flux=True,
            realimag="imag",
        ).assemble()
        wrong_phase = Toric3DAuxiliaryDerivativeAssembler(
            e_fes,
            aux_fes,
            (tangent_eta, np.asarray([0.0, 1.0, 0.0])),
            direction_divergences=(0.0, 0.0),
            direction_factors=(1.0, 1.0),
            include_boundary_flux=True,
            realimag="real",
        ).assemble()
        wrong_direction_residual = float(
            np.linalg.norm(
                mass_eta.dot(-1.0j * eta_exact)
                - 1.0j
                * _sparse_to_csr(
                    wrong_direction.weak_matrices[(0, 0)]
                ).dot(e_values)
            )
            / eta_scale
        )
        wrong_phase_residual = float(
            np.linalg.norm(
                mass_eta.dot(-1.0j * eta_exact)
                - _sparse_to_csr(wrong_phase.weak_matrices[(0, 0)]).dot(e_values)
            )
            / eta_scale
        )

        self.assertLess(eta_residual, 5.0e-11)
        self.assertLess(psi_residual, 5.0e-11)
        self.assertGreater(wrong_direction_residual, 1.0e-2)
        self.assertGreater(wrong_phase_residual, 1.0e-1)

    def test_auxiliary_basis_rotates_energy_and_physical_blocks(self):
        from petram.phys.common.toric_flr_3d_mixed import (
            Toric3DFieldMassIntegrator,
            Toric3DPhysicalMatrixMassIntegrator,
            _sparse_to_csr,
        )

        angle = np.deg2rad(31.0)
        cosine = np.cos(angle)
        sine = np.sin(angle)
        basis = np.asarray(
            [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]]
        )
        mesh = mfem.Mesh.MakeCartesian3D(
            1, 1, 1, mfem.Element.HEXAHEDRON, 1.0, 1.0, 1.0
        )
        fes = mfem.FiniteElementSpace(mesh, mfem.H1_FECollection(1, 3))

        def assemble(integrator):
            form = mfem.BilinearForm(fes)
            form.AddDomainIntegrator(integrator)
            form.Assemble()
            form.Finalize()
            return _sparse_to_csr(form.SpMat())

        unit_mass = assemble(
            mfem.MassIntegrator(mfem.ConstantCoefficient(1.0))
        )

        physical = np.diag([2.0, 5.0, 7.0])
        physical_integrator = Toric3DPhysicalMatrixMassIntegrator(
            physical,
            test_kind="G",
            trial_kind="G",
            test_component=0,
            trial_component=1,
            auxiliary_basis=basis,
        )
        physical_block = assemble(physical_integrator)
        expected_physical = basis[:, 0] @ physical @ basis[:, 1]
        np.testing.assert_allclose(
            physical_block.toarray(),
            expected_physical * unit_mass.toarray(),
            rtol=2.0e-13,
            atol=2.0e-13,
        )

        ctj = np.zeros((3, 3, 3), dtype=np.complex128)
        ctj[:, :, 1] = np.diag([1.0, 2.0, 3.0])
        field_integrator = Toric3DFieldMassIntegrator(
            ctj,
            np.eye(3),
            1.0,
            test_kind="G",
            trial_kind="G",
            test_component=0,
            trial_component=1,
            channel_test=1,
            channel_trial=1,
            auxiliary_basis=basis,
        )
        field_block = assemble(field_integrator)
        mapped = ctj[:, :, 1]
        expected_field = (
            mapped @ basis[:, 0]
        ).conj() @ (mapped @ basis[:, 1])
        np.testing.assert_allclose(
            field_block.toarray(),
            expected_field.real * unit_mass.toarray(),
            rtol=2.0e-13,
            atol=2.0e-13,
        )

    def test_cylindrical_auxiliary_basis_connection_term(self):
        from petram.phys.common.toric_flr_3d_mixed import (
            Toric3DAuxiliaryDerivativeAssembler,
            _sparse_to_csr,
            cylindrical_auxiliary_basis,
            cylindrical_auxiliary_basis_gradient,
        )

        shift = np.asarray([2.0, 0.0, 0.0])

        def basis(point):
            return cylindrical_auxiliary_basis(np.asarray(point) + shift)

        def basis_gradient(point):
            return cylindrical_auxiliary_basis_gradient(np.asarray(point) + shift)

        def azimuthal_direction(point):
            return basis(point)[:, 1]

        class ShiftedAzimuthalField(mfem.VectorPyCoefficient):
            def __init__(self):
                mfem.VectorPyCoefficient.__init__(self, 3)

            def EvalValue(self, point):
                x, y, _ = np.asarray(point) + shift
                return np.asarray([-y, x, 0.0])

        mesh = mfem.Mesh.MakeCartesian3D(
            2, 2, 1, mfem.Element.HEXAHEDRON, 1.0, 1.0, 1.0
        )
        e_fes = mfem.FiniteElementSpace(mesh, mfem.ND_FECollection(1, 3))
        aux_fes = mfem.FiniteElementSpace(mesh, mfem.H1_FECollection(1, 3))
        field = mfem.GridFunction(e_fes)
        field.ProjectCoefficient(ShiftedAzimuthalField())
        e_values = np.asarray(field.GetDataArray(), dtype=float).copy()
        expected = mfem.GridFunction(aux_fes)
        expected.Assign(-1.0)
        g_values = np.asarray(expected.GetDataArray(), dtype=float).copy()

        common = dict(
            e_fes=e_fes,
            aux_fes=aux_fes,
            directions=(azimuthal_direction, np.asarray([0.0, 0.0, 1.0])),
            direction_divergences=(0.0, 0.0),
            auxiliary_basis=basis,
            include_boundary_flux=True,
        )
        covariant = Toric3DAuxiliaryDerivativeAssembler(
            auxiliary_basis_gradient=basis_gradient,
            **common,
        ).assemble()
        missing_connection = Toric3DAuxiliaryDerivativeAssembler(
            auxiliary_basis_gradient=lambda point: np.zeros((3, 3, 3)),
            **common,
        ).assemble()

        mass = _sparse_to_csr(covariant.mass_matrices[0])
        weak = _sparse_to_csr(covariant.weak_matrices[(0, 0)])
        weak_bad = _sparse_to_csr(
            missing_connection.weak_matrices[(0, 0)]
        )
        scale = max(float(np.linalg.norm(mass.dot(g_values))), 1.0e-30)
        residual = float(
            np.linalg.norm(mass.dot(g_values) - weak.dot(e_values)) / scale
        )
        residual_bad = float(
            np.linalg.norm(mass.dot(g_values) - weak_bad.dot(e_values)) / scale
        )
        self.assertLess(residual, 2.0e-12)
        self.assertGreater(residual_bad, 1.0e-3)

    def test_boundary_flux_cancels_constant_field_residual(self):
        from petram.phys.common.toric_flr_3d_mixed import (
            Toric3DAuxiliaryDerivativeAssembler,
            _sparse_to_csr,
        )

        class ConstantField(mfem.VectorPyCoefficient):
            def __init__(self):
                mfem.VectorPyCoefficient.__init__(self, 3)

            def EvalValue(self, x):
                return np.asarray([1.0, 0.0, 0.0])

        mesh = mfem.Mesh.MakeCartesian3D(
            1, 1, 1, mfem.Element.TETRAHEDRON, 1.0, 1.0, 1.0
        )
        e_fes = mfem.FiniteElementSpace(mesh, mfem.ND_FECollection(1, 3))
        aux_fes = mfem.FiniteElementSpace(mesh, mfem.H1_FECollection(1, 3))
        full = Toric3DAuxiliaryDerivativeAssembler(
            e_fes,
            aux_fes,
            (np.asarray([1.0, 0.0, 0.0]), np.asarray([0.0, 0.0, 1.0])),
            include_boundary_flux=True,
        ).assemble()
        volume = Toric3DAuxiliaryDerivativeAssembler(
            e_fes,
            aux_fes,
            (np.asarray([1.0, 0.0, 0.0]), np.asarray([0.0, 0.0, 1.0])),
            include_boundary_flux=False,
        ).assemble()
        field = mfem.GridFunction(e_fes)
        field.ProjectCoefficient(ConstantField())
        values = np.asarray(field.GetDataArray(), dtype=float)
        full_matrix = _sparse_to_csr(full.weak_matrices[(0, 0)])
        volume_matrix = _sparse_to_csr(volume.weak_matrices[(0, 0)])
        residual = full_matrix.dot(values)
        volume_residual = volume_matrix.dot(values)
        self.assertLess(float(np.linalg.norm(residual)), 1.0e-12)
        self.assertGreater(float(np.linalg.norm(volume_residual)), 1.0e-6)
        self.assertGreater(full.boundary_matrices[(0, 0)].nnz, 0)

    def test_weak_derivative_and_full_block_assemble(self):
        from petram.phys.common.toric_flr_3d_mixed import (
            Toric3DAuxiliaryDerivativeAssembler,
            Toric3DFLRMixedAssembler,
        )

        mesh = mfem.Mesh.MakeCartesian3D(
            1, 1, 1, mfem.Element.TETRAHEDRON, 1.0, 1.0, 1.0
        )
        e_fes = mfem.FiniteElementSpace(mesh, mfem.ND_FECollection(1, 3))
        aux_fes = mfem.FiniteElementSpace(mesh, mfem.H1_FECollection(1, 3))
        derivatives = Toric3DAuxiliaryDerivativeAssembler(
            e_fes,
            aux_fes,
            (np.asarray([1.0, 0.0, 0.0]), np.asarray([0.0, 0.0, 1.0])),
        ).assemble()
        self.assertEqual(len(derivatives.weak_matrices), 6)
        for matrix in derivatives.weak_matrices.values():
            self.assertTrue(np.isfinite(np.asarray(matrix.GetDataArray())).all())

        ctj = np.zeros((3, 3, 3), dtype=np.complex128)
        ctj[:, :, 0] = np.eye(3)
        ctj[:, :, 1] = 0.1 * np.eye(3)
        ctj[:, :, 2] = 0.2 * np.eye(3)
        base = mfem.BilinearForm(e_fes)
        base.AddDomainIntegrator(
            mfem.VectorFEMassIntegrator(mfem.ConstantCoefficient(0.25))
        )
        base.Assemble()
        base.Finalize()
        system = Toric3DFLRMixedAssembler(
            e_fes,
            aux_fes,
            ctj_plus=ctj,
            ctj_minus=ctj,
            Q=np.eye(3),
            grad_eta=np.asarray([1.0, 0.0, 0.0]),
            grad_psi=np.asarray([0.0, 0.0, 1.0]),
            rho=0.3,
            lambda_i=0.2,
        ).assemble(base_matrix=base.SpMat())
        self.assertEqual(system["operator"].Height(), system["operator"].Width())
        self.assertGreater(system["energy_matrices"][(0, 0)].NumNonZeroElems(), 0)


if __name__ == "__main__":
    unittest.main()
