import unittest

import numpy as np

from petram.phys.common.toric_poloidal_mfem import (
    rotate_toroidal_geometry,
    toroidal_gauss_quadrature,
)

try:
    import petram.mfem_config as mfem_config

    mfem_config.use_parallel = False
    import mfem.ser as mfem
    MFEM_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - optional MFEM test
    mfem = None
    MFEM_IMPORT_ERROR = repr(exc)


class ToricToroidalGeometryTests(unittest.TestCase):
    def test_cellwise_gauss_rule_integrates_polynomial(self):
        edges = np.asarray([-0.2, 0.1, 0.37, 0.9])
        points, weights = toroidal_gauss_quadrature(edges, order=3)
        for power in range(6):
            actual = np.sum(weights * points**power)
            expected = (edges[-1] ** (power + 1) - edges[0] ** (power + 1)) / (
                power + 1
            )
            self.assertAlmostEqual(actual, expected, places=13)

    def test_points_and_local_basis_rotate_covariantly(self):
        theta = 2.0 * np.pi * np.arange(12) / 12
        points = np.column_stack(
            (2.0 + 0.3 * np.cos(theta), np.zeros(theta.size), 0.4 * np.sin(theta))
        )
        e_psi = np.column_stack((np.cos(theta), np.zeros(theta.size), np.sin(theta)))
        e_eta = np.column_stack((-np.sin(theta), np.zeros(theta.size), np.cos(theta)))
        e_parallel = np.repeat([[0.0, 1.0, 0.0]], theta.size, axis=0)
        basis = np.stack((e_psi, e_eta, e_parallel), axis=2)
        rotated_points, rotated_basis = rotate_toroidal_geometry(
            points, basis, 0.43
        )
        rotated_field, _ = rotate_toroidal_geometry(
            np.repeat([[0.7, -0.2, 0.5]], theta.size, axis=0), basis, 0.43
        )
        np.testing.assert_allclose(
            np.einsum("tpc,tp->tc", rotated_basis, rotated_field),
            np.einsum("tpc,tp->tc", basis, np.repeat([[0.7, -0.2, 0.5]], theta.size, axis=0)),
            rtol=2.0e-14,
            atol=2.0e-14,
        )
        np.testing.assert_allclose(
            np.linalg.norm(rotated_points[:, :2], axis=1),
            points[:, 0],
            rtol=2.0e-14,
            atol=2.0e-14,
        )


@unittest.skipIf(
    mfem is None,
    "PyMFEM test environment is unavailable: " + str(MFEM_IMPORT_ERROR),
)
class ToricPoloidalMFEMTests(unittest.TestCase):
    @staticmethod
    def ring(ntheta=32):
        theta = 2.0 * np.pi * (np.arange(ntheta) + 0.173) / ntheta
        radial = np.column_stack(
            (np.cos(theta), np.sin(theta), np.zeros(ntheta))
        )
        tangent = np.column_stack(
            (-np.sin(theta), np.cos(theta), np.zeros(ntheta))
        )
        vertical = np.repeat([[0.0, 0.0, 1.0]], ntheta, axis=0)
        basis = np.stack((radial, tangent, vertical), axis=2)
        points = np.column_stack(
            (
                0.5 + 0.31 * np.cos(theta),
                0.5 + 0.27 * np.sin(theta),
                0.43 + 0.04 * np.sin(2.0 * theta),
            )
        )
        return theta, points, basis

    @staticmethod
    def project_constant(fes, value):
        class ConstantVector(mfem.VectorPyCoefficient):
            def __init__(self):
                mfem.VectorPyCoefficient.__init__(self, 3)

            def EvalValue(self, point):
                return value

        field = mfem.GridFunction(fes)
        field.ProjectCoefficient(ConstantVector())
        return np.asarray(field.GetDataArray(), dtype=float).copy()

    def check_geometry(self, element_type, order):
        from petram.phys.common.toric_poloidal_mfem import (
            ToricNedelecRingSampler,
        )

        theta, points, basis = self.ring()
        mesh = mfem.Mesh.MakeCartesian3D(
            3, 3, 2, element_type, 1.0, 1.0, 1.0
        )
        fec = mfem.ND_FECollection(order, 3)
        fes = mfem.FiniteElementSpace(mesh, fec)
        sampler = ToricNedelecRingSampler(fes, points, basis)
        physical = np.asarray([0.7, -1.1, 0.4])
        dofs = self.project_constant(fes, physical)
        expected = np.einsum("tpc,p->tc", basis, physical)
        np.testing.assert_allclose(
            sampler.sample(dofs), expected, rtol=2.0e-12, atol=2.0e-12
        )
        self.assertLess(sampler.maximum_point_mapping_error, 2.0e-13)

        rng = np.random.default_rng(937)
        vector = rng.normal(size=fes.GetTrueVSize()) + 1.0j * rng.normal(
            size=fes.GetTrueVSize()
        )
        local = rng.normal(size=(theta.size, 3)) + 1.0j * rng.normal(
            size=(theta.size, 3)
        )
        weights = 0.4 + rng.random(theta.size)
        left = np.vdot(local, weights[:, None] * sampler.sample(vector))
        right = np.vdot(sampler.adjoint(local, weights), vector)
        self.assertLess(abs(left - right) / max(abs(left), 1.0e-30), 3.0e-13)

    def test_hexahedral_ring_samples_constant_field(self):
        self.check_geometry(mfem.Element.HEXAHEDRON, 2)

    def test_tetrahedral_ring_includes_element_dof_transform(self):
        self.check_geometry(mfem.Element.TETRAHEDRON, 2)

    def test_six_channel_radial_state_sampling_and_adjoint(self):
        from petram.phys.common.toric_poloidal_mfem import (
            ToricRadialStateRingSampler,
        )

        theta, points, basis = self.ring()
        mesh = mfem.Mesh.MakeCartesian3D(
            3, 3, 2, mfem.Element.HEXAHEDRON, 1.0, 1.0, 1.0
        )
        e_fes = mfem.FiniteElementSpace(mesh, mfem.ND_FECollection(2, 3))
        h1_fes = mfem.FiniteElementSpace(mesh, mfem.H1_FECollection(2, 3))
        sampler = ToricRadialStateRingSampler(e_fes, h1_fes, points, basis)
        physical = np.asarray([0.7, -1.1, 0.4])
        electric = self.project_constant(e_fes, physical)
        radial_values = np.asarray([0.25, -0.5, 0.75])
        radial_dofs = []
        for value in radial_values:
            field = mfem.GridFunction(h1_fes)
            field.Assign(float(value))
            radial_dofs.append(
                np.asarray(field.GetDataArray(), dtype=float).copy()
            )
        block = np.concatenate([electric, *radial_dofs])
        sampled = sampler.sample(block)
        local_electric = np.einsum("tpc,p->tc", basis, physical)
        expected = np.empty((theta.size, 6), dtype=np.complex128)
        expected[:, 0::2] = local_electric
        expected[:, 1::2] = radial_values
        np.testing.assert_allclose(sampled, expected, rtol=2.0e-12, atol=2.0e-12)

        rng = np.random.default_rng(57721)
        vector = rng.normal(size=sampler.ndof) + 1.0j * rng.normal(
            size=sampler.ndof
        )
        local = rng.normal(size=(theta.size, 6)) + 1.0j * rng.normal(
            size=(theta.size, 6)
        )
        weights = 0.3 + rng.random(theta.size)
        left = np.vdot(local, weights[:, None] * sampler.sample(vector))
        right = np.vdot(sampler.adjoint(local, weights), vector)
        self.assertLess(abs(left - right) / max(abs(left), 1.0e-30), 3.0e-13)


if __name__ == "__main__":
    unittest.main()
