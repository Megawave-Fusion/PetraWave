import unittest

import numpy as np

from petram.phys.common.toric_flr import (
    approximate_flr_roots,
    complete_flr_roots,
    kperp_from_nperp2,
)
from petram.phys.common.toric_flr_weak_form import (
    FirstOrderOperator,
    assemble_sparse_flr_matrix,
    make_toric_flr_weak_form,
)
from petram.phys.common.toric_copflr_weak_form import (
    ToricCopflrWeakForm,
    make_toric_copflr_weak_form,
)
from petram.phys.common.toric_dieltn import (
    EPS0,
    ToricDieltnPointwiseEvaluator,
    toric_dieltn_coefficients,
    evaluate_toric_dieltn_response,
)
from petram.phys.common.toric_flr_coefficients import (
    M_E,
    MU0,
    Q_E,
    cold_harmonic_flr_coefficients,
    hot_maxwellian_flr_coefficients,
    plasma_dispersion_zeta,
)
from petram.phys.common.toric_mirror_geometry import (
    localize_field,
    make_mirror_toric_flr_point,
    make_mirror_local_geometry,
    validate_postmapped_ctjflr,
)
from petram.phys.common.toric_rotdiv import (
    ToricRotDivMetric,
    toric_copflr,
    toric_ctjflr,
    toric_flr_gram,
)
from petram.phys.common.toric_hot import (
    local_field_aligned_basis,
    local_stix_tensor,
    rotate_local_tensor,
    stix_tensor,
)
from petram.phys.common.toric_hot_backend import MaxwellianHotInput


class ToricHotPrimitiveTests(unittest.TestCase):
    def test_local_basis_is_right_handed_orthonormal(self):
        Q = local_field_aligned_basis(
            np.array([1.0, 2.0, 3.0]),
            kperp_direction=np.array([2.0, -1.0, 0.5]),
        )
        np.testing.assert_allclose(Q.T @ Q, np.eye(3), atol=1.0e-13)
        self.assertGreater(np.linalg.det(Q), 0.0)

    def test_mirror_geometry_uses_grad_psi_and_keeps_rphiz_order(self):
        geom = make_mirror_local_geometry(
            np.array([0.0, 0.0, 1.0]),
            np.array([1.0, 0.0]),
        )
        np.testing.assert_allclose(geom.Q, np.eye(3), atol=1.0e-13)
        field = localize_field(np.array([1.0, 2.0j, 3.0]), geom.Q)
        np.testing.assert_allclose(field, [1.0, 2.0j, 3.0])

    def test_tensor_rotation_round_trip(self):
        Q = local_field_aligned_basis(
            np.array([0.3, 0.2, 1.0]),
            kperp_direction=np.array([1.0, 0.0, 0.1]),
        )
        K = stix_tensor(2.0 + 0.1j, 0.3 - 0.2j, 4.0 + 0.4j)
        Kphys = rotate_local_tensor(K, Q)
        np.testing.assert_allclose(Q.T @ Kphys @ Q, K, atol=1.0e-13)

    def test_local_stix_tensor_returns_same_basis(self):
        K, Q = local_stix_tensor(
            np.array([0.0, 0.0, 1.0]),
            2.0,
            0.5,
            3.0,
            kperp_direction=np.array([1.0, 0.0, 0.0]),
        )
        np.testing.assert_allclose(Q.T @ K @ Q, stix_tensor(2.0, 0.5, 3.0))

    def test_zero_larmor_fast_wave_root(self):
        roots = approximate_flr_roots(
            0.4,
            2.0,
            3.0,
            2.5,
            1.5,
            0.0,
            0.0,
            jobflr=0,
        )
        expected = -(0.4 - 2.0) * (0.4 - 3.0) / (0.4 - 2.5)
        self.assertAlmostEqual(roots["fw"].real, expected)

    def test_complex_root_is_preserved(self):
        roots = approximate_flr_roots(
            0.4 + 0.1j,
            2.0 + 0.1j,
            3.0 - 0.2j,
            2.5 + 0.2j,
            1.5 - 0.1j,
            0.05j,
            0.08 + 0.01j,
            jobflr=1,
        )
        self.assertTrue(all(isinstance(value, complex) for value in roots.values()))
        self.assertNotEqual(kperp_from_nperp2(roots["fw"], 2.0, 3.0).imag, 0.0)

    def test_backend_input_is_explicitly_si_and_normalized(self):
        data = MaxwellianHotInput(
            omega=2.0,
            B=np.array([0.0, 0.0, 1.0]),
            ion_temperatures_ev=[100.0],
            ion_densities_m3=[1.0e19],
            ion_masses_kg=[3.34e-27],
            ion_charges_e=[1],
            electron_temperature_ev=100.0,
            electron_density_m3=1.0e19,
            n_parallel=1.0,
            n_perpendicular=2.0,
        )
        self.assertEqual(data.B.shape, (3,))
        self.assertEqual(data.n_harmonics, 20)

    def test_toric_flr_coefficient_si_conversion(self):
        omega = 1.0e8
        B = np.array([0.0, 0.0, 1.0])
        data = dict(
            omega=omega,
            B=B,
            electron_temperature_ev=100.0,
            electron_density_m3=1.0e19,
            ion_temperatures_ev=[100.0],
            ion_densities_m3=[1.0e19],
            ion_masses_kg=[3.34e-27],
            ion_charges_e=[1],
        )
        coeff = cold_harmonic_flr_coefficients(**data)
        beta_e = MU0 * 1.0e19 * 100.0 * Q_E
        zce = Q_E / (M_E * omega)
        zci = Q_E / (3.34e-27 * omega)
        expected_rho = beta_e / (1.0 - 2.0 * zce) + beta_e / (1.0 + 2.0 * zci)
        expected_li = beta_e / (1.0 + 2.0 * zce) + beta_e / (1.0 - 2.0 * zci)
        self.assertAlmostEqual(coeff.rho.real, expected_rho)
        self.assertAlmostEqual(coeff.lambda_i.real, expected_li)

    def test_hot_flr_coefficient_path_supports_complex_nparallel(self):
        coeff = hot_maxwellian_flr_coefficients(
            omega=1.0e8,
            B=np.array([0.0, 0.0, 1.0]),
            n_parallel=1.0 + 0.1j,
            electron_temperature_ev=100.0,
            electron_density_m3=1.0e19,
            ion_temperatures_ev=[100.0],
            ion_densities_m3=[1.0e19],
            ion_masses_kg=[3.34e-27],
            ion_charges_e=[1],
        )
        self.assertTrue(np.isfinite(coeff.lambda_i))
        self.assertTrue(np.isfinite(coeff.lambda_e))
        self.assertTrue(np.isfinite(coeff.xi_e))
        self.assertNotEqual(coeff.lambda_i.imag, 0.0)

    def test_complete_flr_cubic_has_small_residual(self):
        args = dict(
            npar2=0.7 + 0.02j,
            R=2.0 + 0.01j,
            L=2.5 - 0.03j,
            S=2.25 - 0.01j,
            P=4.0 + 0.1j,
            rho=0.04 + 0.01j,
            lambda_i=0.08 - 0.02j,
            lambda_e=0.01 + 0.002j,
            xi_e=0.003 - 0.001j,
        )
        roots = complete_flr_roots(**args)
        npar2, R, L, S, P = (args[x] for x in ("npar2", "R", "L", "S", "P"))
        rho, li = args["rho"], args["lambda_i"]
        le, xi = args["lambda_e"], args["xi_e"]
        cns, cnr, cnl = npar2 - S, npar2 - R, npar2 - L
        sig = 0.5 * (rho + li)
        cold = 0.5 * (R - L)
        delta = 0.5 * (rho - li)
        aux = 2.0 * (cns * (sig + le) + cold * delta)
        coeff = [
            -sig,
            P * sig - aux + npar2 * (sig + 2.0 * le) + S,
            P * aux + 2.0 * npar2 * cold * xi + S * npar2 - R * L + P * cns,
            P * cnr * cnl,
        ]
        for root in roots.values():
            self.assertLess(abs(np.polyval(coeff, root)), 1.0e-8)

    def test_flr_weak_form_preserves_derivative_dependence(self):
        # One local polarization with a pure d/dpsi contribution.  The
        # resulting element matrix must therefore be nonzero even when the
        # field value samples are zero.
        ctj = np.zeros((3, 3), dtype=np.complex128)
        ctj[0, 2] = 2.0
        weak = make_toric_flr_weak_form(
            ctj,
            ctj,
            np.eye(3),
            np.array([1.0, 0.0]),
            rho=0.4,
            lambda_i=0.6,
        )
        values = np.zeros((1, 3, 2), dtype=np.complex128)
        d_r = np.zeros_like(values)
        d_r[0, 0, :] = [1.0, 3.0]
        d_z = np.zeros_like(values)
        matrix = weak.element_matrix(values, d_r, d_z, np.array([1.0]))
        expected = 2.0 * np.outer([1.0, 3.0], [1.0, 3.0])
        np.testing.assert_allclose(matrix.real, expected)
        np.testing.assert_allclose(matrix.imag, 0.0)

    def test_flr_operator_is_linear_for_a_two_wave_near_field(self):
        ctj = np.zeros((3, 3), dtype=np.complex128)
        ctj[0, 0] = 1.0
        ctj[0, 2] = 0.25
        weak = make_toric_flr_weak_form(
            ctj,
            np.zeros((3, 3)),
            np.eye(3),
            np.array([1.0, 0.0]),
            rho=0.0,
            lambda_i=2.0,
        )
        k1, k2 = 3.0 + 0.4j, -1.5 + 0.2j
        a1, a2 = 0.7 - 0.1j, -0.2 + 0.5j
        e1, e2 = a1, a2
        de1, de2 = 1j * k1 * a1, 1j * k2 * a2
        values = np.zeros((1, 3, 1), dtype=np.complex128)
        d_r = np.zeros_like(values)
        values[0, 0, 0] = e1 + e2
        d_r[0, 0, 0] = de1 + de2
        total = weak.plus.sample_matrix(values, d_r, np.zeros_like(d_r))[0, 0, 0]

        one = []
        for e, de in ((e1, de1), (e2, de2)):
            v = np.zeros_like(values)
            g = np.zeros_like(values)
            v[0, 0, 0] = e
            g[0, 0, 0] = de
            one.append(weak.plus.sample_matrix(v, g, np.zeros_like(g))[0, 0, 0])
        self.assertAlmostEqual(total, one[0] + one[1])

    def test_flr_local_blocks_assemble(self):
        op = FirstOrderOperator(
            zero=np.array([[1.0, 0.0, 0.0]]),
            d_r=np.zeros((1, 3)),
            d_z=np.zeros((1, 3)),
        )
        weak = make_toric_flr_weak_form(
            np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            np.zeros((3, 3)),
            np.eye(3),
            np.array([0.0, 1.0]),
            rho=0.0,
            lambda_i=2.0,
        )
        values = np.zeros((1, 3, 2), dtype=np.complex128)
        values[0, 0, :] = [1.0, 2.0]
        local = weak.element_matrix(values, np.zeros_like(values), np.zeros_like(values), [1.0])
        global_matrix = assemble_sparse_flr_matrix(
            local[np.newaxis, :, :], np.array([[0, 1]]), ndof=2
        )
        np.testing.assert_allclose(global_matrix.real, [[1.0, 2.0], [2.0, 4.0]])

    def test_toric_rotdiv_preserves_raw_ctj_channel_order(self):
        metric = ToricRotDivMetric(
            tcosq=0.8,
            tsinq=0.6,
            tntau=1.7,
            trhs=2.3,
            tgnsq=0.12,
            tntovj=0.9,
            tdxp=0.7,
            tdxt=1.1,
            tdzt=0.9,
            tdntp=0.2,
            tdntt=-0.1,
            tdgt=0.03,
            tdjt=0.04,
            tdqp=0.05,
            tdqt=-0.02,
            tdztp=0.06,
            tdxtp=-0.03,
            tdztt=0.07,
            tdxtt=0.02,
            tkntau=1.4,
            cxtaup=0.8 - 0.3j,
            cxtaum=0.8 + 0.3j,
            akparn=0.4,
            akparm=-0.2,
            aketan=0.1,
            aketam=0.25,
        )
        ctj = toric_ctjflr(metric)
        self.assertEqual(ctj.shape, (2, 3))
        self.assertTrue(np.isfinite(ctj).all())
        gram = toric_flr_gram(ctj[0], 1.2, trjac=2.0)
        np.testing.assert_allclose(gram, gram.conj().T)

    def test_mirror_toric_point_keeps_native_metric_and_postmap_boundary(self):
        metric = ToricRotDivMetric(
            tcosq=1.0,
            tsinq=0.0,
            tntau=1.0,
            trhs=2.0,
            tgnsq=0.0,
            tntovj=1.0,
            tdxp=0.5,
            tdxt=0.0,
            tdzt=1.0,
            tdntp=0.0,
            tdntt=0.0,
            tdgt=0.0,
            tdjt=0.0,
            tdqp=0.0,
            tdqt=0.0,
            tdztp=0.0,
            tdxtp=0.0,
            tdztt=0.0,
            tdxtt=0.0,
            tkntau=1.0,
            cxtaup=1.0 + 0.0j,
            cxtaum=1.0 + 0.0j,
            akparn=0.0,
            akparm=0.0,
            aketan=0.0,
            aketam=1.0,
            trjac=2.0,
        )
        point = make_mirror_toric_flr_point(
            metric,
            np.array([0.0, 0.0, 1.0]),
            np.array([1.0, 0.0]),
            rho=0.2,
            lambda_i=0.3,
        )
        self.assertEqual(point.raw_ctjflr.shape, (2, 3))
        native = point.native_copflr()
        self.assertEqual(native.copflr.shape, (2, 2, 2))
        plus, minus = validate_postmapped_ctjflr(np.eye(3), np.eye(3))
        np.testing.assert_allclose(plus, np.eye(3))
        np.testing.assert_allclose(minus, np.eye(3))

    def test_toric_copflr_uses_distinct_test_and_trial_m(self):
        clb = np.arange(9, dtype=float).reshape(3, 3) + 1j
        crh = 0.5 * clb
        m_test, m_trial = 2.0, -3.0
        cop = toric_copflr(clb, crh, m_test, m_trial)
        total = clb + crh
        expected = (
            total[0, 0]
            + m_test * total[0, 1]
            + m_trial * total[1, 0]
            + m_test * m_trial * total[1, 1]
        )
        self.assertAlmostEqual(cop[0, 0, 0], expected)

    def test_native_copflr_weak_form_has_expected_circular_block_signs(self):
        ctj_plus = np.array([1.0, 0.2, 0.5], dtype=np.complex128)
        ctj_minus = np.array([0.4, -0.1, 0.3], dtype=np.complex128)
        weak = make_toric_copflr_weak_form(
            ctj_plus,
            ctj_minus,
            alpha_plus=0.8 + 0.1j,
            alpha_minus=0.3 - 0.2j,
            trjac=1.5,
            m_test=0.0,
            m_trial=0.0,
        )
        self.assertIsInstance(weak, ToricCopflrWeakForm)
        values = np.array([[1.0, 2.0]], dtype=np.complex128)
        derivatives = np.array([[0.5, -1.0]], dtype=np.complex128)
        matrix = weak.element_matrix(
            values,
            derivatives,
            values,
            derivatives,
            np.array([1.0]),
        )
        self.assertEqual(matrix.shape, (4, 4))
        np.testing.assert_allclose(matrix[2:, :2], -matrix[:2, 2:])
        self.assertTrue(np.isfinite(matrix).all())

    def test_toric_dieltn_returns_stix_and_flr_coefficients_for_complex_nparallel(self):
        data = dict(
            omega=2.0 * np.pi * 27.0e6,
            B=np.array([0.0, 0.0, 0.5]),
            n_parallel=2.0 + 0.15j,
            electron_temperature_ev=100.0,
            electron_density_m3=1.0e19,
            ion_temperatures_ev=[100.0],
            ion_densities_m3=[1.0e19],
            ion_masses_kg=[3.343583719e-27],
            ion_charges_e=[1],
        )
        coeff = toric_dieltn_coefficients(**data)
        bmag = np.linalg.norm(data["B"])
        omega_pe2 = data["electron_density_m3"] * Q_E**2 / (
            EPS0 * M_E * data["omega"]**2
        )
        zce = Q_E * bmag / (M_E * data["omega"])
        omega_pi2 = data["ion_densities_m3"][0] * Q_E**2 / (
            EPS0 * data["ion_masses_kg"][0] * data["omega"]**2
        )
        zci = Q_E * bmag / (data["ion_masses_kg"][0] * data["omega"])
        expected_r = 1.0 - omega_pe2 / (1.0 - zce) - omega_pi2 / (1.0 + zci)
        self.assertAlmostEqual(coeff.R, expected_r)
        self.assertAlmostEqual(coeff.S, 0.5 * (coeff.R + coeff.L))
        self.assertAlmostEqual(coeff.D, 0.5 * (coeff.R - coeff.L))
        self.assertTrue(np.isfinite(coeff.P))
        self.assertNotEqual(coeff.L.imag, 0.0)
        self.assertNotEqual(coeff.flr.lambda_i.imag, 0.0)

        _, response = evaluate_toric_dieltn_response(**data)
        self.assertEqual(response.K_local.shape, (3, 3))
        self.assertTrue(np.isfinite(response.K_physical).all())

    def test_toric_dieltn_pointwise_evaluator_accepts_spatial_providers(self):
        evaluator = ToricDieltnPointwiseEvaluator(
            omega=lambda point: 2.0 * np.pi * (27.0e6 + point[0]),
            B=lambda point: np.array([0.0, 0.0, 0.5 + 0.01 * point[1]]),
            n_parallel=lambda point: 2.0 + 0.1j * point[0],
            electron_temperature_ev=100.0,
            electron_density_m3=1.0e19,
            ion_temperatures_ev=[100.0],
            ion_densities_m3=[1.0e19],
            ion_masses_kg=[3.343583719e-27],
            ion_charges_e=[1],
        )
        coefficients, response = evaluator(np.array([0.2, 0.4]))
        self.assertTrue(np.isfinite(coefficients.P))
        self.assertTrue(np.isfinite(response.K_physical).all())

    def test_toric_dieltn_uses_ion_argument_for_asymptotic_switch(self):
        # Here |x0| > 9 but |x0*(1-zci)| < 9.  The TORIC branch condition is
        # on the latter ion resonance argument, not on x0 itself.
        omega = 2.0 * np.pi * 4.25e6
        mass = 3.343583719e-27
        temperature = 100.0
        B = np.array([0.0, 0.0, 0.5])
        coeff = toric_dieltn_coefficients(
            omega=omega,
            B=B,
            n_parallel=40.0,
            electron_temperature_ev=temperature,
            electron_density_m3=1.0e19,
            ion_temperatures_ev=[temperature],
            ion_densities_m3=[1.0e19],
            ion_masses_kg=[mass],
            ion_charges_e=[1],
        )
        zci = Q_E * np.linalg.norm(B) / (mass * omega)
        vti = np.sqrt(2.0 * temperature * Q_E / (mass * 299792458.0**2))
        x0 = 1.0 / (40.0 * vti)
        argument = x0 * (1.0 - zci)
        expected = -x0 * plasma_dispersion_zeta(argument)
        self.assertGreater(abs(x0), 9.0)
        self.assertLess(abs(argument), 9.0)
        self.assertAlmostEqual(coeff.czi_fundamental[0], expected)


if __name__ == "__main__":
    unittest.main()
