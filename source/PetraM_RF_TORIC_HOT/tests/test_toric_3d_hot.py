import unittest

import numpy as np

from petram.phys.common.toric_3d import (
    Toric3DPoint,
    Toric3DFLRBackend,
    _normal_perpendicular,
    pml_transform_direction,
)
from petram.phys.common.toric_dieltn import evaluate_toric_dieltn_response
from petram.phys.common.toric_flr import approximate_flr_roots
from petram.phys.common.toric_flr_3d_mfem import _operator
from petram.phys.common.toric_hot_complex import epsilonr_pl_hot_complex
from petram.phys.common.toric_hot_complex import epsilonr_toric_hdielt
from petram.phys.common.toric_wave_branch import paired_wave_numbers
from petram.phys.phys_const import epsilon0


class Toric3DHotTests(unittest.TestCase):
    def setUp(self):
        self.omega = 2.0 * np.pi * 27.0e6
        self.data = Toric3DPoint.from_values(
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

    def test_local_tensor_rotation_is_exact(self):
        coeffs, response = evaluate_toric_dieltn_response(
            omega=self.omega,
            B=self.data.B,
            n_parallel=0.8 + 0.04j,
            electron_temperature_ev=self.data.electron_temperature_ev,
            electron_density_m3=self.data.electron_density_m3,
            ion_temperatures_ev=self.data.ion_temperatures_ev,
            ion_densities_m3=self.data.ion_densities_m3,
            ion_masses_kg=self.data.ion_masses_kg,
            ion_charges_e=self.data.ion_charges_e,
            kperp_direction=self.data.kpe_vec,
        )
        np.testing.assert_allclose(
            response.Q.T @ response.K_physical @ response.Q,
            response.K_local,
            rtol=1.0e-12,
            atol=1.0e-12,
        )
        self.assertTrue(np.isfinite(response.K_physical).all())
        self.assertTrue(np.isfinite(coeffs.flr.rho))

    def test_toric_normalized_energy_scale_maps_to_si(self):
        from petram.phys.em3d.em3d_toric_hot import EM3D_ToricFLR

        domain = object.__new__(EM3D_ToricFLR)
        root = type("Root", (), {})()
        root.get_freq_omega = lambda: (self.omega / (2.0 * np.pi), self.omega)
        root.get_coeff_norm = lambda: 2.5
        domain.get_root_phys = lambda: root
        expected = epsilon0 * self.omega ** 2 * 2.5
        self.assertAlmostEqual(domain._toric_energy_scale(), expected)
        matrix = np.asarray([[1.0 + 2.0j]])
        np.testing.assert_allclose(
            domain._scale_mixed_value(lambda point: matrix, expected)([0, 0, 0]),
            expected * matrix,
        )

    def test_flr_backend_returns_three_local_roots(self):
        matrix, meta = Toric3DFLRBackend(jobflr=1)(self.omega, self.data)
        self.assertEqual(matrix.shape, (3, 3))
        self.assertEqual(set(meta["roots"]), {"fw", "sw", "bw"})
        self.assertTrue(np.isfinite(matrix).all())

    def test_flr_roots_have_paired_complex_wave_numbers(self):
        data = Toric3DPoint.from_values(
            B=self.data.B,
            electron_density_m3=self.data.electron_density_m3,
            electron_temperature_ev=self.data.electron_temperature_ev,
            ion_densities_m3=self.data.ion_densities_m3,
            ion_temperatures_ev=self.data.ion_temperatures_ev,
            kpa_kpe=[3.0 + 0.1j, 7.0 + 0.5j],
            kpe_vec=self.data.kpe_vec,
            ion_masses_kg=self.data.ion_masses_kg,
            ion_charges_e=self.data.ion_charges_e,
        )
        _, meta = Toric3DFLRBackend(jobflr=1)(self.omega, data)
        for name, pair in meta["nperp_wave_pairs"].items():
            self.assertAlmostEqual(pair["forward"] + pair["backward"], 0.0)
            np.testing.assert_allclose(
                pair["forward"] ** 2, meta["roots"][name], rtol=1.0e-12, atol=1.0e-10
            )
            self.assertGreaterEqual(pair["forward"].imag, -1.0e-14)

    def test_ssfw_backend_uses_the_fast_wave_root(self):
        try:
            from petram.phys.common.toric_3d import Toric3DSSFWBackend
        except ModuleNotFoundError as exc:
            self.skipTest(str(exc))
        try:
            matrix, meta = Toric3DSSFWBackend()(self.omega, self.data)
        except ModuleNotFoundError as exc:
            self.skipTest(str(exc))
        self.assertEqual(matrix.shape, (3, 3))
        self.assertTrue(np.isfinite(matrix).all())
        S = meta["toric_root_coefficients"]["S"]
        D = meta["toric_root_coefficients"]["D"]
        npar2 = meta["n_parallel_used"] ** 2
        expected = (D * D - (npar2 - S) ** 2) / (npar2 - S)
        self.assertAlmostEqual(abs(meta["nperp2"] - expected), 0.0, places=11)
        self.assertEqual(meta["closure"], "toric_real_fw_root_projection")
        self.assertEqual(meta["toric_equivalence"], "strict_local_toric_t4_dieltn_t4_direl_hot")

    def test_toric_hdielt_has_finite_source_level_response(self):
        value = epsilonr_toric_hdielt(
            self.omega,
            self.data.B,
            self.data.ion_temperatures_ev,
            self.data.ion_densities_m3,
            self.data.ion_masses_kg,
            self.data.ion_charges_e,
            self.data.electron_temperature_ev,
            self.data.electron_density_m3,
            3.0,
            20.0,
            41,
        )
        self.assertEqual(value.shape, (3, 3))
        self.assertTrue(np.isfinite(value).all())

    def test_fw_root_reproduces_toric_cold_formula(self):
        npar2 = 0.7
        R, L, S, P = 2.0, 3.0, 2.5, 1.5
        roots = approximate_flr_roots(
            npar2, R, L, S, P, 0.0, 0.0, jobflr=0
        )
        expected = -(npar2 - R) * (npar2 - L) / (npar2 - S)
        self.assertAlmostEqual(roots["fw"].real, expected)

    def test_perpendicular_projection_is_normalized(self):
        direction = _normal_perpendicular(
            np.array([1.0, 2.0, 3.0]),
            np.array([3.0, 1.0, 0.5]),
        )
        self.assertAlmostEqual(np.linalg.norm(direction), 1.0)
        self.assertAlmostEqual(np.dot(direction, [1.0, 2.0, 3.0]), 0.0)

    def test_3d_flr_operator_maps_psi_derivative(self):
        ctj = np.zeros((3, 3, 3), dtype=complex)
        ctj[0, 0, 2] = 2.0
        zero, derivative = _operator(
            ctj,
            np.eye(3),
            np.array([0.0, 0.0, 1.0]),
            np.array([1.0, 0.0, 0.0]),
        )
        np.testing.assert_allclose(zero, 0.0)
        self.assertAlmostEqual(derivative[0, 0, 0], 2.0)
        np.testing.assert_allclose(derivative[1:], 0.0)

    def test_complex_all_harmonic_response_has_real_limit(self):
        try:
            from petram.phys.common.rf_dispersion_lkplasma_numba import (
                epsilonr_pl_hot_std,
            )
        except ModuleNotFoundError as exc:
            self.skipTest(str(exc))

        terms = np.ones((2, 8), dtype=np.int32)
        old = epsilonr_pl_hot_std(
            self.omega,
            self.data.B,
            self.data.ion_temperatures_ev,
            self.data.ion_densities_m3,
            self.data.ion_masses_kg,
            self.data.ion_charges_e.astype(np.int32),
            self.data.electron_temperature_ev,
            self.data.electron_density_m3,
            2.0,
            12.0,
            8,
            terms,
            True,
        )
        new = epsilonr_pl_hot_complex(
            self.omega,
            self.data.B,
            self.data.ion_temperatures_ev,
            self.data.ion_densities_m3,
            self.data.ion_masses_kg,
            self.data.ion_charges_e.astype(np.int32),
            self.data.electron_temperature_ev,
            self.data.electron_density_m3,
            2.0 + 0.0j,
            12.0 + 0.0j,
            8,
            terms,
            True,
        )
        self.assertLess(np.linalg.norm(old - new) / np.linalg.norm(old), 2.0e-5)

    def test_complex_all_harmonic_response_is_finite(self):
        try:
            import scipy.special  # noqa: F401
        except ModuleNotFoundError as exc:
            self.skipTest(str(exc))
        terms = np.ones((2, 8), dtype=np.int32)
        value = epsilonr_pl_hot_complex(
            self.omega,
            self.data.B,
            self.data.ion_temperatures_ev,
            self.data.ion_densities_m3,
            self.data.ion_masses_kg,
            self.data.ion_charges_e.astype(np.int32),
            self.data.electron_temperature_ev,
            self.data.electron_density_m3,
            2.0 + 0.15j,
            12.0 + 2.5j,
            8,
            terms,
            True,
        )
        self.assertTrue(np.isfinite(value).all())

    def test_complex_ssfw_rejects_real_kernel_fallback(self):
        from petram.phys.common.toric_3d import Toric3DSSFWBackend

        data = Toric3DPoint.from_values(
            B=self.data.B,
            electron_density_m3=self.data.electron_density_m3,
            electron_temperature_ev=self.data.electron_temperature_ev,
            ion_densities_m3=self.data.ion_densities_m3,
            ion_temperatures_ev=self.data.ion_temperatures_ev,
            kpa_kpe=[3.0 + 0.2j, 7.0],
            kpe_vec=self.data.kpe_vec,
            ion_masses_kg=self.data.ion_masses_kg,
            ion_charges_e=self.data.ion_charges_e,
        )
        with self.assertRaisesRegex(ValueError, "complex N_parallel/N_perp"):
            Toric3DSSFWBackend(complex_response=False)(self.omega, data)

    def test_outgoing_sqrt_has_one_forward_and_one_reflected_root(self):
        pair = paired_wave_numbers(-4.0 + 0.2j)
        self.assertAlmostEqual(pair.k_forward + pair.k_backward, 0.0)
        self.assertAlmostEqual(pair.k_forward ** 2, pair.k_squared)
        self.assertGreaterEqual(pair.k_forward.imag, 0.0)

    def test_pml_direction_uses_inverse_transpose_stretch(self):
        class PML:
            stretch = 1.0j
            stretch_dir = [True, False, False]
            ref_point_coord = [0.0, 0.0, 0.0]
            pml_width = [1.0, 1.0, 1.0]
            s_order = 1.0

        mapped = pml_transform_direction([1.0, 2.0, 3.0], PML())
        np.testing.assert_allclose(
            mapped([1.0, 0.0, 0.0]),
            [1.0 / (1.0 + 1.0j), 2.0, 3.0],
        )

    def test_em3d_flr_mapping_applies_pml_without_recursion(self):
        """The EM3D adapter must map both FLR directions exactly once."""

        from petram.phys.em3d.em3d_toric_hot import EM3D_ToricFLR

        class PML:
            stretch = 1.0j
            stretch_dir = [True, False, False]
            ref_point_coord = [0.0, 0.0, 0.0]
            pml_width = [1.0, 1.0, 1.0]
            s_order = 1.0

        domain = object.__new__(EM3D_ToricFLR)
        domain._toric_flr_operator = {
            "ctj_plus": np.eye(3),
            "ctj_minus": np.eye(3),
            "Q": np.eye(3),
            "grad_eta": np.asarray([1.0, 2.0, 3.0]),
            "grad_psi": np.asarray([4.0, 5.0, 6.0]),
            "rho": 0.1,
            "lambda_i": 0.2,
        }
        domain.has_pml = lambda: True
        domain.get_pml = lambda: [PML()]

        mapped = domain._mapped_toric_flr_operator()
        np.testing.assert_allclose(
            mapped["grad_eta"]([1.0, 0.0, 0.0]),
            [1.0 / (1.0 + 1.0j), 2.0, 3.0],
        )
        np.testing.assert_allclose(
            mapped["grad_psi"]([1.0, 0.0, 0.0]),
            [4.0 / (1.0 + 1.0j), 5.0, 6.0],
        )


if __name__ == "__main__":
    unittest.main()
