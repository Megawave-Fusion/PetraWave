import unittest

import numpy as np

from petram.phys.common.toric_poloidal_spectral import (
    ToricPoloidalSpectralDielectric,
    ToricPoloidalSpectralGalerkinBridge,
    ToricPoloidalSpectralKernel,
    ToricPoloidalModalKernel,
)


class TestToricPoloidalSpectralDielectric(unittest.TestCase):
    def setUp(self):
        ntheta = 32
        self.theta = 2.0 * np.pi * np.arange(ntheta) / ntheta
        self.modes = np.arange(-5, 6)
        m = self.modes[:, None]
        theta = self.theta[None, :]
        self.operator = ToricPoloidalSpectralDielectric(
            self.theta,
            self.modes,
            epsilon_R=2.0 + 0.03 * m + 0.2 * np.cos(theta),
            epsilon_L=3.0 - 0.02j * m + 0.1j * np.sin(2.0 * theta),
            epsilon_P=4.0 + 0.002 * m * m + 0.15 * np.cos(3.0 * theta),
        )

    def test_modal_matrix_matches_direct_synthesis_and_analysis(self):
        rng = np.random.default_rng(1729)
        field = rng.normal(size=(self.modes.size, 3)) + 1.0j * rng.normal(
            size=(self.modes.size, 3)
        )
        measure = 1.3 + 0.2 * np.cos(self.theta) - 0.1 * np.sin(2.0 * self.theta)
        matrix = self.operator.galerkin_matrix(measure)
        matrix_result = np.einsum("aibj,bj->ai", matrix, field)
        theta_result = measure[:, None] * self.operator.apply_modal_to_theta(field)
        spectrum = np.fft.fft(theta_result, axis=0) / self.theta.size
        direct_result = np.stack(
            [spectrum[int(mode) % self.theta.size] for mode in self.modes]
        )
        self.assertLess(
            np.linalg.norm(matrix_result - direct_result)
            / np.linalg.norm(direct_result),
            2.0e-14,
        )

    def test_toric_sign_is_exact_negative(self):
        positive = self.operator.galerkin_matrix()
        negative = self.operator.galerkin_matrix(toric_sign=True)
        self.assertTrue(np.array_equal(negative, -positive))

    def test_fixed_m0_removes_trial_mode_dependence(self):
        exact = self.operator.galerkin_matrix()
        fixed = self.operator.fixed_m0_galerkin_matrix()
        self.assertGreater(np.linalg.norm(exact - fixed), 0.0)
        zero_index = int(np.flatnonzero(self.modes == 0)[0])
        self.assertLess(
            np.linalg.norm(exact[:, :, zero_index, :] - fixed[:, :, zero_index, :]),
            1.0e-14,
        )

    def test_rejects_aliased_mode_differences(self):
        with self.assertRaisesRegex(ValueError, "mode difference"):
            ToricPoloidalSpectralDielectric(
                self.theta,
                np.asarray([-9, 9]),
                np.ones((2, self.theta.size)),
                np.ones((2, self.theta.size)),
                np.ones((2, self.theta.size)),
            )

    def test_matrix_free_galerkin_bridge_matches_explicit_matrix(self):
        rng = np.random.default_rng(2718)
        ndof = 9
        samples = rng.normal(size=(self.theta.size, 3, ndof))
        samples = samples + 1.0j * rng.normal(size=samples.shape)
        weights = 0.5 + rng.random(self.theta.size)
        bridge = ToricPoloidalSpectralGalerkinBridge(
            [self.operator], [samples], [weights]
        )
        vector = rng.normal(size=ndof) + 1.0j * rng.normal(size=ndof)
        matrix = bridge.explicit_matrix()
        self.assertLess(
            np.linalg.norm(bridge.matvec(vector) - matrix @ vector)
            / np.linalg.norm(matrix @ vector),
            2.0e-14,
        )

    def test_rectangular_multichannel_kernel_and_bridge(self):
        rng = np.random.default_rng(314159)
        local = rng.normal(size=(self.modes.size, self.theta.size, 4, 7))
        local = local + 1.0j * rng.normal(size=local.shape)
        operator = ToricPoloidalSpectralKernel(self.theta, self.modes, local)
        field = rng.normal(size=(self.modes.size, 7))
        field = field + 1.0j * rng.normal(size=field.shape)
        measure = 0.8 + 0.15 * np.cos(2.0 * self.theta)
        matrix = operator.galerkin_matrix(measure)
        modal_result = np.einsum("aobj,bj->ao", matrix, field)
        theta_result = measure[:, None] * operator.apply_modal_to_theta(field)
        spectrum = np.fft.fft(theta_result, axis=0) / self.theta.size
        direct = np.stack(
            [spectrum[int(mode) % self.theta.size] for mode in self.modes]
        )
        np.testing.assert_allclose(modal_result, direct, rtol=2.0e-14, atol=2.0e-14)

        ndof_trial = 8
        ndof_test = 6
        trial = rng.normal(size=(self.theta.size, 7, ndof_trial))
        trial = trial + 1.0j * rng.normal(size=trial.shape)
        test = rng.normal(size=(self.theta.size, 4, ndof_test))
        test = test + 1.0j * rng.normal(size=test.shape)
        weights = 0.25 + rng.random(self.theta.size)
        bridge = ToricPoloidalSpectralGalerkinBridge(
            [operator], [trial], [weights], test_samples=[test], sign=0.7 - 0.2j
        )
        vector = rng.normal(size=ndof_trial) + 1.0j * rng.normal(size=ndof_trial)
        np.testing.assert_allclose(
            bridge.matvec(vector),
            bridge.explicit_matrix() @ vector,
            rtol=3.0e-14,
            atol=3.0e-14,
        )

    def test_full_modal_kernel_uses_same_adjoint_bridge(self):
        rng = np.random.default_rng(161803)
        matrix = rng.normal(size=(self.modes.size, 5, self.modes.size, 6))
        matrix = matrix + 1.0j * rng.normal(size=matrix.shape)
        operator = ToricPoloidalModalKernel(self.theta, self.modes, matrix)
        field = rng.normal(size=(self.modes.size, 6))
        field = field + 1.0j * rng.normal(size=field.shape)
        response = operator.apply_modal(field)
        np.testing.assert_allclose(
            response, np.einsum("aobj,bj->ao", matrix, field)
        )

        trial = rng.normal(size=(self.theta.size, 6, 7))
        trial = trial + 1.0j * rng.normal(size=trial.shape)
        test = rng.normal(size=(self.theta.size, 5, 9))
        test = test + 1.0j * rng.normal(size=test.shape)
        bridge = ToricPoloidalSpectralGalerkinBridge(
            [operator], [trial], [0.2 + rng.random(self.theta.size)],
            test_samples=[test], sign=1.0,
        )
        vector = rng.normal(size=7) + 1.0j * rng.normal(size=7)
        np.testing.assert_allclose(
            bridge.matvec(vector),
            bridge.explicit_matrix() @ vector,
            rtol=3.0e-14,
            atol=3.0e-14,
        )


if __name__ == "__main__":
    unittest.main()
