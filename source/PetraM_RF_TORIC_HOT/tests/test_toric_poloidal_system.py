import unittest

import numpy as np

from petram.phys.common.toric_poloidal_system import (
    ToricPoloidalSevenBlockAction,
)


class DenseBridge:
    def __init__(self, matrix):
        self.matrix = np.asarray(matrix, dtype=np.complex128)
        self.trial_size = self.matrix.shape[1]

    def matvec(self, vector):
        return self.matrix @ vector


class ToricPoloidalSevenBlockTests(unittest.TestCase):
    def test_action_matches_literal_seven_block_matrix(self):
        rng = np.random.default_rng(20261015)
        e_size = 4
        g_size = 3
        state_size = e_size + 3 * g_size
        hot = rng.normal(size=(state_size, state_size))
        hot = hot + 1.0j * rng.normal(size=hot.shape)
        base = rng.normal(size=(e_size, e_size))
        base = base + 1.0j * rng.normal(size=base.shape)
        derivatives = [rng.normal(size=(g_size, e_size)) for _ in range(3)]
        masses = []
        for _ in range(3):
            factor = rng.normal(size=(g_size, g_size))
            masses.append(factor.T @ factor + np.eye(g_size))
        scale = 0.7 - 0.2j
        action = ToricPoloidalSevenBlockAction(
            DenseBridge(hot),
            e_size,
            g_size,
            derivatives,
            masses,
            base_e_operator=base,
            energy_scale=scale,
        )

        expected = np.zeros((action.size, action.size), dtype=np.complex128)
        expected[:state_size, :state_size] = scale * hot
        expected[:e_size, :e_size] += base
        for component, (derivative, mass) in enumerate(zip(derivatives, masses)):
            g0 = e_size + component * g_size
            g1 = g0 + g_size
            l0 = state_size + component * g_size
            l1 = l0 + g_size
            expected[:e_size, l0:l1] = -derivative.conjugate().T
            expected[g0:g1, l0:l1] = mass.conjugate().T
            expected[l0:l1, :e_size] = -derivative
            expected[l0:l1, g0:g1] = mass
        np.testing.assert_allclose(
            action.explicit_matrix(), expected, rtol=2.0e-14, atol=2.0e-14
        )

        vector = rng.normal(size=action.size) + 1.0j * rng.normal(size=action.size)
        np.testing.assert_allclose(
            action.matvec(vector), expected @ vector, rtol=2.0e-14, atol=2.0e-14
        )

    def test_rejects_inconsistent_block_shapes(self):
        with self.assertRaisesRegex(ValueError, "derivative"):
            ToricPoloidalSevenBlockAction(
                DenseBridge(np.eye(7)),
                4,
                1,
                [np.zeros((2, 4)), np.zeros((1, 4)), np.zeros((1, 4))],
                [np.eye(1), np.eye(1), np.eye(1)],
            )


if __name__ == "__main__":
    unittest.main()
