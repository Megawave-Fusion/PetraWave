"""Seven-block algebraic system for the exact TORIC poloidal operator.

The unknown order is ``E, G_psi[0:3], lambda_psi[0:3]``.  The first four
blocks enter the six-channel spectral energy operator.  The multipliers
enforce the three weak derivative constraints ``M G - B E = 0``.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _operator_shape(operator: Any) -> tuple[int, int]:
    if hasattr(operator, "shape"):
        return tuple(int(value) for value in operator.shape)
    if hasattr(operator, "Height") and hasattr(operator, "Width"):
        return int(operator.Height()), int(operator.Width())
    array = np.asarray(operator)
    if array.ndim != 2:
        raise TypeError("operator must expose shape or Height/Width")
    return int(array.shape[0]), int(array.shape[1])


def _apply_operator(operator: Any, vector: np.ndarray, *, transpose=False):
    vector = np.asarray(vector, dtype=np.complex128)
    rows, columns = _operator_shape(operator)
    expected = rows if transpose else columns
    output_size = columns if transpose else rows
    if vector.shape != (expected,):
        raise ValueError(f"operator input must have shape {(expected,)}")
    if isinstance(operator, np.ndarray):
        return (np.conjugate(operator).T if transpose else operator) @ vector
    if hasattr(operator, "dot") and not hasattr(operator, "Mult"):
        matrix = operator.conjugate().transpose() if transpose else operator
        return np.asarray(matrix.dot(vector), dtype=np.complex128)
    if not hasattr(operator, "Mult"):
        array = np.asarray(operator, dtype=np.complex128)
        return (np.conjugate(array).T if transpose else array) @ vector

    module_name = operator.__class__.__module__
    if "._ser." in module_name or module_name.startswith("mfem.ser"):
        import mfem.ser as mfem
    else:  # pragma: no cover - selected by the MPI runtime
        import mfem.par as mfem
    result = np.empty(output_size, dtype=np.complex128)
    method = operator.MultTranspose if transpose else operator.Mult
    for is_imaginary, source in enumerate((vector.real, vector.imag)):
        x = mfem.Vector(expected)
        x.GetDataArray()[:] = source
        y = mfem.Vector(output_size)
        method(x, y)
        if is_imaginary:
            result.imag = np.asarray(y.GetDataArray(), dtype=float)
        else:
            result.real = np.asarray(y.GetDataArray(), dtype=float)
    return result


class ToricPoloidalSevenBlockAction:
    """Matrix-free action of the exact spectral energy and constraints."""

    def __init__(
        self,
        spectral_bridge: Any,
        e_size: int,
        g_size: int,
        derivative_matrices,
        mass_matrices,
        *,
        base_e_operator: Any = None,
        energy_scale: complex = 1.0,
    ) -> None:
        self.spectral_bridge = spectral_bridge
        self.e_size = int(e_size)
        self.g_size = int(g_size)
        self.derivative_matrices = tuple(derivative_matrices)
        self.mass_matrices = tuple(mass_matrices)
        self.base_e_operator = base_e_operator
        self.energy_scale = complex(energy_scale)
        if self.e_size < 1 or self.g_size < 1:
            raise ValueError("E and G block sizes must be positive")
        if len(self.derivative_matrices) != 3 or len(self.mass_matrices) != 3:
            raise ValueError("three derivative and three mass matrices are required")
        for derivative in self.derivative_matrices:
            if _operator_shape(derivative) != (self.g_size, self.e_size):
                raise ValueError("derivative matrices must have shape (g_size,e_size)")
        for mass in self.mass_matrices:
            if _operator_shape(mass) != (self.g_size, self.g_size):
                raise ValueError("mass matrices must have shape (g_size,g_size)")
        if base_e_operator is not None and _operator_shape(base_e_operator) != (
            self.e_size,
            self.e_size,
        ):
            raise ValueError("base E operator must have shape (e_size,e_size)")
        self.state_size = self.e_size + 3 * self.g_size
        self.size = self.e_size + 6 * self.g_size
        bridge_size = getattr(spectral_bridge, "local_size", None)
        if bridge_size is None:
            bridge_size = getattr(spectral_bridge, "trial_size", None)
        if bridge_size is not None and int(bridge_size) != self.state_size:
            raise ValueError("spectral bridge size does not match E+3G state")

    def matvec(self, vector: np.ndarray) -> np.ndarray:
        vector = np.asarray(vector, dtype=np.complex128)
        if vector.shape != (self.size,):
            raise ValueError(f"vector must have shape {(self.size,)}")
        result = np.zeros(self.size, dtype=np.complex128)
        state = vector[: self.state_size]
        result[: self.state_size] += self.energy_scale * self.spectral_bridge.matvec(
            state
        )
        electric = state[: self.e_size]
        if self.base_e_operator is not None:
            result[: self.e_size] += _apply_operator(
                self.base_e_operator, electric
            )

        for component, (derivative, mass) in enumerate(
            zip(self.derivative_matrices, self.mass_matrices)
        ):
            g_start = self.e_size + component * self.g_size
            g_stop = g_start + self.g_size
            lambda_start = self.state_size + component * self.g_size
            lambda_stop = lambda_start + self.g_size
            auxiliary = vector[g_start:g_stop]
            multiplier = vector[lambda_start:lambda_stop]

            result[: self.e_size] -= _apply_operator(
                derivative, multiplier, transpose=True
            )
            result[g_start:g_stop] += _apply_operator(
                mass, multiplier, transpose=True
            )
            result[lambda_start:lambda_stop] += (
                _apply_operator(mass, auxiliary)
                - _apply_operator(derivative, electric)
            )
        return result

    def explicit_matrix(self) -> np.ndarray:
        identity = np.eye(self.size, dtype=np.complex128)
        return np.column_stack(
            [self.matvec(identity[:, column]) for column in range(self.size)]
        )


def make_mfem_complex_operator(action: ToricPoloidalSevenBlockAction, *, parallel):
    """Wrap a complex seven-block action as an MFEM ``ComplexOperator``."""

    if parallel:
        import mfem.par as mfem
    else:
        import mfem.ser as mfem

    class PartOperator(mfem.PyOperator):
        def __init__(self, imaginary):
            mfem.PyOperator.__init__(self, action.size)
            self.imaginary = bool(imaginary)

        def Mult(self, x, y):
            source = np.asarray(x.GetDataArray(), dtype=float)
            value = action.matvec(source.astype(np.complex128))
            y.GetDataArray()[:] = value.imag if self.imaginary else value.real

    real = PartOperator(False)
    imaginary = PartOperator(True)
    operator = mfem.ComplexOperator(real, imaginary, False, False, False)
    operator._real_operator = real
    operator._imag_operator = imaginary
    operator._toric_action = action
    return operator


__all__ = [
    "ToricPoloidalSevenBlockAction",
    "make_mfem_complex_operator",
]
