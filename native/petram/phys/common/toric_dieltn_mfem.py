"""MFEM coefficient wrapper for the local collisionless TORIC response.

The wrapper deliberately exposes only a pointwise local tensor.  It is not a
replacement for the nonlocal/FLR operator: the latter is assembled by the
separate ``ToricFLRIntegrator`` path.  Keeping the two coefficients separate
matches TORIC's own split between ``t4_dieltn`` and ``t4_operev``.
"""

from __future__ import annotations

import numpy as np

from petram.mfem_config import use_parallel

if use_parallel:
    import mfem.par as mfem
else:  # pragma: no cover - exercised by a serial MFEM installation
    import mfem.ser as mfem

from .toric_dieltn import ToricDieltnPointwiseEvaluator


class ToricDieltnMatrixCoefficient(mfem.MatrixPyCoefficient):
    """Real/imaginary MFEM view of a pointwise TORIC dielectric tensor.

    ``evaluator`` returns the dimensionless physical tensor ``K``.  ``scale``
    can be used for Petra-M's normalization, for example
    ``-epsilon0*omega**2/cnorm`` when the coefficient is inserted into the
    electric mass term.  The matrix itself is real-valued at the MFEM
    callback boundary; ``set_realimag_mode`` selects which part is exposed.
    """

    use_complex_coefficient = True

    def __init__(
        self,
        evaluator: ToricDieltnPointwiseEvaluator,
        *,
        scale: complex = 1.0 + 0.0j,
        mode: str = "real",
    ):
        if not callable(evaluator):
            raise TypeError("evaluator must be callable")
        if mode not in ("real", "imag"):
            raise ValueError("mode must be 'real' or 'imag'")
        mfem.MatrixPyCoefficient.__init__(self, 3)
        self.evaluator = evaluator
        self.scale = complex(scale)
        self._realimag = mode == "real"

    def set_realimag_mode(self, mode: str) -> None:
        if mode not in ("real", "imag"):
            raise ValueError("mode must be 'real' or 'imag'")
        self._realimag = mode == "real"

    @staticmethod
    def _point(trans, ip) -> np.ndarray:
        point = trans.Transform(ip)
        if hasattr(point, "GetDataArray"):
            return np.asarray(point.GetDataArray(), dtype=float).copy()
        return np.asarray(point, dtype=float).reshape(-1)

    def Eval(self, K, trans, ip):
        point = self._point(trans, ip)
        _, response = self.evaluator(point)
        matrix = self.scale * np.asarray(response.K_physical, dtype=np.complex128)
        if matrix.shape != (3, 3):
            raise ValueError(
                "the TORIC local response must return a 3x3 physical tensor"
            )
        K.SetSize(3, 3)
        return K.Assign(matrix.real if self._realimag else matrix.imag)


class ToricDieltnSubMatrixCoefficient(mfem.MatrixPyCoefficient):
    """MFEM view of a selected physical subblock of the TORIC tensor."""

    use_complex_coefficient = True

    def __init__(
        self,
        evaluator: ToricDieltnPointwiseEvaluator,
        rows=(0, 2),
        cols=(0, 2),
        *,
        scale: complex = 1.0 + 0.0j,
        mode: str = "real",
    ):
        rows = tuple(int(index) for index in rows)
        cols = tuple(int(index) for index in cols)
        if len(rows) == 0 or len(rows) != len(cols):
            raise ValueError("rows and cols must have the same nonzero length")
        if any(index < 0 or index >= 3 for index in rows + cols):
            raise ValueError("rows and cols must contain physical indices 0, 1, or 2")
        if mode not in ("real", "imag"):
            raise ValueError("mode must be 'real' or 'imag'")
        mfem.MatrixPyCoefficient.__init__(self, len(rows))
        self.evaluator = evaluator
        self.rows = rows
        self.cols = cols
        self.scale = complex(scale)
        self._realimag = mode == "real"

    def set_realimag_mode(self, mode: str) -> None:
        if mode not in ("real", "imag"):
            raise ValueError("mode must be 'real' or 'imag'")
        self._realimag = mode == "real"

    @staticmethod
    def _point(trans, ip) -> np.ndarray:
        point = trans.Transform(ip)
        if hasattr(point, "GetDataArray"):
            return np.asarray(point.GetDataArray(), dtype=float).copy()
        return np.asarray(point, dtype=float).reshape(-1)

    def Eval(self, K, trans, ip):
        point = self._point(trans, ip)
        _, response = self.evaluator(point)
        full = self.scale * np.asarray(response.K_physical, dtype=np.complex128)
        matrix = full[np.ix_(self.rows, self.cols)]
        K.SetSize(len(self.rows), len(self.cols))
        return K.Assign(matrix.real if self._realimag else matrix.imag)


class ToricDieltnMassIntegrator(mfem.PyBilinearFormIntegrator):
    """Pointwise local-hot vector mass integrator for an R-Z FE space.

    This avoids relying on a Python ``MatrixPyCoefficient`` callback inside
    MFEM's native ``VectorFEMassIntegrator``.  The tensor is sampled directly
    at each quadrature point, which is also the natural route when B, density,
    temperature, or ``n_parallel`` are spatial callables.
    """

    use_complex_coefficient = True

    def __init__(
        self,
        evaluator: ToricDieltnPointwiseEvaluator,
        rows=(0, 2),
        cols=(0, 2),
        *,
        scale: complex = 1.0 + 0.0j,
        cylindrical_measure: bool = True,
        ir=None,
    ):
        mfem.PyBilinearFormIntegrator.__init__(self, ir)
        rows = tuple(int(index) for index in rows)
        cols = tuple(int(index) for index in cols)
        if rows != (0, 2) or cols != (0, 2):
            raise ValueError("the reduced R-Z integrator currently requires rows/cols=(0,2)")
        self.evaluator = evaluator
        self.rows = rows
        self.cols = cols
        self.scale = complex(scale)
        self.cylindrical_measure = bool(cylindrical_measure)
        self._realimag = True
        self._ir = self.GetIntegrationRule()

    def set_realimag_mode(self, mode: str) -> None:
        if mode not in ("real", "imag"):
            raise ValueError("mode must be 'real' or 'imag'")
        self._realimag = mode == "real"

    @staticmethod
    def _point(trans, ip) -> np.ndarray:
        point = trans.Transform(ip)
        if hasattr(point, "GetDataArray"):
            return np.asarray(point.GetDataArray(), dtype=float).copy()
        return np.asarray(point, dtype=float).reshape(-1)

    @staticmethod
    def _vshape(fe, trans, ip) -> np.ndarray:
        shape = mfem.DenseMatrix(fe.GetDof(), trans.GetSpaceDim())
        fe.CalcVShape(trans, shape)
        return np.asarray(shape.GetDataArray(), dtype=np.complex128).reshape(
            fe.GetDof(), trans.GetSpaceDim()
        ).copy()

    def AssembleElementMatrix(self, el, trans, elmat) -> None:
        self.AssembleElementMatrix2(el, el, trans, elmat)

    def AssembleElementMatrix2(self, trial_fe, test_fe, trans, elmat) -> None:
        if trans.GetSpaceDim() != 2:
            raise ValueError("ToricDieltnMassIntegrator requires a 2D R-Z mesh")
        if self._ir is None:
            order = trial_fe.GetOrder() + test_fe.GetOrder() + trans.OrderW() + 2
            self._ir = mfem.IntRules.Get(trial_fe.GetGeomType(), order)
        nt = test_fe.GetDof()
        nu = trial_fe.GetDof()
        local = np.zeros((nt, nu), dtype=np.complex128)
        for iq in range(self._ir.GetNPoints()):
            ip = self._ir.IntPoint(iq)
            trans.SetIntPoint(ip)
            _, response = self.evaluator(self._point(trans, ip))
            tensor = self.scale * np.asarray(response.K_physical, dtype=np.complex128)
            tensor = tensor[np.ix_(self.rows, self.cols)]
            test_shape = self._vshape(test_fe, trans, ip)
            trial_shape = self._vshape(trial_fe, trans, ip)
            local += np.einsum(
                "ai,ij,bj->ab",
                np.conjugate(test_shape),
                tensor,
                trial_shape,
            ) * float(trans.Weight()) * float(ip.weight) * (
                self._point(trans, ip)[0] if self.cylindrical_measure else 1.0
            )
        elmat.SetSize(nt, nu)
        elmat.Assign(0.0)
        values = local.real if self._realimag else local.imag
        elmat.GetDataArray()[:, :] = np.asarray(values, dtype=float)
