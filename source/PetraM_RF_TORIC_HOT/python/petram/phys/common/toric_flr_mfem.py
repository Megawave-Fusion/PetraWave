"""MFEM element integrator for the reduced TORIC ion-FLR response.

The reference implementation in :mod:`toric_flr_weak_form` evaluates one
element from already sampled basis arrays.  This module performs the same
contraction inside MFEM at every quadrature point.  It intentionally accepts
one ``trial_kind`` and one ``test_kind`` so it can be used for the separate
Petra-M EM2Da blocks:

``nd``
    the poloidal H(curl) field ``(E_R,E_Z)``;
``h1_phi``
    the scalar unknown ``r E_phi``.

The integrator is not enabled by default.  A future EM2Da option can add it
to the relevant BilinearForm/MixedBilinearForm blocks after the TORIC
``ctjflr`` geometry and normalization have been connected.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .toric_flr_weak_form import make_toric_flr_weak_form

from petram.mfem_config import use_parallel

if use_parallel:
    import mfem.par as mfem
else:  # pragma: no cover - exercised by a serial MFEM installation
    import mfem.ser as mfem


def _as_array(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=np.complex128)


class ToricFLRIntegrator(mfem.PyBilinearFormIntegrator):
    """Assemble one complex/real part of ``T^H alpha T``.

    Parameters after ``lambda_i`` may be constants, Python callables, or
    MFEM scalar/vector/matrix coefficients.  A callable receives the physical
    point ``(R,Z)``.  ``ctj_plus`` and ``ctj_minus`` must have shape ``(3, 3)``.
    ``Q`` is the local-to-physical basis, and
    ``grad_psi`` is ``(dpsi/dR,dpsi/dZ)``.

    ``h1_phi`` uses the EM2Da convention that the scalar finite-element
    unknown is ``u_phi = R E_phi``.  The cylindrical measure contributes a
    factor ``R`` by default; set ``cylindrical_measure=False`` when the
    caller has already included that factor in its coefficient.
    """

    use_complex_coefficient = True

    def __init__(
        self,
        ctj_plus: Any,
        ctj_minus: Any,
        Q: Any,
        grad_psi: Any,
        rho: Any,
        lambda_i: Any,
        *,
        trial_kind: str = "nd",
        test_kind: str | None = None,
        cylindrical_measure: bool = True,
        nd_fd_fraction: float = 1.0e-6,
        ir=None,
    ):
        mfem.PyBilinearFormIntegrator.__init__(self, ir)
        self._ir = self.GetIntegrationRule()
        self.ctj_plus = ctj_plus
        self.ctj_minus = ctj_minus
        self.Q = Q
        self.grad_psi = grad_psi
        self.rho = rho
        self.lambda_i = lambda_i
        self.trial_kind = self._check_kind(trial_kind)
        self.test_kind = self._check_kind(test_kind or trial_kind)
        self.cylindrical_measure = bool(cylindrical_measure)
        if nd_fd_fraction <= 0.0:
            raise ValueError("nd_fd_fraction must be positive")
        self.nd_fd_fraction = float(nd_fd_fraction)
        self._realimag = False

    @staticmethod
    def _check_kind(kind: str) -> str:
        if kind not in ("nd", "h1_phi"):
            raise ValueError("kind must be 'nd' or 'h1_phi'")
        return kind

    def set_realimag_mode(self, mode: str) -> None:
        if mode not in ("real", "imag"):
            raise ValueError("mode must be 'real' or 'imag'")
        self._realimag = mode == "real"

    @staticmethod
    def _point(trans, ip) -> np.ndarray:
        point = trans.Transform(ip)
        return np.asarray(point, dtype=float).reshape(-1)

    @staticmethod
    def _eval(value: Any, trans, ip, shape: tuple[int, ...], name: str) -> np.ndarray:
        """Evaluate an MFEM coefficient, callable, or constant array."""

        if hasattr(value, "Eval"):
            if len(shape) == 0:
                return np.asarray(value.Eval(trans, ip), dtype=np.complex128)
            if len(shape) == 1:
                buffer = mfem.Vector(int(np.prod(shape)))
                value.Eval(buffer, trans, ip)
                result = np.asarray(buffer.GetDataArray(), dtype=np.complex128)
            elif len(shape) == 2:
                buffer = mfem.DenseMatrix(*shape)
                value.Eval(buffer, trans, ip)
                result = np.asarray(buffer.GetDataArray(), dtype=np.complex128)
            else:
                buffer = mfem.Vector(int(np.prod(shape)))
                value.Eval(buffer, trans, ip)
                result = np.asarray(buffer.GetDataArray(), dtype=np.complex128)
            try:
                return result.reshape(shape)
            except ValueError as exc:
                raise ValueError(f"{name} coefficient has the wrong shape") from exc

        if callable(value):
            result = np.asarray(value(ToricFLRIntegrator._point(trans, ip)), dtype=np.complex128)
        else:
            result = np.asarray(value, dtype=np.complex128)
        if result.shape != shape:
            raise ValueError(f"{name} must have shape {shape}, got {result.shape}")
        return result

    @staticmethod
    def _vector_shape(fe, trans, ip) -> np.ndarray:
        shape = mfem.DenseMatrix(fe.GetDof(), trans.GetSpaceDim())
        fe.CalcVShape(trans, shape)
        return np.asarray(shape.GetDataArray(), dtype=np.complex128).reshape(
            fe.GetDof(), trans.GetSpaceDim()
        ).copy()

    @staticmethod
    def _h1_shape_and_gradient(fe, trans, ip) -> tuple[np.ndarray, np.ndarray]:
        shape = mfem.Vector(fe.GetDof())
        fe.CalcShape(ip, shape)
        dshape = mfem.DenseMatrix(fe.GetDof(), fe.GetDim())
        fe.CalcDShape(ip, dshape)
        dshape_dx = mfem.DenseMatrix(fe.GetDof(), trans.GetSpaceDim())
        mfem.Mult(dshape, trans.AdjugateJacobian(), dshape_dx)
        weight = float(trans.Weight())
        if abs(weight) <= np.finfo(float).tiny:
            raise ZeroDivisionError("degenerate element transformation")
        gradient = np.asarray(dshape_dx.GetDataArray(), dtype=np.complex128).reshape(
            fe.GetDof(), trans.GetSpaceDim()
        ) / weight
        return np.asarray(shape.GetDataArray(), dtype=np.complex128).copy(), gradient.copy()

    def _nd_derivative(self, fe, trans, ip, base: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Finite-difference physical R/Z derivatives of an ND shape."""

        sdim = trans.GetSpaceDim()
        if sdim != 2:
            raise ValueError("the reduced TORIC FLR integrator requires a 2D mesh")
        point = self._point(trans, ip)
        jacobian = np.asarray(trans.Jacobian().GetDataArray(), dtype=float)
        scale = max(1.0, float(np.linalg.norm(jacobian)))
        ds = self.nd_fd_fraction * scale

        inverse = mfem.InverseElementTransformation(trans)
        inverse.SetInitialGuessType(3)
        inverse.SetInitialGuess(ip)
        physical = mfem.Vector(sdim)
        ip_plus = mfem.IntegrationPoint()
        ip_minus = mfem.IntegrationPoint()
        values = []
        for axis in range(sdim):
            plus_point = physical.GetDataArray()
            plus_point[:] = point
            plus_point[axis] += ds
            inverse.Transform(physical, ip_plus)
            trans.SetIntPoint(ip_plus)
            plus = self._vector_shape(fe, trans, ip_plus)

            minus_point = physical.GetDataArray()
            minus_point[:] = point
            minus_point[axis] -= ds
            inverse.Transform(physical, ip_minus)
            trans.SetIntPoint(ip_minus)
            minus = self._vector_shape(fe, trans, ip_minus)
            values.append((plus - minus) / (2.0 * ds))

        trans.SetIntPoint(ip)
        if base.shape[1] != 2:
            raise ValueError("ND shape must have two physical components")
        return values[0], values[1]

    def _field_samples(self, fe, trans, ip, kind: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return physical E, dE/dR, dE/dZ arrays as (3, ndof)."""

        nd = fe.GetDof()
        values = np.zeros((3, nd), dtype=np.complex128)
        d_r = np.zeros_like(values)
        d_z = np.zeros_like(values)

        if kind == "nd":
            vshape = self._vector_shape(fe, trans, ip)
            if vshape.shape != (nd, 2):
                raise ValueError("the ND element must provide an R-Z vector shape")
            values[0, :] = vshape[:, 0]
            values[2, :] = vshape[:, 1]
            d_r_shape, d_z_shape = self._nd_derivative(fe, trans, ip, vshape)
            d_r[0, :] = d_r_shape[:, 0]
            d_r[2, :] = d_r_shape[:, 1]
            d_z[0, :] = d_z_shape[:, 0]
            d_z[2, :] = d_z_shape[:, 1]
            return values, d_r, d_z

        scalar, gradient = self._h1_shape_and_gradient(fe, trans, ip)
        radius = float(self._point(trans, ip)[0])
        if abs(radius) <= np.finfo(float).tiny:
            raise ZeroDivisionError("the h1_phi field is singular on the axis")
        values[1, :] = scalar / radius
        d_r[1, :] = gradient[:, 0] / radius - scalar / (radius * radius)
        d_z[1, :] = gradient[:, 1] / radius
        return values, d_r, d_z

    def AssembleElementMatrix(self, el, trans, elmat) -> None:
        self.AssembleElementMatrix2(el, el, trans, elmat)

    def AssembleElementMatrix2(self, trial_fe, test_fe, trans, elmat) -> None:
        if self._ir is None:
            order = (
                trial_fe.GetOrder()
                + test_fe.GetOrder()
                + trans.OrderW()
                + 2
            )
            self._ir = mfem.IntRules.Get(trial_fe.GetGeomType(), order)
        if self._ir is None:
            raise RuntimeError("MFEM did not provide an integration rule")

        te_nd = test_fe.GetDof()
        tr_nd = trial_fe.GetDof()
        matrix = np.zeros((te_nd, tr_nd), dtype=np.complex128)

        for iq in range(self._ir.GetNPoints()):
            ip = self._ir.IntPoint(iq)
            trans.SetIntPoint(ip)
            ctj_plus = self._eval(self.ctj_plus, trans, ip, (3, 3), "ctj_plus")
            ctj_minus = self._eval(self.ctj_minus, trans, ip, (3, 3), "ctj_minus")
            Q = self._eval(self.Q, trans, ip, (3, 3), "Q")
            grad_psi = self._eval(self.grad_psi, trans, ip, (2,), "grad_psi").real
            rho = complex(self._eval(self.rho, trans, ip, (), "rho"))
            lambda_i = complex(self._eval(self.lambda_i, trans, ip, (), "lambda_i"))

            test_values, test_d_r, test_d_z = self._field_samples(
                test_fe, trans, ip, self.test_kind
            )
            trial_values, trial_d_r, trial_d_z = self._field_samples(
                trial_fe, trans, ip, self.trial_kind
            )
            weak = make_toric_flr_weak_form(
                ctj_plus,
                ctj_minus,
                Q,
                grad_psi,
                rho,
                lambda_i,
            )
            local = weak.element_matrix(
                trial_values[np.newaxis, :, :],
                trial_d_r[np.newaxis, :, :],
                trial_d_z[np.newaxis, :, :],
                np.array([1.0 + 0.0j]),
                test_values=test_values[np.newaxis, :, :],
                test_d_r_values=test_d_r[np.newaxis, :, :],
                test_d_z_values=test_d_z[np.newaxis, :, :],
            )

            weight = float(trans.Weight()) * float(ip.weight)
            if self.cylindrical_measure:
                weight *= self._point(trans, ip)[0]
            matrix += local * weight

        elmat.SetSize(te_nd, tr_nd)
        elmat.Assign(0.0)
        output = matrix.real if self._realimag else matrix.imag
        elmat.GetDataArray()[:, :] = np.asarray(output, dtype=float)
