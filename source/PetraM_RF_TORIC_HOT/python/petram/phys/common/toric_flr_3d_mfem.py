"""Explicit first-order TORIC FLR weak form for a 3-D H(curl) space.

For each circular branch, ctj has shape (3, 3, 3):
ctj[output, local_field, channel], with TORIC channels
``(field, Fourier m, d/dpsi)``.  Q maps local field components to physical
components.  The legacy ``grad_eta`` and ``grad_psi`` argument names denote
the coordinate tangent vectors ``dx/deta`` and ``dx/dpsi``, not the reciprocal
gradients of the coordinate labels.  With TORIC's ``exp(+i*m*eta)`` Fourier
convention, the element integrator evaluates

    T E = c0 E - i*c_m (dx/deta . grad) E
                  + c_psi (dx/dpsi . grad) E.

This is the literal first-order operator structure of TORIC, not a k_perp
stuffed into a dielectric tensor. Derivative samples are formed element
locally by finite differences of physical H(curl) shape functions. It is a
transparent validation adapter; a production run can replace this sampling
with an auxiliary/mixed discretization if needed by the selected MFEM space.
"""

from __future__ import annotations

import numpy as np


def _value(value, point):
    return value(point) if callable(value) else value


def _as_ctj(value, name):
    value = np.asarray(value, dtype=np.complex128)
    if value.shape == (3, 3):
        value = np.broadcast_to(value[:, :, None], (3, 3, 3)).copy()
    if value.shape != (3, 3, 3):
        raise ValueError(f"{name} must have shape (3,3,3)")
    return value


def _operator(
    ctj,
    Q,
    grad_eta,
    grad_psi,
    eta_multiplier=0.0j,
    eta_derivative_factor=-1.0j,
):
    ctj = _as_ctj(ctj, "ctj")
    Q = np.asarray(Q, dtype=float)
    grad_eta = np.asarray(grad_eta, dtype=np.complex128).reshape(3)
    grad_psi = np.asarray(grad_psi, dtype=np.complex128).reshape(3)
    if Q.shape != (3, 3):
        raise ValueError("Q must have shape (3,3)")
    c0 = (ctj[:, :, 0] + eta_multiplier * ctj[:, :, 1]).dot(Q.T)
    ceta = ctj[:, :, 1].dot(Q.T)
    cpsi = ctj[:, :, 2].dot(Q.T)
    derivative = (
        complex(eta_derivative_factor)
        * grad_eta[:, None, None] * ceta[None, :, :]
        + grad_psi[:, None, None] * cpsi[None, :, :]
    )
    return c0, derivative


try:
    from petram.mfem_config import use_parallel
    if use_parallel:
        import mfem.par as mfem
    else:
        import mfem.ser as mfem
except Exception:
    mfem = None


if mfem is not None:

    def _ip_coordinates(ip):
        return np.array([float(ip.x), float(ip.y), float(ip.z)], dtype=float)


    def _copy_ip(ip, coordinates):
        result = mfem.IntegrationPoint()
        result.x = float(coordinates[0])
        result.y = float(coordinates[1])
        result.z = float(coordinates[2])
        result.weight = float(ip.weight)
        return result


    class Toric3DFLRIntegrator(mfem.PyBilinearFormIntegrator):
        """MFEM element integrator for the explicit two-branch FLR form."""

        use_complex_coefficient = True

        def __init__(
            self,
            ctj_plus,
            ctj_minus,
            Q,
            grad_eta,
            grad_psi,
            rho,
            lambda_i,
            *,
            celdbw=0.0j,
            eta_multiplier=0.0j,
            eta_derivative_factor=-1.0j,
            ir=None,
            fd_step=1.0e-6,
            cylindrical_measure=False,
        ):
            mfem.PyBilinearFormIntegrator.__init__(self, ir)
            self.ctj_plus = ctj_plus
            self.ctj_minus = ctj_minus
            self.Q = Q
            self.grad_eta = grad_eta
            self.grad_psi = grad_psi
            self.rho = rho
            self.lambda_i = lambda_i
            self.celdbw = celdbw
            self.eta_multiplier = eta_multiplier
            self.eta_derivative_factor = complex(eta_derivative_factor)
            self.fd_step = float(fd_step)
            self.cylindrical_measure = bool(cylindrical_measure)
            self._realimag = True
            self._ir = ir

        def set_realimag_mode(self, mode):
            if mode not in ("real", "imag"):
                raise ValueError("mode must be real or imag")
            self._realimag = mode == "real"

        @staticmethod
        def _point(trans, ip):
            point = trans.Transform(ip)
            if hasattr(point, "GetDataArray"):
                return np.asarray(point.GetDataArray(), dtype=float).copy()
            return np.asarray(point, dtype=float).reshape(-1)

        @staticmethod
        def _vshape(fe, trans, ip):
            shape = mfem.DenseMatrix(fe.GetDof(), trans.GetSpaceDim())
            if hasattr(fe, "CalcPhysVShape"):
                fe.CalcPhysVShape(trans, shape)
            else:
                fe.CalcVShape(trans, shape)
            return np.asarray(shape.GetDataArray(), dtype=float).reshape(
                fe.GetDof(), trans.GetSpaceDim()
            ).copy()

        def _vshape_and_gradient(self, fe, trans, ip):
            base = _ip_coordinates(ip)
            value = self._vshape(fe, trans, ip).T
            if trans.GetSpaceDim() != 3:
                raise ValueError("Toric3DFLRIntegrator requires a 3-D mesh")
            jac = np.asarray(
                trans.Jacobian().GetDataArray(), dtype=float
            ).reshape(3, 3)
            inv_jac = np.linalg.inv(jac)
            grad_ref = np.zeros((3, 3, fe.GetDof()), dtype=float)
            for j in range(3):
                delta = np.zeros(3)
                delta[j] = self.fd_step
                ip_plus = _copy_ip(ip, base + delta)
                ip_minus = _copy_ip(ip, base - delta)
                trans.SetIntPoint(ip_plus)
                plus = self._vshape(fe, trans, ip_plus).T
                trans.SetIntPoint(ip_minus)
                minus = self._vshape(fe, trans, ip_minus).T
                grad_ref[j, :, :] = (plus - minus) / (2.0 * self.fd_step)
            trans.SetIntPoint(ip)
            grad_phys = np.einsum("jcd,ji->icd", grad_ref, inv_jac)
            return value, grad_phys

        def _branch_matrix(self, ctj, alpha, point, values, gradients):
            c0, derivative = _operator(
                _value(ctj, point),
                _value(self.Q, point),
                _value(self.grad_eta, point),
                _value(self.grad_psi, point),
                eta_multiplier=self.eta_multiplier,
                eta_derivative_factor=self.eta_derivative_factor,
            )
            output = np.einsum("oc,cd->od", c0, values)
            for direction in range(3):
                output += np.einsum(
                    "oc,cd->od", derivative[direction], gradients[direction]
                )
            return output, complex(_value(alpha, point))

        def AssembleElementMatrix(self, el, trans, elmat):
            self.AssembleElementMatrix2(el, el, trans, elmat)

        def AssembleElementMatrix2(self, trial_fe, test_fe, trans, elmat):
            if self._ir is None:
                order = (
                    trial_fe.GetOrder()
                    + test_fe.GetOrder()
                    + trans.OrderW()
                    + 4
                )
                self._ir = mfem.IntRules.Get(trial_fe.GetGeomType(), order)
            nt = test_fe.GetDof()
            nu = trial_fe.GetDof()
            local = np.zeros((nt, nu), dtype=np.complex128)
            for iq in range(self._ir.GetNPoints()):
                ip = self._ir.IntPoint(iq)
                trans.SetIntPoint(ip)
                point = self._point(trans, ip)
                test_values, test_grad = self._vshape_and_gradient(
                    test_fe, trans, ip
                )
                trial_values, trial_grad = self._vshape_and_gradient(
                    trial_fe, trans, ip
                )

                alpha_plus = lambda p: 0.5 * (
                    _value(self.lambda_i, p) + _value(self.celdbw, p)
                )
                alpha_minus = lambda p: 0.5 * (
                    _value(self.rho, p) + _value(self.celdbw, p)
                )
                test_plus, a_plus = self._branch_matrix(
                    self.ctj_plus, alpha_plus, point,
                    test_values, test_grad,
                )
                trial_plus, _ = self._branch_matrix(
                    self.ctj_plus, alpha_plus, point,
                    trial_values, trial_grad,
                )
                test_minus, a_minus = self._branch_matrix(
                    self.ctj_minus, alpha_minus, point,
                    test_values, test_grad,
                )
                trial_minus, _ = self._branch_matrix(
                    self.ctj_minus, alpha_minus, point,
                    trial_values, trial_grad,
                )
                local_q = (
                    np.einsum(
                        "od,oe,o->de",
                        np.conjugate(test_plus),
                        trial_plus,
                        np.full(test_plus.shape[0], a_plus),
                    )
                    + np.einsum(
                        "od,oe,o->de",
                        np.conjugate(test_minus),
                        trial_minus,
                        np.full(test_minus.shape[0], a_minus),
                    )
                )
                measure = float(trans.Weight()) * float(ip.weight)
                if self.cylindrical_measure:
                    measure *= point[0]
                local += measure * local_q
            elmat.SetSize(nt, nu)
            elmat.Assign(0.0)
            elmat.GetDataArray()[:, :] = (
                local.real if self._realimag else local.imag
            )

else:

    class Toric3DFLRIntegrator:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("Toric3DFLRIntegrator requires PyMFEM")


__all__ = ["Toric3DFLRIntegrator"]
