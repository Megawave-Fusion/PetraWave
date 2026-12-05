"""Accurate static condensation for HD07's cancellation-sensitive endpoint equations."""
import numpy as np
from scipy.linalg import lu_factor, lu_solve


def split(values, axis):
    """Round the leading part to a common power-of-two grid in each dot product."""
    peak = np.max(np.abs(values), axis=axis, keepdims=True)
    step = np.ldexp(np.ones_like(peak), np.frexp(peak)[1]-19)
    top = np.rint(values / step) * step
    return np.ascontiguousarray(top, dtype=float), np.ascontiguousarray(values - top, dtype=float)


def extended_product(a, b):
    # 19-bit integer factors allow more than 2048 terms to sum exactly in binary64.
    # Ordinary BLAS rounding in the two remaining products only acts on the small tails.
    c = np.empty((a.shape[0], b.shape[1]), np.clongdouble)
    c[:] = 0
    for a_imag in (False, True):
        raw = a.imag if a_imag else a.real
        ah, al = split(raw, 1)
        for b_imag in (False, True):
            other = b.imag if b_imag else b.real
            bh, bl = split(other, 0)
            full_b = np.ascontiguousarray(other, dtype=float)
            part = (ah @ bh).astype(np.longdouble)
            part += ah @ bl
            part += al @ full_b
            if a_imag and b_imag:
                c.real -= part
            elif a_imag or b_imag:
                c.imag += part
            else:
                c.real += part
    return c


def trace_correction(a, lift, base):
    k = len(base)
    interior = a[k:, k:]
    row = 1 / np.max(abs(interior), axis=1).astype(float)
    aii = np.asarray(interior, complex) * row[:, None]
    col = 1 / np.max(abs(aii), axis=0)
    lu = lu_factor(aii * col, check_finite=False)
    gain = lift.astype(np.clongdouble)
    defect = a[k:, :k] + extended_product(interior, gain)
    gain += col[:, None] * lu_solve(lu, np.asarray(-defect * row[:, None], complex), check_finite=False)
    target = a[:k, :k] + extended_product(a[:k, k:], gain)
    return np.asarray(target-base, complex)


def drive_corrected(blocks, corrections, core, v, vacuum, load):
    """Refine against the accurate condensed operator, using the fast reference factor."""
    from solve_native_input_knot_annulus import adjacent_trace_inverse
    width = len(core)
    rhs = np.zeros((len(blocks)+1, width), np.clongdouble)
    rhs[-1] = v.conj().T @ load
    exterior = v.conj().T @ (vacuum @ v)
    inverse = adjacent_trace_inverse(blocks, width, core.astype(complex), exterior.astype(complex))

    def defect(y):
        r = rhs.copy()
        r[0] -= core @ y[0]
        r[-1] -= v.conj().T @ (vacuum @ (v @ y[-1]))
        for j, (base, delta) in enumerate(zip(blocks, corrections, strict=True)):
            u = y[j:j+2].ravel()
            r[j:j+2] -= ((base @ u) + (delta @ u)).reshape(2, width)
        return r

    y = inverse(rhs).reshape(rhs.shape).astype(np.clongdouble)
    r = defect(y)
    scale = np.linalg.norm(rhs)
    history = [float(np.linalg.norm(r) / scale)]
    for _ in range(8):
        candidate = y + inverse(r).reshape(rhs.shape)
        rr = defect(candidate)
        rel = float(np.linalg.norm(rr) / scale)
        if rel >= history[-1]:
            break
        y, r = candidate, rr
        history.append(rel)
    if not np.isfinite(history).all() or history[-1] >= 1e-9:
        raise ArithmeticError(('Accurate endpoint equations', history))
    return y, history

