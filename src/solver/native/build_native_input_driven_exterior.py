"""Production routines selected from build_native_input_driven_exterior.py for the standalone distribution."""

import numpy as np

from scipy.sparse.linalg import splu

from audit_antenna_to_plasma_transfer_nmod15 import TORIC_C

def refined_columns(a, b):
    row = 1 / abs(a).max(axis=1).toarray().ravel()
    scaled = a.multiply(row[:, None]).tocsc()
    col = 1 / abs(scaled).max(axis=0).toarray().ravel()
    lu = splu(scaled.multiply(col[None, :]).tocsc(), permc_spec="MMD_AT_PLUS_A")
    ext = a.astype(np.clongdouble)
    def inverse(load):
        return col[:, None] * lu.solve(np.asarray(row[:, None] * load, complex))
    x = inverse(b).astype(np.clongdouble)
    err = b - ext @ x
    for _ in range(4):
        dx = inverse(err)
        next_err = b - ext @ (x + dx)
        win = np.linalg.norm(next_err, axis=0) < np.linalg.norm(err, axis=0)
        if not np.any(win):
            break
        x[:, win] += dx[:, win]
        err[:, win] = next_err[:, win]
    return x, float(np.max(np.linalg.norm(err, axis=0) / np.maximum(np.linalg.norm(b, axis=0), 1e-300)))

