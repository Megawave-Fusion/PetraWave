"""Production routines selected from recover_graded_p7_drive.py for the standalone distribution."""

import numpy as np

from solve_native_input_knot_annulus import equilibrated

def recover_element(a,ends):
    k=len(ends)
    f=-(a[k:,:k]@ends)
    solve=equilibrated(a[k:,k:].astype(complex))
    bubble=solve(f).astype(np.clongdouble)
    residual=f-a[k:,k:]@bubble
    for _ in range(5):
        trial=bubble+solve(residual)
        r=f-a[k:,k:]@trial
        if np.linalg.norm(r)>=np.linalg.norm(residual):
            break
        bubble,residual=trial,r
    x=np.r_[ends,bubble]
    return x,a@x

