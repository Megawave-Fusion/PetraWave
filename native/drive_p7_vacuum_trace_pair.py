"""Production routines selected from drive_p7_vacuum_trace_pair.py for the standalone distribution."""

import numpy as np

from solve_native_input_knot_annulus import adjacent_trace_inverse

def drive(blocks,C,V,S,g):
    width=len(C)
    rhs=np.zeros((len(blocks)+1,width),np.clongdouble)
    rhs[-1]=V.conj().T@g
    outer=V.conj().T@(S@V)
    inverse=adjacent_trace_inverse(blocks,width,C.astype(complex),outer.astype(complex))
    def residual(x):
        r=rhs.copy()
        r[0]-=C@x[0]
        r[-1]-=V.conj().T@(S@(V@x[-1]))
        for j,a in enumerate(blocks):
            r[j:j+2]-=(a@x[j:j+2].ravel()).reshape(2,width)
        return r
    x=inverse(rhs).reshape(rhs.shape).astype(np.clongdouble)
    r=residual(x)
    history=[float(np.linalg.norm(r)/np.linalg.norm(rhs))]
    for _ in range(6):
        updated=x+inverse(r).reshape(rhs.shape)
        trial=residual(updated)
        norm=float(np.linalg.norm(trial)/np.linalg.norm(rhs))
        if norm>=history[-1]:
            break
        x,r=updated,trial
        history.append(norm)
    if not np.isfinite(history).all() or history[-1]>=1e-9:
        raise ArithmeticError(('Endpoint equations failed',history))
    return x,history

