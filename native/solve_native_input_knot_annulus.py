"""Production routines selected from solve_native_input_knot_annulus.py for the standalone distribution."""

import numpy as np

from scipy import sparse

from scipy.linalg import lu_factor, lu_solve

from scipy.sparse.linalg import splu

def mapped_array(values,path):
    if path is None:
        return values
    with path.open('xb') as stream:
        np.save(stream,values,allow_pickle=False)
    return np.load(path,mmap_mode='r',allow_pickle=False)


def equilibrated(a,lu_path=None):
    if sparse.issparse(a):
        if lu_path is not None:
            raise ValueError('Disk LU storage is supported for dense radial blocks only')
        row=1/abs(a).max(axis=1).toarray().ravel()
        scaled=a.multiply(row[:,None]).tocsc()
        col=1/abs(scaled).max(axis=0).toarray().ravel()
        lu=splu(scaled.multiply(col).tocsc(),permc_spec="MMD_AT_PLUS_A")
        apply=lu.solve
    else:
        row=1/np.max(abs(a),axis=1)
        scaled=row[:,None]*a
        col=1/np.max(abs(scaled),axis=0)
        factors,pivots=lu_factor(scaled*col)
        lu=(mapped_array(factors,lu_path),pivots)
        apply=lambda v:lu_solve(lu,v)
    def solve(v):
        if v.ndim==1:return col*apply(np.asarray(row*v,complex))
        return col[:,None]*apply(np.asarray(row[:,None]*v,complex))
    return solve


def adjacent_trace_inverse(elements,width,core,exterior,factor_dir=None):
    """A complex128 factor for consecutive equal-width radial trace blocks."""
    count=len(elements)+1
    if not elements or any(a.shape!=(2*width,2*width) for a in elements):
        raise ValueError('Incompatible radial trace block sizes')
    factors,lower,upper=[],[],[]
    for j in range(count):
        diagonal=np.zeros((width,width),complex)
        if j:
            previous=elements[j-1]
            left=previous[width:,:width].copy()
            diagonal+=previous[width:,width:]
            diagonal-=left@upper[-1]
            lower.append(mapped_array(left,factor_dir/f'lower_{j}.npy' if factor_dir else None))
        if j<count-1:
            diagonal+=elements[j][:width,:width]
        if j==0:
            diagonal+=core
        if j==count-1:
            size=len(exterior)
            diagonal[-size:,-size:]+=exterior
        inverse=equilibrated(diagonal,factor_dir/f'trace_lu_{j}.npy' if factor_dir else None)
        factors.append(inverse)
        if j<count-1:
            step=inverse(elements[j][:width,width:])
            upper.append(mapped_array(step,factor_dir/f'upper_{j}.npy' if factor_dir else None))

    def solve_trace(rhs):
        state=np.array(rhs,dtype=complex,copy=True).reshape(count,width)
        for j,inv in enumerate(factors):
            if j:
                state[j]-=lower[j-1]@state[j-1]
            state[j]=inv(state[j])
        for j in reversed(range(count-1)):
            state[j]-=upper[j]@state[j+1]
        return state.ravel()
    return solve_trace

