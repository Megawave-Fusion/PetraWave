"""Production routines selected from solve_test1_native_exterior_once.py for the standalone distribution."""

import hashlib

import numpy as np

from scipy.linalg import lu_factor, lu_solve

def digest(arrays):
    h = hashlib.sha256()
    for x in arrays:
        a = np.ascontiguousarray(x)
        h.update(str((a.dtype.str, a.shape)).encode())
        h.update(a.view(np.uint8))
    return h.hexdigest()


class BalancedLU:
    def __init__(self, a):
        self.row = np.abs(a).max(axis=1)
        if np.any(self.row == 0):
            raise ValueError('Empty local equation')
        a = a / self.row[:, None]
        self.col = np.abs(a).max(axis=0)
        if np.any(self.col == 0):
            raise ValueError('Unconstrained local variable')
        self.lu = lu_factor(a / self.col)
        if not np.isfinite(self.lu[0]).all() or np.any(self.lu[0].diagonal()==0):
            raise ArithmeticError('Singular exterior pivot')

    def solve(self, b):
        r = self.row if b.ndim == 1 else self.row[:, None]
        c = self.col if b.ndim == 1 else self.col[:, None]
        return lu_solve(self.lu, np.asarray(b/r, complex))/c


class Exterior:
    def __init__(self):
        self.signature = None

    def attach(self, maps, matrices, source, disk):
        ids = [index for index, lift in maps]
        key = digest([*ids, *matrices, source])
        if self.signature is None:
            self.signature = key
            self.steps = []
            # Every unknown belongs to one cell or two adjacent cells.
            size = len(source)
            first = np.full(size,len(ids)); last = np.full(size,-1)
            for j,ix in enumerate(ids):
                first[ix] = np.minimum(first[ix],j)
                last[ix] = j
            if np.any(last<0) or np.any(last-first>1):
                raise ValueError('Unexpected radial connectivity')
            transferred = np.empty((0,0),complex)
            boundary_ids = np.empty(0,int)
            for j in range(len(ids)-1,-1,-1):
                ix = ids[j]
                right = np.searchsorted(ix,boundary_ids)
                np.testing.assert_array_equal(ix[right],boundary_ids)
                a = matrices[j].copy()
                a[np.ix_(right,right)] += transferred
                if j==0:
                    self.head, self.face = a,ix
                    break
                retain = np.flatnonzero(first[ix]<j)
                remove = np.flatnonzero(first[ix]==j)
                lu = BalancedLU(a[np.ix_(remove,remove)])
                back = lu.solve(a[np.ix_(remove,retain)])
                off = a[np.ix_(retain,remove)].copy()
                transferred = a[np.ix_(retain,retain)]-off@back
                boundary_ids = ix[retain]
                self.steps.append((ix[remove],boundary_ids,lu,off,back))
        elif key!=self.signature:
            raise ValueError('Changed original exterior or source')
        head_lu = BalancedLU(self.head+disk)
        def inverse(rhs):
            b = np.array(rhs,complex,copy=True)
            x = np.empty_like(b)
            for gone,keep,lu,off,back in self.steps:
                x[gone] = lu.solve(b[gone])
                b[keep] -= off@x[gone]
            x[self.face] = head_lu.solve(b[self.face])
            for gone,keep,lu,off,back in reversed(self.steps):
                x[gone] -= back@x[keep]
            return x
        return inverse

