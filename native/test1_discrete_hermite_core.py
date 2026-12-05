"""Production routines selected from test1_discrete_hermite_core.py for the standalone distribution."""

import numpy as np

from scipy.linalg import lu_factor, lu_solve, null_space

from scipy.interpolate import CubicHermiteSpline

from assemble_test1_radial_plasma import basis_at

from rebuild_test1_stock_core_from_native import independent_rows

from separate_test1_core_quadrature_terms import hermite

from test1_plasma_weak_operator import plasma_surface_blocks

def curl_test_rows(material,axis_rho,h):
    """First element test-value rows of the two 186-column Maxwell curl blocks."""
    result=np.zeros((2,93,186),complex)
    points,weights=np.polynomial.legendre.leggauss(3)
    for u,w in zip((points+1)/2,weights/2):
        H=np.stack((hermite(u,h),hermite(u-1,h)))
        curl=plasma_surface_blocks(material,axis_rho+u*h)['curl'].reshape(93,2,93,2)
        result+=w*h*np.einsum('d,pdqe,jeb->jpqb',H[0,:,0],curl,H,optimize=True).reshape(result.shape)
    return result


class DiscreteCore:
    def __init__(self,material,n,outer_fe,first_width,axis='stock',operator=plasma_surface_blocks,first_cell_parts=1,dyadic=False,axis_phase=None):
        single_test={'project_mminus1':84,'project_mplus1':98}
        if first_cell_parts!=1 and axis not in ('stock','galerkin',*single_test):raise ValueError('Unsupported refined axis test')
        self.grid,raw,self.replaced,self.natural,self.edge=independent_rows(material,n,with_boundary=True,
              operator=operator,first_cell_parts=first_cell_parts,dyadic=dyadic,axis_phase=axis_phase)
        if axis not in ('stock','galerkin','curl_galerkin','material_galerkin') and axis not in single_test:
            raise ValueError(axis)
        if axis=='galerkin':
            free_value=np.setdiff1d(np.arange(0,186,2),self.replaced)
            constraint=raw[0,1,self.replaced,::2]
            basis=null_space(constraint)
            for k in (1,2):
                raw[0,k,free_value]=basis.conj().T@self.natural[k,::2,:]
        if axis in single_test:
            free=np.setdiff1d(np.arange(0,186,2),self.replaced)
            np.testing.assert_array_equal(free,[84,94,98])
            Q=null_space(raw[0,1,self.replaced,::2])
            Q=np.linalg.solve(Q[free//2].T,Q.T).T
            row=single_test[axis]
            test=Q[:,np.flatnonzero(free==row).item()]
            for k in (1,2):
                raw[0,k,row]=test.conj()@self.natural[k,::2,:]
        if axis in ('curl_galerkin','material_galerkin'):
            free=np.setdiff1d(np.arange(0,186,2),self.replaced)
            Q=null_space(raw[0,1,self.replaced,::2])
            Q=np.linalg.solve(Q[free//2].T,Q.T).T
            original_tests=np.eye(93)[:,free//2]
            curl=curl_test_rows(material,self.grid[0],1/n)
            changed=curl if axis=='curl_galerkin' else self.natural[1:,::2,:]-curl
            for k in (1,2):
                raw[0,k,free]+=(Q-original_tests).conj().T@changed[k-1]
        self.rows=raw
        self.gains=[]
        for i,(left,center,right) in enumerate(raw):
            rscale=np.maximum.reduce([abs(a).max(axis=1) for a in (left,center,right)])
            diag=center/rscale[:,None]
            if i:diag-=(left/rscale[:,None])@self.gains[-1]
            gain=lu_solve(lu_factor(diag),right/rscale[:,None])
            if i==0:
                fixed=(np.count_nonzero(center,axis=1)==1)&(~np.any(right,axis=1))
                gain[np.nonzero(center[fixed])[1]]=0.
            self.gains.append(gain)
        schur=self.edge[1]-self.edge[0]@self.gains[-1]
        basis,_=basis_at(outer_fe,0.,first_width)
        trace=np.zeros((186,372))
        for j in range(4):
            trace[::2,93*j:93*(j+1)]=np.eye(93)*basis[j,0]
            trace[1::2,93*j:93*(j+1)]=np.eye(93)*basis[j,1]
        self.trace=trace
        self.matrix=trace.T@schur@trace

    def recover(self,local):
        x=np.empty((len(self.grid),186),np.clongdouble)
        x[-1]=self.trace@local
        for i in reversed(range(len(x)-1)):
            x[i]=-self.gains[i].astype(np.clongdouble)@x[i+1]
        residual=[]
        for i,(l,d,u) in enumerate(self.rows):
            r=d.astype(np.clongdouble)@x[i]+u.astype(np.clongdouble)@x[i+1]
            if i:r+=l.astype(np.clongdouble)@x[i-1]
            residual.append(r)
        flux=self.edge[0].astype(np.clongdouble)@x[-2]+self.edge[1].astype(np.clongdouble)@x[-1]
        original_interface=self.trace.T@flux
        internal=np.stack(residual)
        axis_reaction=(self.natural[1].astype(np.clongdouble)@x[0]
                       +self.natural[2].astype(np.clongdouble)@x[1]-internal[0])
        raw_volume=np.vdot(x[:-1],internal)+np.vdot(x[-1],flux)+np.vdot(x[0],axis_reaction)
        return x,internal,original_interface,raw_volume,np.vdot(x[0],axis_reaction)

    def cubic_field(self,x,abscissae):
        spline=CubicHermiteSpline(self.grid,np.asarray(x[:,::2],complex),np.asarray(x[:,1::2],complex),axis=0)
        r=self.grid[:-1,None]+np.diff(self.grid)[:,None]*abscissae[None,:]
        return spline(r).reshape(len(r),4,31,3)

