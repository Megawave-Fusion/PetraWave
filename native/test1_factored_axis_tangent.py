"""Production routines selected from test1_factored_axis_tangent.py for the standalone distribution."""

import numpy as np

from numpy.polynomial import chebyshev as cheb

from build_test1_native_domain import fitted_series, scalar

from prepare_test1_aug_inputs import read_equilibrium

class RegularAxisTangent:
    """Evaluate d(R,Z)/dtheta divided by rho before taking its complex phase."""
    def __init__(self, material, directory):
        rho,raw=read_equilibrium(directory/'equigs_19314')
        degree=int(scalar((directory/'torica.inp').read_text(),'intchb'))
        harmonics=fitted_series(rho,raw,degree)[2:].reshape(-1,4,len(rho))
        self.orders=np.arange(1,len(harmonics)+1)
        self.powers=np.minimum(self.orders,2)
        # The original fit made these harmonics as rho**k times a degree-p
        # polynomial. Recover that polynomial on the resolved positive input radii.
        q=harmonics[:,:,1:]/rho[None,None,1:]**self.powers[:,None,None]
        self.coeffs=cheb.chebfit(2*rho[1:]-1,q.reshape(-1,len(rho)-1).T,degree)
        rebuilt=cheb.chebval(2*rho[1:]-1,self.coeffs).reshape(q.shape)
        np.testing.assert_allclose(rebuilt,q,atol=1e-13,rtol=1e-12)
        self.theta=material.theta
        self.m=np.arange(-15,16)
        # Independent check against unscaled derivatives in well-resolved rings.
        for r in (1e-3,1e-4,1e-5):
            v=material.magnet.geometry.sample([r],self.theta)[2][0]
            np.testing.assert_allclose(self.phase(r),(v[:,1]+1j*v[:,0])/np.linalg.norm(v,axis=1),
                                       atol=3e-9,rtol=0)

    def phase(self,r):
        c=cheb.chebval(2*r-1,self.coeffs).reshape(-1,4)*r**(self.powers[:,None]-1)
        m=self.orders[:,None]
        co,si=np.cos(m*self.theta),np.sin(m*self.theta)
        dr=(m*(-si*c[:,0,None]+co*c[:,2,None])).sum(0)
        dz=(m*(co*c[:,1,None]-si*c[:,3,None])).sum(0)
        return (dz+1j*dr)/np.hypot(dr,dz)

    def rows(self,r,idx):
        phase=self.phase(r)
        ans=np.zeros((2,186,186),complex)
        for i in idx:
            m=self.m[i//6]
            comp=i%6
            if comp==4:
                ans[0,i,i]=1
                continue
            sign=1 if comp==0 else -1
            kernel=np.exp(1j*(self.m-m-sign)[:,None]*self.theta)
            w=kernel@(phase.conj() if sign==1 else phase)/len(self.theta)
            ans[0,i,::6]=w
            ans[0,i,2::6]=1j*sign*w
        return ans

