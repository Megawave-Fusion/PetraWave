"""Production routines selected from test1_shaped_flux_metric.py for the standalone distribution."""

import numpy as np

from numpy.polynomial import chebyshev as ch

from build_test1_native_domain import fitted_series, scalar

from prepare_test1_aug_inputs import read_equilibrium

class ShapedFluxMetric:
    def __init__(self, deck, equilibrium):
        rho,raw=read_equilibrium(equilibrium)
        order=int(scalar(deck.read_text(),"intchb"))
        values=fitted_series(rho,raw,order)
        self.axis=values[:2,0].copy()
        # Axis regularity multiplies the degree-p fitted harmonics by at most rho².
        self.geom=ch.chebfit(2*rho-1,values.T,order+2)
        np.testing.assert_allclose(ch.chebval(2*rho-1,self.geom),values,rtol=0,atol=2e-13)
        self.derivative=2*ch.chebder(self.geom,axis=0)

    def sample(self,rho,theta):
        rho=np.atleast_1d(rho)
        theta=np.atleast_1d(theta)
        if np.any((rho<=0)|(rho>1)):
            raise ValueError("The regular magnetic axis requires its own coordinate limit")
        def angular(coeff,differentiate=False):
            m=np.arange(1,(len(coeff)-2)//4+1)[:,None]
            co,si=np.cos(m*theta),np.sin(m*theta)
            if differentiate:
                co,si=-m*si,m*co
            rz=np.stack((coeff[2::4].T@co+coeff[4::4].T@si,
                         coeff[3::4].T@si+coeff[5::4].T@co),axis=-1)
            if not differentiate:
                rz+=coeff[:2].T[:,None,:]
            return rz
        cf=ch.chebval(2*rho-1,self.geom)
        rz=angular(cf)
        dr=angular(ch.chebval(2*rho-1,self.derivative))
        dt=angular(cf,True)
        jac=dr[...,0]*dt[...,1]-dr[...,1]*dt[...,0]
        tau=np.linalg.norm(dt,axis=-1)
        if not (np.all(jac>0) and np.all(rz[...,0]>0)):
            raise ValueError("Invalid oriented R,Z map")
        # n·grad(s) = n_rho * partial_rho(s) + n_theta * partial_theta(s).
        normal=dt[...,::-1]*[1,-1]/tau[...,None]
        nr=tau/jac
        nt=-np.sum(dr*dt,axis=-1)/(tau*jac)
        return rz,dr,dt,jac,rz[...,0]*jac,normal,nr,nt

