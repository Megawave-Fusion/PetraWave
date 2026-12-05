"""Production routines selected from compare_test1_independent_drive.py for the standalone distribution."""

import numpy as np

from numpy.polynomial import polynomial as poly

class NativeCubic:
    def __init__(self,knots,nodes,nodal):
        self.knots=knots
        inverse=np.linalg.inv(poly.polyvander(nodes,3))
        self.polynomials=np.einsum('ku,eumc->ekmc',inverse,nodal)
        if nodal.shape!=(len(knots)-1,4,31,3):
            raise ValueError('AUG radial modal shape')
        if np.max(abs(nodal[1:,0]-nodal[:-1,-1]))>2e-10*np.max(abs(nodal)):
            raise ValueError('Discontinuous plasma traces')

    def __call__(self,r,order=0):
        r=np.atleast_1d(r)
        if np.any((r<self.knots[0])|(r>self.knots[-1])):
            raise ValueError('Outside native plasma')
        i=np.clip(np.searchsorted(self.knots,r,side='right')-1,0,len(self.knots)-2)
        width=self.knots[i+1]-self.knots[i]
        u=(r-self.knots[i])/width
        powers=poly.polyvander(u,3) if order==0 else np.column_stack((np.zeros_like(u),np.ones_like(u),2*u,3*u**2))/width[:,None]
        if order not in (0,1):raise ValueError(order)
        return np.einsum('rk,rkmc->rmc',powers,self.polynomials[i])

