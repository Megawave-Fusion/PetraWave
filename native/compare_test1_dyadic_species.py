"""Production routines selected from compare_test1_dyadic_species.py for the standalone distribution."""

import numpy as np

def rule(edges,q):
    x,w=np.polynomial.legendre.leggauss(q)
    half=.5*np.diff(edges)
    return edges[:-1,None]+half[:,None]*(1+x),half[:,None]*w


def integrate_values(material,r,w,values):
    dvol=material.magnet.geometry.sample(r.ravel(),material.theta)[4].reshape(*r.shape,-1)
    dvol*=w[:,:,None]*(2*np.pi)**2/len(material.theta)
    if np.any(dvol<=0):raise ValueError('Nonpositive volume')
    return np.einsum('iqt,iqftc->iftc',dvol,values)

