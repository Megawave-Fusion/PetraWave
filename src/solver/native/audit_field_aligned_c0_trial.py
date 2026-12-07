"""Production routines selected from audit_field_aligned_c0_trial.py for the standalone distribution."""

import numpy as np

def lagrange(p, x):
    nodes = np.r_[0., 1., (1+np.polynomial.legendre.Legendre.basis(p).deriv().roots())/2]
    poly = [np.polynomial.Polynomial.fromroots(np.delete(nodes, j)) for j in range(len(nodes))]
    return (nodes, np.stack([f(x)/f(t) for f,t in zip(poly,nodes)], axis=-1),
            np.stack([f.deriv()(x)/f(t) for f,t in zip(poly,nodes)], axis=-1))

