"""Production routines selected from separate_test1_core_quadrature_terms.py for the standalone distribution."""

import numpy as np

def hermite(z,h):
    return np.array([[(1+2*abs(z))*(1-abs(z))**2,h*z*(1-abs(z))**2],
                     [-6*(1-abs(z))*z/h,(1-abs(z))*(1-3*abs(z))]])

