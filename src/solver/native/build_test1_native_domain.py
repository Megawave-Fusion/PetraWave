"""Production routines selected from build_test1_native_domain.py for the standalone distribution."""

import re

import numpy as np

def fitted_series(rho, raw, degree):
    # Edge weights are weights on unsquared residuals. Apply axis regularity before fitting.
    harmonics = raw[2:].reshape(-1,4,len(rho))
    scale = max(raw[2,-1],raw[3,-1])
    keep = max([3]+[i for i,h in enumerate(harmonics,1) if np.max(np.abs(h)) > .001*scale])
    coeff = raw[:2+4*keep].copy()
    w = np.ones_like(rho)
    w[-10:] = 1.25**np.arange(1,11)
    for j, row in enumerate(coeff):
        m = (j-2)//4+1 if j>=2 else 0
        k = min(m,2) if m else 2
        axis_value = 0 if m else row[0]
        y = row-axis_value
        y[1:] /= rho[1:]**k
        y[0] = 2*y[1]-y[2] if m<=1 or (j-2)%4==0 else 0
        c = np.polynomial.chebyshev.chebfit(2*rho-1,y,degree,w=w)
        row[:] = axis_value + rho**k*np.polynomial.chebyshev.chebval(2*rho-1,c)
    return coeff


def scalar(deck,name):
    hits=re.findall(r"^\s*"+re.escape(name)+r"\s*=\s*([+\-.\dEe]+)",deck,re.M|re.I)
    if len(hits)!=1:
        raise ValueError(name)
    return float(hits[0])

