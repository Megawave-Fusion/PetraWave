"""Production routines selected from audit_shorted_port_work_20261119.py for the standalone distribution."""

import numpy as np

from independent_analytic_hot_provider import IndependentAnalyticHotProvider

def ratio(a, b):
    return float(np.linalg.norm(a)/np.linalg.norm(b))


def port(omega, multiplier, x, load):
    # Positive real part denotes active work delivered to the field.
    return -np.pi*multiplier*np.vdot(x.astype(np.clongdouble),load.astype(np.clongdouble))/(1j*omega)

