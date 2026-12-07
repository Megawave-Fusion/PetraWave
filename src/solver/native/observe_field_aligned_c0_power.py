"""Production routines selected from observe_field_aligned_c0_power.py for the standalone distribution."""

import numpy as np

from scipy.constants import epsilon_0

from audit_field_aligned_c0_trial import lagrange

from observe_driven_channel_work import CHANNELS, radial_rule

def projection(modes, sectors, order):
    # Integrate the independent Lagrange interpolant on every sector.
    xi, weights = np.polynomial.legendre.leggauss(24)
    h = 2*np.pi/sectors
    xi = (1+xi)/2
    nodes, shape, _ = lagrange(order, xi)
    theta = h*(np.arange(sectors)[:, None] + xi)
    local = shape @ np.exp(1j*h*np.outer(nodes, modes))
    samples = np.exp(1j*h*np.outer(np.arange(sectors), modes))[:, None, :]*local
    return (np.exp(-1j*np.outer(modes, theta.ravel()))*np.tile(weights/(2*sectors), sectors)) @ samples.reshape(-1,len(modes))


def state(coeff, values, slopes, project):
    pair = np.stack((np.tensordot(values, coeff, axes=1), np.tensordot(slopes, coeff, axes=1)), axis=-1)
    return (project @ pair.reshape(len(project), 6)).ravel()


def synthesize(v, modes, nt):
    bins = np.zeros((nt, 6), complex)
    bins[modes % nt] = v.reshape(-1, 6)
    return nt*np.fft.ifft(bins, axis=0)


def products(g, radius, trial, test):
    modes = np.asarray(g.modes)
    nt = len(g.theta_nodes)
    theta_test = synthesize(test, modes, nt)
    kernels = g.modal_components_at_psi(radius)
    scale = epsilon_0*g.omega**2*2*np.pi/g.jacobian_scale
    result = []
    for name in CHANNELS:
        action = kernels[name].reshape(len(trial), len(trial)) @ trial
        result.append(scale*np.sum(theta_test.conj()*synthesize(action, modes, nt), axis=1))
    g._modal_components_cache.pop(float(radius))
    return np.asarray(result)


def ring_points(info):
    a, b = info['radii']
    xi, w = np.polynomial.legendre.leggauss(info['qradial'])
    xi = (xi+1)/2
    _, values, slopes = lagrange(info['radial_order'], xi)
    return zip(a+(b-a)*xi, (b-a)*w/2, values, slopes/(b-a))

