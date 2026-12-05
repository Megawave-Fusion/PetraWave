"""Production routines selected from field_aligned_c0_trial.py for the standalone distribution."""

import mfem.ser as mfem

import numpy as np

from scipy import sparse

from scipy.constants import epsilon_0, mu_0

from audit_independent_cylindrical_edge_rows import curl_samples

def segment(order, points):
    el = mfem.H1_SegmentElement(order)
    count = el.GetDof()
    nodes = np.array([el.GetNodes().IntPoint(j).x for j in range(count)])
    values, slopes = np.empty((len(points), count)), np.empty((len(points), count))
    shape, deriv = mfem.Vector(count), mfem.DenseMatrix(count, 1)
    ip = mfem.IntegrationPoint()
    for j, value in enumerate(points):
        ip.x = float(value)
        el.CalcShape(ip, shape)
        el.CalcDShape(ip, deriv)
        values[j] = shape.GetDataArray()
        slopes[j] = deriv.GetDataArray().ravel()
    return nodes, values, slopes


def angular_samples(modes, sectors, order, theta):
    width = 2*np.pi/sectors
    position = (theta % (2*np.pi)) / width
    cell = np.floor(position)
    nodes, shape, deriv = segment(order, position-cell)
    local_phase = np.exp(1j*width*np.outer(nodes, modes))
    cell_phase = np.exp(1j*width*np.outer(cell, modes))
    return cell_phase*(shape@local_phase), cell_phase*((deriv/width)@local_phase)


def angular_rule(modes, sectors, order, quadrature):
    x, w = np.polynomial.legendre.leggauss(quadrature)
    theta = (2*np.pi/sectors*(np.arange(sectors)[:, None] + (x+1)/2)).ravel()
    weights = np.tile(w/(2*sectors), sectors)
    value, derivative = angular_samples(modes, sectors, order, theta)
    projection = (np.exp(-1j*np.outer(modes, theta))*weights) @ value
    return theta, weights, value, derivative, projection


def curl_trial(g, radius, theta, value, derivative):
    # Fourier differentiation enters linearly. Evaluating the cylindrical
    # formula at m=0 and 1 gives its two coefficients for any scalar FE shape.
    zero, one = np.moveaxis(curl_samples(g, radius, np.array([0, 1]), theta), 2, 0)
    return (zero[:, :, None, :]*value[:, None, :, None]
            + ((one-zero)/1j)[:, :, None, :]*derivative[:, None, :, None])


def surface_forms(g, radius, rule):
    theta, weights, value, derivative, projection = rule
    count = 6*len(g.modes)
    curl = curl_trial(g, radius, theta, value, derivative)
    a = g.physical.plasma_radius_m
    volume = (2*np.pi*a*a*radius*weights
              * (g.physical.major_radius_m + a*radius*np.cos(theta)))
    tested = (np.sqrt(volume/mu_0)[:, None, None, None]*curl).reshape(-1, count)
    forms = {'curl': tested.conj().T @ tested}
    scale = epsilon_0*g.omega**2*2*np.pi/g.jacobian_scale
    # Interleaved mode-major state: value and radial derivative per component.
    for name, kernel in g.modal_components_at_psi(radius).items():
        if name not in ('zero_order', 'flr', 'ttmp', 'mixed_electron'):
            continue
        k = kernel.reshape(count, count)
        matrix = np.empty_like(k)
        for test in range(6):
            for trial in range(6):
                matrix[test::6, trial::6] = (scale*projection.conj().T
                                             @ k[test::6, trial::6] @ projection)
        forms[name] = matrix
    if set(forms) != {'curl', 'zero_order', 'flr', 'ttmp', 'mixed_electron'}:
        raise ValueError('Missing physical volume channel')
    return forms


def radial_lift(mode_count, value, derivative):
    # Column order (radial MFEM node, Fourier interpolant, physical component).
    identity = sparse.eye(3*mode_count, format='csr')
    return sparse.hstack([sparse.kron(identity, [[v], [d]], format='csr')
                          for v, d in zip(value, derivative)], format='csr')


def element_forms(g, left, right, sectors, angular_order, radial_order, qtheta, qradial):
    if not 0 < left < right <= 1 or sectors*angular_order < len(g.modes):
        raise ValueError('Invalid annular bounds or insufficient angular degrees of freedom')
    rule = angular_rule(g.modes, sectors, angular_order, qtheta)
    x, w = np.polynomial.legendre.leggauss(qradial)
    width = right-left
    nodes, values, derivs = segment(radial_order, (x+1)/2)
    forms = {}
    for q, (xi, weight) in enumerate(zip((x+1)/2, w*width/2)):
        lift = radial_lift(len(g.modes), values[q], derivs[q]/width)
        for name, surface in surface_forms(g, left+xi*width, rule).items():
            contribution = weight * ((lift.T @ surface) @ lift)
            if name in forms:
                forms[name] += contribution
            else:
                forms[name] = contribution
    return nodes, forms

