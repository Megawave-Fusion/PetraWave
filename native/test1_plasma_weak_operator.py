"""Production routines selected from test1_plasma_weak_operator.py for the standalone distribution."""

import numpy as np

from factorized_full_hot_provider import full_components

from independent_analytic_hot_provider import ToricRotDivMetric, toric_ctjflr

from test1_ibw_eld_response import ibw_surface

from test1_physical_curl_blocks import curl_blocks

def surface_geometry(material, rho):
    theta = material.theta
    magnet = material.magnet
    length = material.length
    rz, dr, dt, jac, volume, *_ = magnet.geometry.sample([rho], theta)
    # Fourier differentiation is exact for this finite equilibrium shape series.
    k = np.fft.fftfreq(theta.size) * theta.size
    def dtheta(field):
        return np.fft.ifft(1j*k[:, None]*np.fft.fft(field, axis=0), axis=0).real
    radius = rz[0, :, 0]/length
    dr, dt, jac = dr[0]/length, dt[0]/length, jac[0]/length**2
    rt, tt = dtheta(dr), dtheta(dt)
    tau2 = np.sum(dt**2, axis=1)
    tau = np.sqrt(tau2)
    def dot(a,b):
        return np.sum(a*b, axis=1)
    def det(a,b):
        return a[:,0]*b[:,1] - a[:,1]*b[:,0]
    _, frame = magnet.sample([rho], theta)
    sinq, cosq = -frame[0,:,1,1], frame[0,:,2,1]
    _, (pitch_r, pitch_t) = magnet.frame_partials([rho], theta)
    tangent = dt[:,1] - 1j*cosq*dt[:,0]
    phase = tangent/np.abs(tangent)
    measure = volume[0]/length**3
    metrics = dict(
        tcosq=cosq, tsinq=sinq, tntau=tau, trhs=radius,
        tgnsq=dot(dr,dt)/tau2, tntovj=tau/jac,
        tdxp=dr[:,0], tdxt=dt[:,0], tdzt=dt[:,1],
        tdntp=dot(dt,rt)/tau2, tdntt=dot(dt,tt)/tau2,
        tdgt=(dot(rt,dt)+dot(dr,tt))/tau2,
        tdjt=(det(rt,dt)+det(dr,tt))/jac, tdqp=pitch_r[0], tdqt=pitch_t[0],
        tdztp=rt[:,1], tdxtp=rt[:,0], tdztt=tt[:,1], tdxtt=tt[:,0],
        tkntau=np.abs(tangent), cxtaup=phase, cxtaum=phase.conj(),
        akparn=material.nphi*cosq/radius, akparm=sinq/tau,
        aketan=-material.nphi*sinq/radius, aketam=cosq/tau, trjac=measure)
    ctj = np.stack([toric_ctjflr(ToricRotDivMetric(**{k:v[i] for k,v in metrics.items()}))
                    for i in range(theta.size)])
    val, ang, radial = curl_blocks(magnet, [rho], theta, material.nphi)
    # Local polar basis has determinant -1. Convert its physical curl to
    # TORIC's axial-vector convention for the signed mixed-electron term.
    curl = -length*np.stack((val[0], 1j*ang[0], radial[0]), axis=-1)
    return ctj, curl, measure, metrics['akparn'], metrics['akparm']


def plasma_surface_blocks(material, rho):
    """Return the Maxwell curl and four signed material matrices for all 31 modes."""
    modes = np.arange(-15,16)
    theta = material.theta
    ctj, curl, measure, kn, km = surface_geometry(material, rho)
    tables, damping = [], []
    for m in modes:
        table, correction, _ = ibw_surface(material, rho, m)
        tables.append(table)
        damping.append(correction)
    er, el, ep, fr, li, le, xe = np.moveaxis(np.asarray(tables), -1, 0)
    # The TEST1 deck prescribes the parallel electric-field penalty at the edge.
    if rho > 0.975:
        x = (rho-0.975)/(1-0.975)
        ep = ep-1e12*x**2*np.exp(-0.25*(1/x-1)**2)
    terms = full_components(theta, modes, dict(
        epsilon_R=er, epsilon_L=el, epsilon_P=ep, rho=fr, lambda_i=li, clbe=le,
        cxie=xe, celdbw=np.asarray(damping), raw_ctj=ctj, corote=curl[:,2,:2,:],
        akparn=np.broadcast_to(kn,er.shape), akparm=np.broadcast_to(km,er.shape),
        coefficient_measure=measure))
    # Test and trial curls in the same local frame. The final trial index
    # interleaves a component's value and radial derivative.
    trial = np.empty((len(modes),len(theta),3,6),complex)
    trial[:,:,:,0::2] = curl[None,...,0]+modes[:,None,None,None]*curl[None,...,1]
    trial[:,:,:,1::2] = curl[None,...,2]
    trial *= np.exp(1j*modes[:,None]*theta)[...,None,None]
    arranged = trial.transpose(1,2,0,3).reshape(len(theta)*3,-1)
    weights = np.repeat(measure/len(theta), 3)
    vacuum = arranged.conj().T @ (weights[:,None]*arranged)
    terms['curl'] = vacuum.reshape(len(modes),6,len(modes),6)
    return {k:terms[k] for k in ('curl','zero_order','flr','ttmp','mixed_electron')}

