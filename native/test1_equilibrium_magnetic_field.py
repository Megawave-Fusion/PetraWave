"""Production routines selected from test1_equilibrium_magnetic_field.py for the standalone distribution."""

import numpy as np

from numpy.polynomial import chebyshev as ch

from build_test1_native_domain import scalar

from test1_shaped_flux_metric import ShapedFluxMetric

def equilibrium_profile(lines, label, count):
    start = next(i for i, line in enumerate(lines) if line.strip() == label) + 1
    values = []
    for line in lines[start:]:
        if line.strip() and line.lstrip()[0].isalpha():
            break
        values.extend(float(token) for token in line.split())
    if len(values) != count or not np.all(np.isfinite(values)):
        raise ValueError(label)
    return np.array(values)


class Test1MagneticField:
    def __init__(self, deck, equilibrium):
        self.geometry = ShapedFluxMetric(deck, equilibrium)
        text = deck.read_text()
        if scalar(text, 'igsmhd') != 1 or scalar(text, 'iregax') != 0:
            raise ValueError("This TEST1 reconstruction requires the tabulated equilibrium and iregax=0")
        sign = scalar(text, 'ibpol')
        if abs(sign) != 1:
            raise ValueError('Expected a signed poloidal field')
        lines = equilibrium.read_text().splitlines()
        count = int(equilibrium_profile(lines, 'Number of radial mesh points', 1)[0])
        # TEST1 fits shape coefficients on the input radial abscissae, but
        # samples q and R*B_phi by index on TORIC's uniform equilibrium mesh.
        # ShapedFluxMetric already handles the distinct shape abscissae.
        rho = np.linspace(0, 1, count)
        safety = equilibrium_profile(lines, 'Safety factor', count)
        flux = equilibrium_profile(lines, 'Covariant B_phi', count)  # R B_phi, T m
        if np.min(safety) <= 0 or np.min(flux) <= 0:
            raise ValueError('Expected positive AUG safety factor and toroidal field')
        degree = int(scalar(text, 'intchb'))
        # q = <J/R> / F, where B_pol/B_phi = F |dx/dtheta| / J.
        # Periodic composite Simpson rule on the 64 distinct equilibrium angles.
        angles = np.arange(64)*2*np.pi/64
        rz, _, _, jac, *_ = self.geometry.sample(rho[1:-1], angles)
        weights = np.tile([2., 4.], 32)/192
        pitch_flux = np.zeros_like(rho)
        pitch_flux[1:-1] = (jac/rz[..., 0]) @ weights / safety[1:-1]
        pitch_flux[-1] = 2*pitch_flux[-2]-pitch_flux[-3]
        regular = np.empty_like(rho)
        regular[1:] = sign*pitch_flux[1:]/rho[1:]
        regular[0] = 2*regular[1]-regular[2]
        self.pitch = ch.chebfit(2*rho-1, regular, degree)
        self.rbphi = ch.chebfit(2*rho-1, flux, degree)
        self.axis_field_input = flux[0]/self.geometry.axis[0]

    def sample(self, rho, theta):
        rho = np.atleast_1d(rho)
        rz, _, dt, jac, _, normal, _, _ = self.geometry.sample(rho, theta)
        tau = np.linalg.norm(dt, axis=-1)
        slope = (rho*ch.chebval(2*rho-1, self.pitch))[:, None]*tau/jac
        cosq = 1/np.hypot(1, slope)
        sinq = slope*cosq
        bphi = ch.chebval(2*rho-1, self.rbphi)[:, None]/rz[..., 0]
        tangent = dt/tau[..., None]
        b = np.stack((sinq*tangent[..., 0], cosq, sinq*tangent[..., 1]), axis=-1)
        eta = np.stack((cosq*tangent[..., 0], -sinq, cosq*tangent[..., 1]), axis=-1)
        psi = np.stack((normal[..., 0], np.zeros_like(bphi), normal[..., 1]), axis=-1)
        return bphi/cosq, np.stack((psi, eta, b), axis=-2)

    def frame_partials(self, rho, theta):
        """Return d(frame)/d(rho,theta,phi) in the physical R,phi,Z frame.

        The first two derivatives use fixed cylindrical unit vectors. The
        third accounts for rotation of those vectors in physical space.
        """
        rho, theta = np.atleast_1d(rho), np.atleast_1d(theta)
        _, dr, dt, jac, *_ = self.geometry.sample(rho, theta)
        _, frame = self.sample(rho, theta)
        def derivative(radial, angular):
            coeff = 2**radial*ch.chebder(self.geometry.geom, radial, axis=0)
            c = ch.chebval(2*rho-1, coeff)
            m = np.arange(1, 1+(len(c)-2)//4)[:, None]
            co = m**angular*np.cos(m*theta+angular*np.pi/2)
            si = m**angular*np.sin(m*theta+angular*np.pi/2)
            vec = np.stack((c[2::4].T@co+c[4::4].T@si,
                            c[3::4].T@si+c[5::4].T@co), axis=-1)
            return vec if angular else vec+c[:2].T[:,None,:]
        rr, rt, tt = derivative(2, 0), derivative(1, 1), derivative(0, 2)
        def det(a, b):
            return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]
        tau = np.linalg.norm(dt, axis=-1)
        tangent = dt/tau[..., None]
        tan_pitch = -frame[..., 1, 1]/frame[..., 2, 1]
        sin_pitch, cos_pitch = -frame[..., 1, 1], frame[..., 2, 1]
        regular = ch.chebval(2*rho-1, self.pitch)
        flux_der = regular+2*rho*ch.chebval(2*rho-1, ch.chebder(self.pitch))
        rotations, pitch_derivatives = [], []
        for change_dt, change_jac, change_flux in (
                (rt, det(rr,dt)+det(dr,rt), flux_der[:,None]),
                (tt, det(rt,dt)+det(dr,tt), 0.)):
            change_tau = (tangent*change_dt).sum(axis=-1)
            dt_unit = (change_dt-tangent*change_tau[...,None])/tau[...,None]
            tangent3 = np.stack((dt_unit[...,0],np.zeros_like(tau),dt_unit[...,1]),axis=-1)
            normal3 = np.stack((dt_unit[...,1],np.zeros_like(tau),-dt_unit[...,0]),axis=-1)
            dp = cos_pitch**2*(change_flux*tau/jac+
                               tan_pitch*(change_tau/tau-change_jac/jac))
            deta = cos_pitch[...,None]*tangent3-dp[...,None]*frame[...,2,:]
            db = sin_pitch[...,None]*tangent3+dp[...,None]*frame[...,1,:]
            rotations.append(np.stack((normal3,deta,db),axis=-2))
            pitch_derivatives.append(dp)
        az = np.stack((-frame[...,1],frame[...,0],np.zeros_like(frame[...,2])),axis=-1)
        return (*rotations, az), tuple(pitch_derivatives)

    def reference_m1_pitch_difference(self, rho, theta):
        """Predict (archived TORIC - analytic) radial pitch derivative for TEST1.

        The m=1 shape is h=rho*f. The local t4_mhdcoe computes rho*f''+f'
        for h'', while differentiating h twice gives rho*f''+2*f'.
        This diagnostic never changes the field or its physical derivatives.
        """
        rho = np.atleast_1d(rho)
        _,_,dt,jac,*_ = self.geometry.sample(rho,theta)
        missing = []
        for h in self.geometry.geom[:,2:6].T:
            f, remainder = ch.chebdiv(h,[.5,.5])
            if abs(remainder[0])>1e-13:
                raise ArithmeticError('First harmonic must vanish on the magnetic axis')
            missing.append(2*ch.chebval(2*rho-1,ch.chebder(f))[:,None])
        dR = missing[0]*np.cos(theta)+missing[2]*np.sin(theta)
        dZ = missing[1]*np.sin(theta)+missing[3]*np.cos(theta)
        _,frame = self.sample(rho,theta)
        sc = -frame[...,1,1]*frame[...,2,1]
        return sc*(dR*dt[...,1]-dZ*dt[...,0])/jac

