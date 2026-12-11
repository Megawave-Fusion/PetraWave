"""Local Maxwellian HHFW coefficients for the circular, pure-deuterium D3-N8 case.

Takes physical point values only. Harmonic work uses E+ = E1+iE2 in the
TORIC field convention. The ion loss weights exclude the circular 1/2.
"""
import numpy as np
from scipy.special import ive, wofz

from petram.phys.common.toric_dieltn import (
    TORIC_ELCHAR_STATC, TORIC_ELMASS_G, TORIC_ELMCSQ_KEV, TORIC_PTMASS_G,
    TORIC_VLIGHT_CM_S, toric_dieltn_coefficients,
)
from petram.phys.common.toric_flr import approximate_flr_roots


def temperature_profiles(psi, profile):
    """Read the five uniform D3 input knots and reproduce their radial interpolant.

    The reference spline uses a zero first secant and three quadratic
    extension points when it computes the knot derivatives. Preserve its
    special first-interval coefficients when evaluating near the axis.
    """
    lines = [line.strip() for line in profile.read_text().splitlines()]
    grid = np.fromstring(lines[lines.index("PSI")+1], sep=" ")
    h = grid[1] - grid[0]
    if len(grid) != 5 or not np.allclose(grid, np.linspace(0, 1, 5)):
        raise ValueError("D3-N8 requires the five uniform profile knots")
    x = np.asarray(psi)
    if np.any(x < -1e-8) or np.any(x > 1+1e-8):
        raise ValueError("Temperature profile requested outside the plasma")
    x = np.clip(x, 0, 1)
    i = np.minimum((x/h).astype(int), len(grid)-2)
    u = x - grid[i]

    def evaluate(label):
        values = np.fromstring(lines[lines.index(label)+1], sep=" ")
        a, b, c = values[-3:]
        ext = np.r_[values, a-3*b+3*c, 3*a-8*b+6*c, 6*a-15*b+10*c]
        delta = np.diff(ext)/h
        delta[0] = 0.
        mat = 4*np.eye(len(ext)) + np.eye(len(ext), k=1) + np.eye(len(ext), k=-1)
        mat[0] = mat[-1] = 0.
        mat[0, 0] = mat[-1, -1] = 1.
        d = np.linalg.solve(mat, np.r_[-delta[1]/2, 3*(delta[:-1]+delta[1:]), delta[-1]])
        cubic = (d[:-1]+d[1:]-2*delta)/h**2
        quad = (delta-d[:-1])/h - cubic*h
        d[0] = 0.
        return 1000*(values[i] + u*(d[i]+u*(quad[i]+u*cubic[i])))

    return evaluate("TE_KEV"), evaluate("TI_KEV")


def fw_argument(omega, bmag, npar, te, ti, ne):
    """Pointwise real FW seed used by the all-harmonic production response."""
    coeff = toric_dieltn_coefficients(
        omega=omega, B=(0, 0, bmag), n_parallel=npar, electron_temperature_ev=te,
        electron_density_m3=ne, ion_temperatures_ev=[ti], ion_densities_m3=[ne],
        ion_masses_kg=[2e-3 * TORIC_PTMASS_G], ion_charges_e=[1], production_constants=True)
    roots = approximate_flr_roots(npar**2, coeff.R, coeff.L, coeff.S, coeff.P,
                                  coeff.flr.rho, coeff.flr.lambda_i)
    return roots["fw"].real


def zeta_pair(x):
    # Real N_parallel and a collisionless Maxwellian. Keep the same far-wing
    # cutoff as the reference. Evaluate Z and Z' without dividing by x at zero.
    core = np.abs(x) < 9.
    z = np.empty_like(x, dtype=complex)
    dz = np.empty_like(z)
    z[core] = 1j*np.sqrt(np.pi)*wofz(x[core])
    dz[core] = -2*(1+x[core]*z[core])
    z[~core] = -1/x[~core]
    dz[~core] = 1/x[~core]**2
    return z, dz


def response(major_r_m, te_ev, ti_ev, ne_m3=5e18):
    """Return S,D,P,lambda_e,xi_e and the two ion |l|=3 loss weights.

    Electron and ion contributions to the field coefficients include all
    orders through 41. The isolated ion term is for diagnostics only.
    """
    r, te, ti, ne = np.broadcast_arrays(major_r_m, te_ev, ti_ev, ne_m3)
    if any(np.any(~np.isfinite(x)) or np.any(x <= 0) for x in (r, te, ti, ne)):
        raise ValueError("Expected positive finite radius, temperatures and density")
    omega = 2*np.pi*45.7e6
    bmag = 3.2 / r
    npar = 8 * (TORIC_VLIGHT_CM_S/100) / (omega*r)
    fw = np.array([fw_argument(omega, *point) for point in zip(
        bmag.flat, npar.flat, te.flat, ti.flat, ne.flat)]).reshape(r.shape)
    S, P = (np.ones(r.shape, complex) for _ in range(2))
    D, tau, xi = (np.zeros(r.shape, complex) for _ in range(3))
    losses = {}
    for mass, charge, temp in ((TORIC_ELMASS_G, -1, te), (2*TORIC_PTMASS_G, 1, ti)):
        wc = 1e4 * charge*TORIC_ELCHAR_STATC*bmag/(mass*TORIC_VLIGHT_CM_S*omega)
        wp2 = 4*np.pi*(ne/1e6)*TORIC_ELCHAR_STATC**2/(mass*omega**2)
        vt2 = (2 * temp/1000 / TORIC_ELMCSQ_KEV) * (TORIC_ELMASS_G/mass)
        beta = 0.5 * wp2*vt2/wc**2
        lam = 0.5 * fw*vt2/wc**2
        x0 = 1/(np.abs(npar)*np.sqrt(vt2))
        scale = np.exp(np.abs(lam)-lam)
        for h in range(42):
            gamma = ive(h, lam)*scale
            lo, hi = ive(abs(h-1), lam)*scale, ive(h+1, lam)*scale
            deriv = 0.5*(lo+hi)-gamma
            xp = x0*(1-h*wc)
            zp, dzp = zeta_pair(xp)
            if h == 0:
                zsum = -x0*zp
                dzsum = dzpress = x0*x0*dzp
            else:
                xm = x0*(1+h*wc)
                zm, dzm = zeta_pair(xm)
                zsum, zdiff = -x0*(zp+zm), -x0*(zp-zm)
                dzsum = x0*x0*(dzp+dzm)
                dzpress = x0*(xp*dzp+xm*dzm)
                # Bessel recurrence h*I_h/lambda = (I_{h-1}-I_{h+1})/2
                sh = -wp2*h*0.5*(lo-hi)*zsum
                dh = -wp2*h*deriv*zdiff
                S += sh
                D += dh
                if charge == 1 and h == 3:
                    losses = dict(loss_plus=(sh-dh).imag, loss_minus=(sh+dh).imag)
            tau -= beta*deriv*zsum
            xi -= beta*wc*deriv*dzsum
            P -= wp2*gamma*dzpress
    return dict(B=bmag, Npar=npar, Nperp2=fw, S=S, D=D, P=P, tau=tau, xi=xi, **losses)
