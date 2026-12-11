"""Evaluate a saved D3 solution on its native mesh or requested plasma radii."""
import json

import numpy as np
from scipy.interpolate import CubicHermiteSpline

from .solve_d3_disk import Disk, ELL, Z0, OMEGA, C


def evaluate(folder, nt, rho=None, *, with_derivative=False):
    cfg = json.loads((folder / "solve.json").read_text())
    disk = Disk(cfg["nmod"], nt, cfg["nelm"], cfg["source_ntt"],
                folder / "d3.profnt", cfg.get("mxmvac", 11))
    with np.load(folder / "field.npz") as archive:
        nodes = archive["psi"][:disk.edge + 1]
        state = archive["state"][:len(nodes)].reshape(len(nodes), disk.nm, 3, 2)
    if rho is None:
        rho = nodes.copy()
    else:
        rho = np.asarray(rho).copy()
        np.testing.assert_allclose(rho[[0, -1]], [0, 1], atol=1e-7, rtol=0)
        rho[0], rho[-1] = nodes[0], nodes[-1]
        if len(nodes) == len(rho) and np.max(abs(nodes - rho)) < 3e-8:
            rho = nodes.copy()
        else:
            interp = CubicHermiteSpline(nodes, state[..., 0], state[..., 1], axis=0, extrapolate=False)
            state = np.stack((interp(rho), interp(rho, 1)), axis=-1)
    phases = np.exp(1j * disk.theta[:, None] * disk.m)
    values = np.einsum("tm,rmcd->dctr", phases, state) * (1000 * Z0 / ELL)
    Er, Et, Ez = values[0]
    E = np.stack(((Er + 1j * Et)/np.sqrt(2), (Er - 1j * Et)/np.sqrt(2), Ez))
    qi, qe = (np.empty((nt, len(rho))) for _ in range(2))
    for j, psi in enumerate(rho):
        g, r, major = disk.geom(psi, True)
        material, _, _ = disk.material(psi, major)
        angular_Er = (phases @ (1j * disk.m * state[j, :, 0, 0])) * (1000 * Z0 / ELL)
        curl = Et[:, j]/r + values[1, 1, :, j]/g - angular_Er/r
        const = .5 * OMEGA/(C * Z0)
        qi[:, j] = const * (material["loss_plus"] * abs(E[0, :, j])**2
                            + material["loss_minus"] * abs(E[1, :, j])**2)
        qe[:, j] = const * (material["P"].imag * abs(Ez[:, j])**2
                            - 2*material["tau"].imag * abs(curl)**2
                            - 2*material["xi"].imag * (curl.conj() * (8/major) * Ez[:, j]).real)
    if not all(np.isfinite(x).all() for x in (E, qi, qe)):
        raise ValueError("Nonfinite D3 observation")
    if with_derivative:
        dr, dt, dz = values[1]/.5  # rho = r/(0.5 m)
        derivative = np.stack(((dr+1j*dt)/np.sqrt(2),(dr-1j*dt)/np.sqrt(2),dz))
        return disk.theta, rho, E, qi, qe, derivative
    return disk.theta, rho, E, qi, qe


def native_audit(folder, out, nt):
    theta, rho, _, qi, qe = evaluate(folder, nt)
    r = .5 * rho
    R = 1.6 + np.cos(theta[:, None])*r
    widths = np.gradient(r)
    widths[[0, -1]] *= .5
    volume = (2*np.pi)**2 / nt * R * r * widths
    work = json.loads((folder/"solve.json").read_text())["antenna_work_W"]
    pi, pe = (float(np.sum(volume * q)) for q in (qi, qe))
    out.mkdir(parents=True, exist_ok=False)
    profiles = [(R*q).sum(axis=0)/R.sum(axis=0) for q in (qi, qe)]
    np.savetxt(out/"profiles.csv", np.column_stack((rho, *profiles)), delimiter=",",
               header="rho,D3_W_m3,electron_W_m3", comments="")
    summary = dict(theta_count=nt, radial_points=len(rho), D3_W=pi, electron_W=pe,
                   antenna_W=work, relative_balance=abs((pi+pe)/work - 1))
    (out/"power.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(summary)


def plot_case(folder, samples):
    import matplotlib.pyplot as plt
    theta,rho,E,qi,qe,dE = evaluate(folder,256,with_derivative=True)
    R = 1.6 + .5*rho*np.cos(theta[:,None])
    Z = .5*rho*np.sin(theta[:,None])
    if samples:
        np.savez_compressed(folder/"field_samples.npz",rho=rho,theta=theta,R_m=R,Z_m=Z,
                            E_circular_V_m=E,dE_dr_V_m2=dE,components=["Eplus","Eminus","Ezeta"])
    def wrap(values):
        return np.concatenate((values,values[:1]),axis=0)
    for filename,panels in (("field",[("|E|",np.linalg.norm(E,axis=0),"V/m")]),
                             ("power",[("D |l| = 3",qi,"W/m³"),("Electron",qe,"W/m³")])):
        fig,axes=plt.subplots(1,len(panels),figsize=(5*len(panels),4.5),squeeze=False,layout="constrained")
        for ax,(title,values,unit) in zip(axes[0],panels):
            image=ax.pcolormesh(wrap(R),wrap(Z),wrap(values),shading="gouraud",cmap="inferno")
            ax.set(aspect="equal",title=title,xlabel="R (m)",ylabel="Z (m)")
            fig.colorbar(image,ax=ax,label=unit)
        fig.suptitle("D3-N8 · 1 kA · 11 vacuum modes")
        fig.savefig(folder/(filename+".png"),dpi=160)
        plt.close(fig)
