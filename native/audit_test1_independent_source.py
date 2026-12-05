"""Production routines selected from audit_test1_independent_source.py for the standalone distribution."""

from types import SimpleNamespace

import numpy as np

from build_test1_native_domain import scalar

from independent_analytic_input import TORIC_LIGHT_SPEED_M_S

from toric_equvac_input_geometry import ToricEffectiveRadialMesh, ToricEquvacInputGeometry

def native_load(deck,raw,surfaces):
    theta=surfaces["theta"]
    nt=int(scalar(deck,"ntt"))
    nmod=int(scalar(deck,"nmod"))
    if nt!=len(theta) or nmod%2!=1:
        raise ValueError("Source grid and equilibrium geometry mismatch")
    data=SimpleNamespace(antenna_offset_m=.01*scalar(deck,"dist_plaant"),
                         plasma_radius_m=raw[2,-1],wall_outer_m=.01*scalar(deck,"dist_plawall(1)"),
                         antenna_length_m=.01*scalar(deck,"antlen"),antenna_center_theta_rad=np.deg2rad(scalar(deck,"theant")),
                         antenna_antlc_dimensionless=scalar(deck,"antlc"))
    mesh=ToricEffectiveRadialMesh.from_input(data,{k:int(scalar(deck,k)) for k in ("nelm","nptvac","imdedg")})
    edge,wall=surfaces["edge"],surfaces["wall"]
    drho=(wall-edge)/(mesh.psimax_effective-1)
    sheet=edge+(mesh.psiant_effective-1)*drho
    dt=np.fft.ifft(np.fft.fft(sheet,axis=0)*(1j*nt*np.fft.fftfreq(nt))[:,None],axis=0).real
    unit=TORIC_LIGHT_SPEED_M_S/(2*np.pi*scalar(deck,"freqcy"))
    jac=(drho[:,0]*dt[:,1]-dt[:,0]*drho[:,1])/unit**2
    tau=np.linalg.norm(dt,axis=1)/unit
    if np.any(jac<=0):
        raise ValueError("Nonpositive sheet Jacobian")
    metric=dict(tntau=tau,tntovj=tau/jac,trhs=sheet[:,0]/unit)
    strap=SimpleNamespace(data=data,length_unit_m=unit,antenna_metric=lambda angle:metric)
    envelope,_=ToricEquvacInputGeometry.discrete_antjy(strap,nt)
    weighted=envelope/(metric["trhs"]*metric["tntovj"])
    modes=np.arange(-(nmod//2),nmod//2+1)
    coeff=np.fft.fft(weighted)[modes%nt]/nt
    return dict(m=modes,sheet_RZ_m=sheet,strap=envelope,metric_weighted=weighted,
                rhs_eta=1j*coeff,rhs_row_1based=3+2*int(scalar(deck,"nvrb"))*np.arange(nmod),
                source_node_1based=mesh.jpsant_one_based)

