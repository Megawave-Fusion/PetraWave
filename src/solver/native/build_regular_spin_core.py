"""Production routines selected from build_regular_spin_core.py for the standalone distribution."""

import numpy as np

from scipy import sparse

from scipy.constants import epsilon_0

from scipy.special import eval_jacobi

from audit_independent_cylindrical_edge_rows import ring_forms

from solve_native_input_knot_annulus import equilibrated

from audit_native_shorted_vacuum_band import IndependentAnalyticHotProvider, ratio

def radial(modes,u,radius,order):
    # A=Er+i Etheta, B=Er-i Etheta, C=Ephi. In Cartesian components the
    # angular orders are respectively m+1, m-1, and m.
    s=np.r_[abs(modes+1),abs(modes-1),abs(modes)]
    amp=u**s
    ds=s*u**np.maximum(s-1,0)
    values=[amp];slopes=[ds/radius]
    for k in range(1,order+1):
        J=eval_jacobi(k,0,s,2*u*u-1)-1
        dJ=2*u*(1+s+k)*eval_jacobi(k-1,1,s+1,2*u*u-1)
        values.append(amp*J)
        slopes.append((ds*J+amp*dJ)/radius)
    return np.array(values),np.array(slopes)


def local_map(g,psi,rad,drad):
    n=len(g.modes);sn,cs,_,bp=g._pitch(psi)
    dp=bp/g.minor_radius_norm*cs**2
    idx=np.arange(n);rows=[];cols=[];vals=[]
    for k,(f,df) in enumerate(zip(rad,drad)):
        for c in range(3):
            v,d=f[c*n:(c+1)*n],df[c*n:(c+1)*n]
            er=.5 if c<2 else 0.
            et=(-.5j,.5j,0.)[c]
            ep=1. if c==2 else 0.
            eta=cs*et-sn*ep;par=sn*et+cs*ep
            for j,value in enumerate((er*v,er*d,eta*v,eta*d-dp*par*v,par*v,par*d+dp*eta*v)):
                if np.any(value):
                    rows.append(6*idx+j);cols.append((3*k+c)*n+idx);vals.append(value)
    return sparse.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(6*n,3*n*len(rad)))


def disk_forms(g,r0,order,q):
    nm=len(g.modes);size=3*nm*(order+1)
    mats=np.zeros((5,size,size),complex)
    bare=IndependentAnalyticHotProvider(case=g.case,input_path=g.input_path,modes=g.modes,ntheta=len(g.theta_nodes))
    bare.values['iezvac']=0
    scale=epsilon_0*g.omega**2*2*np.pi/g.jacobian_scale
    curl_check=0.
    for x,w in zip(*np.polynomial.legendre.leggauss(q)):
        u=(x+1)/2;rho=r0*u
        terms,e1,e2=ring_forms(g,rho,bare,verify=True)
        curl_check=max(curl_check,e1)
        z=local_map(g,rho,*radial(g.modes,u,r0,order))
        for im,m in enumerate([terms[0],terms[1]+terms[2],*terms[3:]]):
            mats[im]+=w*r0/2*scale*(z.conj().T@m@z)
        # Each radial node contributes once to all five completed forms.
        g._modal_components_cache.clear()
        bare._modal_components_cache.clear()
    return mats,curl_check


def condense(mats,P,degree):
    nb=len(P);last=(degree+1)*nb
    a=mats[:,:last,:last].sum(axis=0).astype(np.clongdouble)
    interior=a[nb:,nb:]
    f=equilibrated(np.asarray(interior,complex))
    rhs=-a[nb:,:nb]@P
    v=f(rhs).astype(np.clongdouble)
    for _ in range(2):v+=f(rhs-interior@v)
    tc=np.vstack((P,v))
    S=P.conj().T@(a[:nb]@tc)
    residual=ratio(interior@v-rhs,rhs)
    # Congruence of each work channel uses the trial solution on both sides.
    response=[tc.conj().T@(m[:last,:last]@tc) for m in mats]
    work=ratio(sum(response)-S,S)
    if max(work,residual)>1e-9:raise ValueError(f'core elimination {work} {residual}')
    return S,tc,np.asarray(response),dict(condensed_work_error=work,free_core_equation_error=residual)

