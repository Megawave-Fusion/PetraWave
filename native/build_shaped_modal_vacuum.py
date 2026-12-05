"""Production routines selected from build_shaped_modal_vacuum.py for the standalone distribution."""

import numpy as np

from scipy import sparse

from scipy.constants import epsilon_0, mu_0

from scipy.interpolate import BarycentricInterpolator

from audit_native_shorted_vacuum_band import ratio

from build_native_input_driven_exterior import TORIC_C

from input_only_toric_equivalent_antenna_source import build_input_only_toric_equivalent_source

def frame(v,sn,cs,derivative=False):
    # v contains poloidal R,Z unit-vector components, or their derivative.
    vr,vz=v.T
    zero=np.zeros_like(vr)
    tor=zero if derivative else np.ones_like(vr)
    return np.stack((np.stack((vz,zero,-vr),axis=1),
                     np.stack((cs*vr,-sn*tor,cs*vz),axis=1),
                     np.stack((sn*vr,cs*tor,sn*vz),axis=1)),axis=2)


def bases(geometry,pitch,r,theta):
    met=geometry.surface_metric(r,theta)
    tangent=np.column_stack([met[c+'_theta_m'] for c in ('R','Z')])
    h=np.linalg.norm(tangent,axis=1)
    tangent/=h[:,None]
    def derivative(key):
        dv=np.column_stack([met[c+key] for c in ('R','Z')])
        return (dv-tangent*np.sum(dv*tangent,axis=1)[:,None])/h[:,None]
    return (met,frame(tangent,*pitch),frame(derivative('_psi_theta_m'),*pitch,True),
            frame(derivative('_theta_theta_m'),*pitch,True))


def curl(met,n,e,ep,et):
    rp,zp,rt,zt=[met[k][:,None] for k in ('R_psi_m','Z_psi_m','R_theta_m','Z_theta_m')]
    jac=rp*zt-zp*rt
    if np.min(jac)<=0: raise ValueError('bad orientation')
    R=met['R_m'][:,None]
    dR=lambda j:(zt*ep[:,j]-zp*et[:,j])/jac
    dZ=lambda j:(rp*et[:,j]-rt*ep[:,j])/jac
    return np.stack((1j*n*e[:,2]/R-dZ(1),dZ(0)-dR(2),dR(1)+e[:,1]/R-1j*n*e[:,0]/R),axis=1)


def curl_oracle(geom,pitch,n):
    # Independent centered differences of the physical cylindrical components.
    r=(1+geom.mesh.psimax_effective)/2
    theta=np.linspace(.1,5.8,11)
    m=7
    values=np.array([.7j,-.33,.2+.6j])
    slopes=np.array([.13+.2j,-.3j,1.1])
    def sampled(p,t):
        _,Q,*_=bases(geom,pitch,p,t)
        return np.exp(1j*m*t)[:,None]*((Q@(values+(p-r)*slopes)))
    met,Q,Qp,Qt=bases(geom,pitch,r,theta)
    ph=np.exp(1j*m*theta)[:,None]
    e=sampled(r,theta)
    ep=ph*(Qp@values+Q@slopes)
    et=ph*(Qt@values+1j*m*(Q@values))
    step=1.e-6
    fd1=(sampled(r+step,theta)-sampled(r-step,theta))/(2*step)
    fd2=(sampled(r,theta+step)-sampled(r,theta-step))/(2*step)
    exact=curl(met,n,e[...,None],ep[...,None],et[...,None])[...,0]
    # Solve the coordinate-gradient equations directly instead of using inverse-J entries.
    jac=np.stack([np.stack([met[c+suffix] for c in ('R','Z')],axis=1)
                  for suffix in ('_psi_m','_theta_m')],axis=1)
    grad=np.linalg.solve(jac,np.stack([fd1,fd2],axis=1))
    R=met['R_m']
    fd=np.stack([1j*n*e[:,2]/R-grad[:,1,1],grad[:,1,0]-grad[:,0,2],
                 grad[:,0,1]+e[:,1]/R-1j*n*e[:,0]/R],axis=1)
    err=ratio(exact-fd,fd)
    if err>2e-8: raise ValueError(f'physical curl {err}')
    return err


def divergence(met,n,e,ep,et):
    rp,zp,rt,zt=[met[k][:,None] for k in ('R_psi_m','Z_psi_m','R_theta_m','Z_theta_m')]
    jac=rp*zt-zp*rt
    return ((zt*ep[:,0]-zp*et[:,0]+rp*et[:,2]-rt*ep[:,2])/jac
            +(e[:,0]+1j*n*e[:,1])/met['R_m'][:,None])


def assemble(geo,g,order,nt,radial_factor=1,freeze_band_support=False,return_first=False,
             inner_only_antenna_band=False,jpw=False,*,first_cell_cuts=(),first_parent_only=False,
             retained_parent_faces=None,support_width_in_parent_cells=None):
    surface=geo.mesh
    nodes=np.linspace(1,surface.psimax_effective,surface.nelvac*radial_factor+1)
    parent_ant=int(np.argmin(abs(nodes-surface.psiant_effective)))
    parent_end=len(nodes)-1
    if abs(nodes[parent_ant]-surface.psiant_effective)>1e-12: raise ValueError('antenna is off-grid')
    cuts=np.asarray(first_cell_cuts,dtype=float)
    if cuts.ndim!=1 or not np.all(np.diff(np.r_[0.,cuts,1.])>0):
        raise ValueError('First-cell cuts must increase strictly between zero and one')
    if first_parent_only and (not jpw or not return_first or parent_ant<=1 or freeze_band_support):
        raise ValueError('First-parent diagnostic requires JPW, first-element data and a separate antenna')
    # The exception bands are defined on the parent grid. Splitting the first
    # element must not move the current sheet or narrow its modal support.
    width_in_cells=radial_factor if freeze_band_support else 1
    faces=np.arange(parent_end+1)
    if retained_parent_faces is not None or support_width_in_parent_cells is not None:
        if freeze_band_support or first_parent_only:
            raise ValueError('Explicit vacuum support is incompatible with implicit band or first-cell-only controls')
        if support_width_in_parent_cells is not None:
            width_in_cells=support_width_in_parent_cells
        if not isinstance(width_in_cells,(int,np.integer)) or width_in_cells<1:
            raise ValueError('Band must span a positive integer number of parent cells')
        if retained_parent_faces is not None:
            faces=np.asarray(retained_parent_faces)
        required={0,1,parent_end,parent_ant,width_in_cells,parent_ant-width_in_cells,parent_end-width_in_cells}
        if not inner_only_antenna_band:
            required.add(parent_ant+width_in_cells)
        if (faces.ndim!=1 or not np.issubdtype(faces.dtype,np.integer) or
                np.any(np.diff(faces)<=0) or faces[0]!=0 or faces[-1]!=parent_end or not required.issubset(faces)):
            raise ValueError('Vacuum mesh must resolve every antenna, wall and exceptional-band endpoint')
        nodes=nodes[faces]
    band_nodes=np.r_[0.,cuts,faces[1:]]
    if cuts.size:
        nodes=np.r_[nodes[0],nodes[0]+(nodes[1]-nodes[0])*cuts,nodes[1:]]
    ant=int(np.searchsorted(band_nodes,parent_ant))
    pitch=g._pitch(1.)[:2]
    check=curl_oracle(geo,pitch,g.toroidal_mode)
    coord={};counter=0
    def key(j,c,k,m):
        if (c or jpw) and k in (0,order):
            face=j+int(k==order)
            # Separate vacuum subdomains meet at the sheet antenna; normal E
            # may jump there. Inside either subdomain JPW needs H(div).
            if jpw and c==0 and face==ant:return ('antenna_normal',j,c,k,m)
            return ('face',face,c,m)
        return ('cell',j,c,k,m)
    theta=np.arange(nt)*2*np.pi/nt
    row=[];col=[];blocks=[]
    nodes_t=np.linspace(0.,1.,order+1)
    nodes_n=(np.polynomial.legendre.leggauss(order)[0]+1)/2
    Bt=BarycentricInterpolator(nodes_t,np.eye(order+1))
    Bn=BarycentricInterpolator(nodes_n,np.eye(order)) if order>1 else None
    if any(int(geo.values[k])!=v for k,v in [('nmod',len(g.modes)),('mxmvac',11),('iezvac',1),('imdedg',2)]):
        raise ValueError('unverified vacuum band or parallel dielectric')
    edge_band=int(geo.values['nmod'])//2
    bulk_band=int(geo.values['mxmvac'])//2
    for j,(a,b) in enumerate(zip(nodes[:-1],nodes[1:])):
        if first_parent_only and j>len(cuts):
            break
        width=b-a
        comp=[];slot=[];modes=[];indices=[]
        # TORIC applies its ordinary vacuum cutoff after the essential
        # outer antenna rows, while the inner antenna rows return early.
        special=(0,parent_end) if inner_only_antenna_band and j>=ant else (0,parent_ant,parent_end)
        mid=.5*(band_nodes[j]+band_nodes[j+1])
        near=min(abs(mid-s) for s in special)<width_in_cells
        for c in (0,1,2):
            for k in range(order+int(c!=0 or jpw)):
                band=edge_band if near else bulk_band
                if (c or jpw) and k in (0,order):
                    face=j+int(k==order)
                    if c and face==len(nodes)-1: continue  # PEC tangential field
                    band=edge_band if min(abs(band_nodes[face]-s) for s in special)<width_in_cells else bulk_band
                for m in range(-band,band+1):
                    site=key(j,c,k,m)
                    if site not in coord:
                        coord[site]=counter;counter+=1
                    indices.append(coord[site]);comp.append(c);slot.append(k);modes.append(m)
        c,k,m=map(np.asarray,(comp,slot,modes))
        if j==0 and return_first:
            first=(a,b,np.asarray(indices),c,k,m)
        phase=np.exp(1j*np.outer(theta,m));K=np.zeros((len(c),len(c)),complex)
        for u,w in zip(*np.polynomial.legendre.leggauss(order+3)):
            u=(u+1)/2
            v=Bt(u)[k];d=Bt.derivative(u)[k]/width
            normal=c==0
            if not jpw:
                v[normal]=1. if Bn is None else Bn(u)[k[normal]]
                d[normal]=0. if Bn is None else Bn.derivative(u)[k[normal]]/width
            met,Q,Qp,Qt=bases(geo,pitch,a+width*u,theta)
            E=Q[:,:,c]*v
            Dp=Qp[:,:,c]*v+Q[:,:,c]*d
            Dt=Qt[:,:,c]*v+E*(1j*m)
            C=curl(met,g.toroidal_mode,E,Dp,Dt)*phase[:,None,:]
            jac=met['R_psi_m']*met['Z_theta_m']-met['Z_psi_m']*met['R_theta_m']
            weight=met['R_m']*jac*(2*np.pi/nt)*width*w/2
            C=(np.sqrt(weight/mu_0)[:,None,None]*C).reshape(-1,len(c))
            K+=C.conj().T@C
            if jpw:
                D=np.sqrt(weight/mu_0)[:,None]*phase*divergence(met,g.toroidal_mode,E,Dp,Dt)
                K+=D.conj().T@D
            for axis,eps in enumerate((1.,1.,-1e12)):
                loc=np.flatnonzero(c==axis)
                F=np.sqrt(weight)[:,None]*phase[:,loc]*v[loc]
                K[np.ix_(loc,loc)]-=epsilon_0*g.omega**2*eps*(F.conj().T@F)
        row.append(np.repeat(indices,len(indices)));col.append(np.tile(indices,len(indices)));blocks.append(K.ravel())
    A=sparse.coo_matrix((np.concatenate(blocks),(np.concatenate(row),np.concatenate(col))),shape=(counter,counter)).tocsc()
    trace=np.array([coord['face',0,c,m] for c in (1,2) for m in g.modes])
    if first_parent_only:
        far=np.array([coord['face',len(cuts)+1,c,m] for c in range(3)
                      for m in range(-bulk_band,bulk_band+1)])
        return A,trace,far,check,first
    source=np.array([coord['face',ant,1,m] for m in g.modes])
    result=A,trace,source,check
    return (*result,first) if return_first else result

