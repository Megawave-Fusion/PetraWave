"""Input-driven circular D3 Fourier/Hermite solve, using the Petra-M hot response.

This benchmark driver reads one physical temperature profile. The reference
field, antenna Fourier dump and reference matrices are never solver inputs.
"""
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from .petram_d3_response import response, temperature_profiles, TORIC_ELMASS_G, TORIC_PTMASS_G, TORIC_ELCHAR_STATC

C = 2.9979e8
OMEGA = 2*np.pi*45.7e6
ELL = C/OMEGA
Z0 = C*4e-7*np.pi


def outer(a,b):
    return a.conj()[:,:,None]*b[:,None,:]


class Disk:
    def __init__(self,nm,nt,nel,source_nt,profile,vacuum_modes=11):
        if nm%2!=1 or nt<2*nm or source_nt<2*nm or nel<12:
            raise ValueError("Unresolved spectral basis or radial mesh")
        self.nm,self.nt,self.nel,self.source_nt=nm,nt,nel,source_nt
        if not 1<=vacuum_modes<=nm or vacuum_modes%2!=1:
            raise ValueError("Expected an odd vacuum mode count within the plasma basis")
        self.vacuum_modes=vacuum_modes
        self.m=np.arange(nm)-nm//2
        self.k=(self.m[:,None]-self.m[None,:])%nt
        self.theta=2*np.pi*np.arange(nt)/nt
        self.vac=int(nel*(.36/1.36))+1
        self.edge=nel-self.vac
        self.h=1/self.edge
        self.sheet=self.edge+1+int((1.16-1)/self.h)
        self.grid=np.r_[np.arange(self.edge+1)*self.h,
                        1+np.arange(self.sheet-self.edge)*self.h,
                        1+(np.arange(self.vac+1)[self.sheet-self.edge-1:])*self.h]
        self.grid[0]=1e-4*self.h
        self.grid[self.edge+1]+=1e-4*self.h
        assert len(self.grid)==nel+3
        self.profile=profile
        lines=[line.strip() for line in profile.read_text().splitlines()]
        density=np.fromstring(lines[lines.index("NE_CM3")+1],sep=" ")
        if (lines[1].split()!=["2","1"] or density.shape!=(5,) or
            not np.all(density==5e12) or float(lines[lines.index("D_CONC")+1])!=1.):
            raise ValueError("This D3-N8 implementation expects pure D at constant 5e12/cm³")
        self.width=6*nm

    def geom(self,psi,plasma):
        g=.5 if plasma else .18/(self.vac*self.h)
        r=.5*psi if plasma else .5+(psi-1)*g
        return g/ELL,r/ELL,(1.6+r*np.cos(self.theta))/ELL

    def material(self,psi,R):
        # Identical values above and below the equator at zero magnetic pitch.
        te,ti=temperature_profiles(psi,self.profile)
        half=np.arange(self.nt//2+1)
        values=response(R[half]*ELL,te,ti)
        mirror=np.minimum(np.arange(self.nt),(-np.arange(self.nt))%self.nt)
        return {k:v[mirror] for k,v in values.items()},te,ti

    def derivatives(self,psi,plasma):
        g,r,R=self.geom(psi,plasma)
        # Channel order within each component is value, Fourier m, d/dpsi.
        c=np.zeros((self.nt,3,9),complex)
        c[:,0,3]=-1j*8/R
        c[:,0,6]=-np.sin(self.theta)/R
        c[:,0,7]=1j/r
        c[:,1,0]=1j*8/R
        c[:,1,6]=-np.cos(self.theta)/R
        c[:,1,8]=-1/g
        c[:,2,1]=-1j/r
        c[:,2,3]=1/r
        c[:,2,5]=1/g
        d=np.zeros((self.nt,9),complex)
        d[:,0]=1/r+np.cos(self.theta)/R
        d[:,2]=1/g
        d[:,3]=-np.sin(self.theta)/R
        d[:,4]=1j/r
        d[:,6]=1j*8/R
        return g,r,R,c,d

    def modal(self,local):
        f=(np.fft.fft(local,axis=0)/self.nt)[self.k]
        a=f.reshape(self.nm,self.nm,3,3,3,3)
        # last four axes are test component/channel, trial component/channel
        m,n=self.m[:,None,None,None],self.m[None,:,None,None]
        block=np.empty((self.nm,self.nm,3,2,3,2),complex)
        block[:,:,:,0,:,0]=(a[:,:,:,0,:,0]+m*a[:,:,:,1,:,0]+n*a[:,:,:,0,:,1]+m*n*a[:,:,:,1,:,1])
        block[:,:,:,1,:,0]=a[:,:,:,2,:,0]+n*a[:,:,:,2,:,1]
        block[:,:,:,0,:,1]=a[:,:,:,0,:,2]+m*a[:,:,:,1,:,2]
        block[:,:,:,1,:,1]=a[:,:,:,2,:,2]
        return block.transpose(0,2,3,1,4,5).reshape(self.width,self.width)

    def surface(self,psi,plasma):
        g,r,R,c,d=self.derivatives(psi,plasma)
        k=c.conj().transpose(0,2,1)@c
        if plasma:
            mat,te,ti=self.material(psi,R)
            parallel=mat["P"].copy()
            if psi>.975:
                x=(psi-.975)/.025
                parallel-=1e12*x*x*np.exp(-.25*(1/x-1)**2)
            k[:,0,0]-=mat["S"]
            k[:,3,3]-=mat["S"]
            k[:,0,3]+=1j*mat["D"]
            k[:,3,0]-=1j*mat["D"]
            k[:,6,6]-=parallel
            k+=2*mat["tau"][:,None,None]*outer(c[:,2],c[:,2])
            par=np.zeros_like(d)
            par[:,6]=8/R
            k+=mat["xi"][:,None,None]*(outer(c[:,2],par)+outer(par,c[:,2]))
            # IFLR=0 retains the non-resonant rho_i derivative term in this
            # serial reference. Its circular phase cancels between test/trial.
            b=3.2/(ELL*R)
            ze=1e4*TORIC_ELCHAR_STATC*b/(TORIC_ELMASS_G*C*100*OMEGA)
            zi=ze*TORIC_ELMASS_G/(2*TORIC_PTMASS_G)
            wp2=4*np.pi*5e12*TORIC_ELCHAR_STATC**2/(TORIC_ELMASS_G*OMEGA**2)
            rho=wp2/(511e3*ze**2)*(te/(1-2*ze)+ti/(1+2*zi))
            # In TORIC's serial IFLR=0 path, initialization forces ICOSIG=2
            # and IBWELD=0. At zero pitch the assembled material is evaluated
            # on the first trial mode and reused for the entire surface.
            control=-max(5,abs(self.m[0]))*np.exp(-10*psi**4)*mat["S"].real*(self.h*g)**2
            corrections=[]
            for sign,coefficient in ((1,control),(-1,rho+control)):
                spin=np.column_stack((np.exp(-sign*1j*self.theta)/R-1/r,
                                      np.full(self.nt,-sign/r),np.full(self.nt,1/g)))
                s=outer(spin,spin)*coefficient[:,None,None]/2
                sc=s.copy()
                sc[:,0,1],sc[:,1,0]=s[:,1,0],s[:,0,1]
                corrections.append((sign,s[:,2,1],s[:,1,2]))
                for a in range(2):
                    for j in range(2):
                        polar=1 if a==j else (1j*sign if a==0 else -1j*sign)
                        k[:,3*a:3*a+3,3*j:3*j+3]+=sc*polar
        else:
            k+=outer(d,d)
            k[:,0,0]-=1
            k[:,3,3]-=1
            k[:,6,6]+=1e12
        J=R*r*g
        block=self.modal(k*J[:,None,None])
        if plasma:
            delta=self.m[:,None]-self.m[None,:]
            for sign,v21,v12 in corrections:
                for a in range(2):
                    for j in range(2):
                        pol=1 if a==j else (1j*sign if a==0 else -1j*sign)
                        for ir,jr,val,sgn in ((1,0,v21,1),(0,1,v12,-1)):
                            block[2*a+ir::6,2*j+jr::6]+=pol*sgn*delta*(np.fft.fft(J*val)/self.nt)[self.k]
        return block

    def face(self,psi):
        g,r,R,c,_=self.derivatives(psi,False)
        k=np.zeros((self.nt,9,9),complex)
        k[:,3,:]=-R[:,None]*r*c[:,2,:]
        k[:,6,:]= R[:,None]*r*c[:,1,:]
        return self.modal(k)

    def source(self):
        g,r,_=self.geom(self.grid[self.sheet],False)
        angle=2*np.pi*np.fft.fftfreq(self.source_nt)
        arc=r*angle
        j=np.where(abs(arc)*ELL<=.2,np.cos(arc),0.)*g/((1.6/ELL)+r*np.cos(angle))
        return (np.fft.fft(j)/len(j))[self.m%len(j)]

    def matrix(self):
        n=len(self.grid)
        L,D,U=np.zeros((3,n,self.width,self.width),complex)
        gx,gw=np.polynomial.legendre.leggauss(3)
        for i in range(n-1):
            if i in (self.edge,self.sheet):
                F=self.face(self.grid[i]+(.01*self.h if i==self.edge else 0.))
                U[i]+=F
                D[i+1]-=F
                continue
            for u,w in zip((gx+1)/2,gw/2):
                p=self.surface(self.grid[i]+self.h*u,i<self.edge)
                h=self.h
                shapes=np.array([[(1+2*u)*(1-u)**2,-6*u*(1-u)/h],
                                 [u*(1-u)**2*h,(1-u)*(1-3*u)],
                                 [u*u*(3-2*u),6*u*(1-u)/h],
                                 [(u-1)*u*u*h,u*(3*u-2)]])
                for a,target in enumerate((D[i],U[i],L[i+1],D[i+1])):
                    left,right=a//2,a%2
                    for ir in range(2):
                        for jr in range(2):
                            for x in range(2):
                                for y in range(2):
                                    target[x::2,y::2]+=h*w*shapes[2*left+x,ir]*shapes[2*right+y,jr]*p[ir::2,jr::2]
        def clear(i,row):
            for a in (L,D,U):
                a[i,row]=0
        for j,m in enumerate(self.m):
            base=6*j
            for c,retain in enumerate((-1,1,0)):
                if m!=retain:
                    row=base+2*c
                    clear(0,row)
                    if c==2:
                        D[0,row,row]=1
                    else:
                        D[0,row,base]=1
                        D[0,row,base+2]=1j if c==0 else -1j
            row=base+5
            clear(self.edge,row)
            D[self.edge,row,base+4]=1
            for i in (self.edge+1,self.sheet+1):
                for row in (base+2,base+4):
                    clear(i,row)
                    D[i,row,row]=1
                    L[i,row,row]=-1
            for row in (base+2,base+4):
                D[-1,row,row]=1e33
            if abs(m)>self.vacuum_modes//2:
                for i in range(self.edge+2,n-1):
                    if i==self.sheet:
                        continue
                    rows=slice(base,base+6)
                    clear(i,rows)
                    D[i,rows,rows]=np.eye(6)*1e12
        b=np.zeros((n,self.width),complex)
        b[self.sheet,2::6]=1j*self.source()
        return L,D,U,b


def solve(L,D,U,b):
    gain=np.empty_like(U)
    factors=[]
    scales=[]
    for i in range(len(b)):
        scale=np.maximum.reduce([abs(m[i]).max(axis=1) for m in (L,D,U)])
        left=L[i]/scale[:,None]
        pivot=D[i]/scale[:,None]
        if i:
            pivot-=left@gain[i-1]
        factor=lu_factor(pivot)
        gain[i]=lu_solve(factor,U[i]/scale[:,None])
        factors.append(factor)
        scales.append(scale)
    def inverse(rhs):
        y=np.zeros_like(b)
        for i,row in enumerate(rhs):
            v=row.copy()
            if i:
                v-=L[i]@y[i-1]
            y[i]=lu_solve(factors[i],v/scales[i])
        for i in range(len(y)-2,-1,-1):
            y[i]-=gain[i]@y[i+1]
        return y
    def res(x):
        # Extended accumulation makes residual correction independent of
        # cancellation in the double-precision elimination.
        def act(a,y):
            return np.einsum("bij,bj->bi",a,y.astype(np.clongdouble),optimize=False)
        r=act(D,x)-b
        r[1:]+=act(L[1:],x[:-1])
        r[:-1]+=act(U[:-1],x[1:])
        return np.array(r,complex)
    x=inverse(b)
    r=res(x)
    for _ in range(3):
        trial=x-inverse(r)
        check=res(trial)
        if np.linalg.norm(check)>=np.linalg.norm(r):
            break
        x,r=trial,check
    return x,float(np.linalg.norm(r)/np.linalg.norm(b))


def run_case(profile: Path, out: Path, *, nelm=1920, nmod=31, ntt=256, source_ntt=1024, vacuum_modes=11):
    """Assemble and solve the original D3-N8 case at fixed current in an empty directory."""
    shutil.copyfile(profile,out/"d3.profnt")
    disk=Disk(nmod,ntt,nelm,source_ntt,profile,vacuum_modes)
    blocks=disk.matrix()
    state,residual=solve(*blocks)
    if not np.all(np.isfinite(state)):
        raise ArithmeticError("Nonfinite driven solution")
    work=-2*np.pi**2*Z0*1e6*np.vdot(state[disk.sheet,2::6],disk.source()).real
    np.savez_compressed(out/"field.npz",m=disk.m,psi=disk.grid,state=state,
                        antenna=disk.source(),plasma_edge=disk.edge,sheet=disk.sheet)
    status=dict(case="D3_N8", input_A=1000, port_W=work, free_residual=residual,antenna_work_W=work,nmod=nmod,ntt=ntt,
                source_ntt=source_ntt,nelm=nelm,
                profile_sha256=hashlib.sha256(profile.read_bytes()).hexdigest(),
                effective_icosig=2,effective_ibweld=0,mxmvac=vacuum_modes)
    (out/"solve.json").write_text(json.dumps(status,indent=2,allow_nan=False))
    return status
