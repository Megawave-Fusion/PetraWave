"""Production routines selected from test1_vacuum_weak_operator.py for the standalone distribution."""

from types import SimpleNamespace

import numpy as np

from audit_test1_independent_source import native_load

from build_test1_native_domain import scalar

from prepare_test1_aug_inputs import read_equilibrium

from toric_equvac_input_geometry import ToricEffectiveRadialMesh

class Test1Vacuum:
    def __init__(self, material, directory, native_surfaces):
        deck=(directory/'torica.inp').read_text()
        _,raw=read_equilibrium(directory/'equigs_19314')
        data=SimpleNamespace(antenna_offset_m=.01*scalar(deck,'dist_plaant'),
                             plasma_radius_m=raw[2,-1],wall_outer_m=.01*scalar(deck,'dist_plawall(1)'))
        self.mesh=ToricEffectiveRadialMesh.from_input(data,{k:int(scalar(deck,k)) for k in ('nelm','nptvac','imdedg')})
        self.theta=material.theta
        with np.load(native_surfaces) as g:
            np.testing.assert_array_equal(self.theta,g['theta'])
            self.source=native_load(deck,raw,g)
            self.edge=g['edge']
            self.offset=g['wall']-self.edge
        reconstructed=material.magnet.geometry.sample([1.],self.theta)[0][0]
        np.testing.assert_allclose(self.edge,reconstructed,atol=2e-13,rtol=0)
        self.length=material.length
        self.nphi=material.nphi
        self.modes=self.source['m']
        _,q=material.magnet.sample([1.],self.theta)
        self.s=-q[0,:,1,1]
        self.c=q[0,:,2,1]
        _,(_,angle)=material.magnet.frame_partials([1.],self.theta)
        self.pitch_theta=angle[0]
        if scalar(deck,'imdedg')!=2 or scalar(deck,'iezvac')!=1:
            raise ValueError('Unsupported vacuum model in the supplied TEST1 deck')

    def surface_terms(self,rho):
        scale=self.mesh.psimax_effective-1
        if rho<1 or rho>1+scale:
            raise ValueError('Outside vacuum')
        dr=self.offset/scale
        x=self.edge+(rho-1)*dr
        nt=len(self.theta)
        def dtheta(v):
            k=np.fft.fftfreq(nt)*nt
            return np.fft.ifft(1j*k[:,None]*np.fft.fft(v,axis=0),axis=0).real
        dt=dtheta(x)
        jac=dr[:,0]*dt[:,1]-dr[:,1]*dt[:,0]
        if np.min(jac)<=0:
            raise ValueError('Vacuum radial orientation')
        tau=np.linalg.norm(dt,axis=1)
        v=dt/tau[:,None]
        def frame(v,derivative=False):
            vr,vz=v.T
            zero=np.zeros(nt)
            tor=zero if derivative else np.ones(nt)
            return np.stack((np.stack((vz,zero,-vr),axis=1),
                             np.stack((self.c*vr,-self.s*tor,self.c*vz),axis=1),
                             np.stack((self.s*vr,self.c*tor,self.s*vz),axis=1)),axis=1)
        q=frame(v)
        def change(partial):
            return frame((partial-v*np.sum(v*partial,axis=1)[:,None])/tau[:,None],True)
        qr=change(dtheta(dr))
        qt=change(dtheta(dt))
        qt[:,1]-=self.pitch_theta[:,None]*q[:,2]
        qt[:,2]+=self.pitch_theta[:,None]*q[:,1]
        qp=np.stack((-q[...,1],q[...,0],np.zeros_like(q[...,2])),axis=-1)+1j*self.nphi*q
        zeros=np.zeros(nt)
        gr=np.stack((dt[:,1],zeros,-dt[:,0]),axis=1)[:,None,:]/jac[:,None,None]
        gt=np.stack((-dr[:,1],zeros,dr[:,0]),axis=1)[:,None,:]/jac[:,None,None]
        gp=np.stack((zeros,1/x[:,0],zeros),axis=1)[:,None,:]
        w=x[:,0]*jac/self.length**3/nt
        phase=np.exp(1j*self.modes[:,None]*self.theta)
        def gram(value,theta_deriv,radial,weight):
            # value[theta, local trial component, physical output component]
            nm=len(self.modes)
            state=np.empty((nm,nt,3,2,value.shape[-1]),complex)
            state[:,:,:,0,:]=value[None,...]+(1j*self.modes[:,None,None,None])*theta_deriv[None,...]
            state[:,:,:,1,:]=radial
            state*=phase[:,:,None,None,None]
            matrix=state.transpose(1,4,0,2,3).reshape(nt*value.shape[-1],nm*6)
            gram=matrix.conj().T @ (matrix*np.repeat(weight,value.shape[-1])[:,None])
            return gram.reshape(nm,6,nm,6)
        def div(g,a):
            return np.sum(g*a,axis=-1,keepdims=True)
        cval=np.cross(gr,qr)+np.cross(gt,qt)+np.cross(gp,qp)
        dval=div(gr,qr)+div(gt,qt)+div(gp,qp)
        cw=gram(cval,np.cross(gt,q),np.cross(gr,q),w*self.length**2)
        dw=gram(dval,div(gt,q),div(gr,q),w*self.length**2)
        # Keep the two mass directions apart so that neither the 1e12
        # parallel penalty nor cancellation hides the curl or JPW work.
        def mass(direction):
            value=np.tile(direction,(nt,1,1))
            z=np.zeros_like(value)
            return gram(value,z,z,w)
        transverse=-mass(np.eye(3)[:,:2])
        parallel=1e12*mass(np.eye(3)[:,2:])
        return dict(curl=cw,jpw=dw,transverse=transverse,parallel=parallel)

