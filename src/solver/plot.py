"""Plot the newly solved Petra-M electric field and, when present, its full heating maps."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from run import ROOT,CASES,arrays

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case',choices=CASES)
    parser.add_argument('output',type=Path)
    parser.add_argument('--samples',action='store_true',help='Also export complex vector fields and physical derivatives on the figure grid')
    args=parser.parse_args()
    case,d=args.case,args.output
    doc=json.loads((d/'solve.json').read_text())
    if doc['case']!=case:raise ValueError('Case mismatch')
    if case=='D3_N8':
        from d3.observe_d3 import plot_case
        plot_case(d,args.samples)
        return
    z=arrays(d/'electric.npz')
    data=ROOT/'cases'/case
    obs=arrays(data/'observation_grid.npz')
    if case=='TEST1':
        from test1_species_observer import SpeciesMaterial
        from compare_test1_independent_drive import NativeCubic
        from independent_analytic_input import TORIC_LIGHT_SPEED_M_S
        mat=SpeciesMaterial(data)
        theta=np.arange(128)*2*np.pi/128
        def xy(r,t):
            coords=mat.magnet.geometry.sample(r,t)[0]
            return coords[...,0],coords[...,1]
        re=np.linspace(obs['edges'][0],1,321)
        rc=(re[1:]+re[:-1])/2
        f=NativeCubic(z['plasma_knots'],z['radial_abscissae'],z['plasma_raw'])
        unit=1e3*4e-7*np.pi*TORIC_LIGHT_SPEED_M_S/mat.length
        phase=np.exp(1j*np.outer(z['modes'],theta))
        E=np.einsum('rmc,mt->rtc',f(rc)*unit,phase)
        if args.samples:
            radial=np.einsum('rmc,mt->rtc',f(rc,1)*unit,phase)
            angular=np.einsum('rmc,mt->rtc',f(rc)*unit,1j*z['modes'][:,None]*phase)
            nr,nt=mat.magnet.geometry.sample(rc,theta)[-2:]
            _,frame=mat.magnet.sample(rc,theta)
            (fr,ft,_),_=mat.magnet.frame_partials(rc,theta)
            ds=np.einsum('rti,rtij->rtj',nr[...,None]*radial+nt[...,None]*angular,frame)
            ds+=np.einsum('rti,rtij->rtj',E,nr[...,None,None]*fr+nt[...,None,None]*ft)
            desc='physical normal derivative in fixed cylindrical components'
    else:
        from rebuild import hd_provider
        from observe_complete_mixed_order_disk_field import fields,sample_field
        mat=hd_provider(case)
        theta=obs['theta'];nodes=z['nodes'];m=mat.modes
        def xy(r,t):
            a=mat.physical.plasma_radius_m
            return mat.physical.major_radius_m+a*np.outer(r,np.cos(t)),a*np.outer(r,np.sin(t))
        parts=[];slopes=[];bounds=[]
        for j,(lo,hi) in enumerate(zip(obs['edges'][:-1],obs['edges'][1:]),-1):
            local=np.linspace(lo,hi,7)
            r=(local[:-1]+local[1:])/2
            vals,der=fields(mat,nodes,z['coefficients'],z['masks'],z['core_coefficients'],j,r)
            parts.append(sample_field(vals,theta,m,6,z['mode_factors']))
            if args.samples:slopes.append(sample_field(der,theta,m,6,z['mode_factors']))
            bounds.extend(local[:-1])
        E=np.concatenate(parts);re=np.r_[bounds,1.]
        if args.samples:
            ds=np.concatenate(slopes)
            desc='physical radial derivative in field-aligned components'
    if args.samples:
        rc=(re[:-1]+re[1:])/2
        R,Z=xy(rc,theta)
        np.savez_compressed(d/'field_samples.npz',rho=rc,theta=theta,R_m=R,Z_m=Z,E_local_V_m=E,
                            dE_V_m2=ds,derivative_definition=desc)
    te=np.r_[theta,theta[0]+2*np.pi]-np.pi/len(theta)
    x,y=xy(re,te)
    fig,ax=plt.subplots(figsize=(6.2,5),layout='constrained')
    im=ax.pcolormesh(x,y,np.linalg.norm(E,axis=-1),shading='flat',cmap='viridis',vmin=0)
    ax.set(aspect='equal',xlabel='R [m]',ylabel='Z [m]',title=f'{case}   |E|   ·   {doc["input_A"]} A')
    fig.colorbar(im,ax=ax,label='V/m')
    fig.savefig(d/'field.png',dpi=180);plt.close(fig)
    if (d/'power.npz').exists():
        q=arrays(d/'power.npz')
        np.testing.assert_array_equal(q['shells'],np.arange(len(obs['edges'])-1))
        x,y=xy(obs['edges'],te)
        fig,axs=plt.subplots(2,3,figsize=(12,7.2),layout='constrained')
        for i,ax in enumerate(axs.flat):
            if i>=5:ax.axis('off');continue
            v=q['density'][:,i];lim=max(np.quantile(abs(v),.99),np.finfo(float).tiny)
            im=ax.pcolormesh(x,y,v,shading='flat',cmap='RdBu_r',vmin=-lim,vmax=lim)
            ax.set(aspect='equal',xlabel='R [m]',ylabel='Z [m]',title=q['channels'][i].replace('_',' '))
            fig.colorbar(im,ax=ax,shrink=.78,extend='both')
        fig.suptitle(f'{case}   ·   {str(q["units"])}   ·   symmetric 99th percentile color limits')
        fig.savefig(d/'power.png',dpi=175);plt.close(fig)

if __name__=='__main__':main()

