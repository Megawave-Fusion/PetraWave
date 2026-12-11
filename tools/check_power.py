"""Evaluate two signed density maps on a shared grid at prescribed antenna current."""
import argparse
import json
from pathlib import Path
import numpy as np

def channel_metrics(petram, toric, volume):
    """Inputs have shape (shell, angle, channel), with positive cell volumes in m³."""
    if petram.shape != toric.shape or petram.ndim != 3 or volume.shape != petram.shape[:2]:
        raise ValueError("Mismatched grids or channels")
    if not all(np.isfinite(a).all() for a in (petram,toric,volume)) or np.any(volume<=0):
        raise ValueError("Invalid density or cell volume")
    weights=volume[:,:,None]
    ref2=np.sum(weights*toric**2,axis=(0,1))
    if np.any(ref2<=0):
        raise ValueError("A reference channel has zero norm; report absolute error for that channel")
    rel=np.sqrt(np.sum(weights*(petram-toric)**2,axis=(0,1))/ref2)
    return rel,np.sum(weights*petram,axis=(0,1)),np.sum(weights*toric,axis=(0,1))

def check_d3(folder):
    summary=json.loads((folder/"checks"/"summary.json").read_text("utf-8"))
    audit=json.loads((folder/"checks"/"audit.json").read_text("utf-8"))
    measured={}
    with np.load(folder/"data"/"power.npz",allow_pickle=False) as z:
        volume=z["volume_m3"]
        if not np.isfinite(volume).all() or np.any(volume<0) or np.any(volume[:,1:-1]<=0):
            raise ValueError("Invalid D3 toroidal quadrature")
        w=volume[:,1:-1]
        major_radius=z["R_m"][:,1:-1]
        for channel in ("D3","electron"):
            a=z[channel+"_native_W_m3"]
            b=z[channel+"_toric_W_m3"]
            if a.shape!=volume.shape or b.shape!=volume.shape: raise ValueError("D3 grid mismatch")
            x,y=a[:,1:-1],b[:,1:-1]
            err=np.sqrt(np.sum(w*(x-y)**2)/np.sum(w*y**2))
            shell=w.sum(axis=0)
            xa=np.sum(major_radius*x,axis=0)/major_radius.sum(axis=0)
            ya=np.sum(major_radius*y,axis=0)/major_radius.sum(axis=0)
            radial=np.sqrt(np.sum(shell*(xa-ya)**2)/np.sum(shell*ya**2))
            np.testing.assert_allclose([err,radial],[summary[channel+"_density_L2"],
                                       summary[channel+"_radial_L2"]],rtol=1e-10)
            powers=[float(np.sum(volume*density)) for density in (a,b)]
            np.testing.assert_allclose(powers,[audit["nominal_map_integrals_W"][channel+"_"+code]
                                               for code in ("native","toric")],rtol=1e-12)
            measured[channel]=dict(spatial_relative_L2=err,radial_relative_L2=radial,
                                   petram_map_integral_W=powers[0],toric_map_integral_W=powers[1])
    print(json.dumps(dict(case="D3_N8",input_A=1000,channels=measured,
                          matches_sealed_comparison=True),indent=2,allow_nan=False))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("case",choices=("HD28_N8","HD07_N12","TEST1","D3_N8"))
    args=p.parse_args()
    folder=Path(__file__).resolve().parents[1]/"benchmarks"/args.case
    if args.case=="D3_N8":
        check_d3(folder)
        return
    test=args.case=="TEST1"
    doc=json.loads((folder/"checks"/"power.json").read_text("utf-8"))
    with np.load(folder/"data"/"power.npz",allow_pickle=False) as z:
        if test:
            names=doc["channels"]
            cmp=doc["pairs"]["PetraM_vs_refined_TORIC"]
            a=z["petram_maps"]; b=z["toric_maps"][:,:,:len(names)]
            expected=(cmp["spatial_relative_L2"],cmp["own_integrated_MW"],cmp["reference_integrated_MW"])
            unit="MW at 1 kA"
        else:
            if doc["case"]!=args.case:raise ValueError("Case mismatch")
            names=z["channels"].tolist()
            a=z["petram"].transpose(0,2,1); b=z["toric"].transpose(0,2,1)
            expected=[[doc["channels"][n][k] for n in names] for k in ("spatial_relative_L2","petram_W_per_A2","toric_W_per_A2")]
            unit="W per A²"
        volume=z["volume"]
        observed=channel_metrics(a,b,volume)
        # A net integral can cancel to zero. Its rounding scale is the sum of
        # absolute cell work, which has the same units as the net integral.
        unsigned=[np.sum(volume[:,:,None]*np.abs(field),axis=(0,1)) for field in (a,b)]
    np.testing.assert_allclose(observed[0],expected[0],rtol=2e-10,atol=0)
    differences=[]
    for actual,ref,scale in zip(observed[1:],expected[1:],unsigned):
        difference=np.abs(actual-ref)
        differences.append(difference.tolist())
        if np.any(difference>64*np.finfo(float).eps*scale):
            raise ValueError("Integrated power differs beyond its summation rounding scale")
    print(json.dumps(dict(case=args.case,integrated_power_unit=unit,channels=names,
                     spatial_relative_L2=observed[0].tolist(),petram_power=observed[1].tolist(),
                     toric_power=observed[2].tolist(),absolute_integral_replay_difference=differences,
                     matches_sealed_comparison=True),indent=2))

if __name__=="__main__":main()
