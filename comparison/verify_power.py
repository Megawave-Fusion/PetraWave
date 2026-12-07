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

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("case",choices=("HD28_N8","HD07_N12","TEST1"))
    args=p.parse_args()
    folder=Path(__file__).resolve().parent/"cases"/args.case
    test=args.case=="TEST1"
    doc=json.loads((folder/("audit.json" if test else "comparison.json")).read_text("utf-8"))
    with np.load(folder/("power.npz" if test else "maps.npz"),allow_pickle=False) as z:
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
