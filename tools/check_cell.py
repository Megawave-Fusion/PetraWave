"""Reassemble one archived production cell per case in temporary Linux storage."""
from pathlib import Path
import argparse, io, json, os, subprocess, sys, tempfile, zipfile
import numpy as np
def compare(rebuilt, reference):
    result={}
    with np.load(rebuilt,allow_pickle=False) as x,np.load(io.BytesIO(reference),allow_pickle=False) as y:
        metadata={"probe_bubble","probe_trace","before","after"}
        missing=set(y.files)-set(x.files)
        if set(x.files)-set(y.files) or missing-metadata:raise ValueError(f"Unexpected arrays {x.files}, {y.files}")
        for name in sorted(missing):
            value=y[name]
            if value.shape!=() or not np.isfinite(value):raise ValueError(name)
            result[name]={"reference_only_diagnostic":float(value)}
        for key in x.files:
            a,b=x[key],y[key]
            if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError(key)
            if b.dtype.kind in "biu":
                if not np.array_equal(a,b):raise ValueError(key)
                result[key]={"identical":True}
            else:
                d=float(np.linalg.norm(a-b));norm=float(np.linalg.norm(b))
                result[key]={"difference_norm":d,"reference_norm":norm,"relative":(d/norm if norm else None)}
    return result
def main():
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("case",choices=["HD07_N12","HD28_N8","TEST1"])
    cli.add_argument("--package", type=Path, required=True, help="Extracted PetraM_2p5D reproduction package")
    cli.add_argument("--bundle", type=Path, required=True, help="Verified original reproduction ZIP")
    args=cli.parse_args();case=args.case
    idx={"HD28_N8":164,"HD07_N12":271,"TEST1":0}[case]
    with tempfile.TemporaryDirectory() as scratch,zipfile.ZipFile(args.bundle) as z:
        cmd=[sys.executable,"-B",str(args.package.resolve()/"rebuild.py"),case,scratch,"--first",str(idx),"--stop",str(idx+1)]
        if case!="TEST1":cmd+=["--part","rings"]
        subprocess.run(cmd,check=True,env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1"),stdout=sys.stderr)
        output={}
        for part in (["elements","trace_correction"] if case=="HD07_N12" else ["elements"]):
            file=f"{part}/{idx:03d}.npz" if case=="TEST1" else f"{part}/{idx:04d}.npz"
            output[file]=compare(Path(scratch)/file,z.read(f"PetraM_2p5D/cases/{case}/{file}"))
        if case=="TEST1":
            for file in ["elements/000_map.npz","core_operator.npz","domain.npz"]:
                output[file]=compare(Path(scratch)/file,z.read(f"PetraM_2p5D/cases/{case}/{file}"))
    print(json.dumps({"case":case,"cell":idx,"arrays":output},indent=2,allow_nan=False))
if __name__=="__main__":main()
