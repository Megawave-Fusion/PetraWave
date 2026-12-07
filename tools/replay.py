"""Redraw an archived case at fixed current and validate its fields and power channels."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case",choices=["HD28_N8","HD07_N12","TEST1"])
    cli.add_argument("output",type=Path,help="Fresh output folder")
    cli.add_argument("--shell",type=int,help="Recompute and validate this zero-based power shell from the saved electric field")
    cli.add_argument("--package", type=Path, required=True, help="Extracted PetraM_2p5D reproduction package")
    cli.add_argument("--acceptance", type=Path, required=True, help="Restored workspace acceptance directory")
    args=cli.parse_args()
    source=args.acceptance.resolve()/("TEST1_offline" if args.case=="TEST1" else args.case)
    kit=args.package.resolve()
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    def invoke(tool,*params):
        return subprocess.run([sys.executable,"-B",str(kit/tool),args.case,str(out),*map(str,params)],
            check=True,env=env,text=True,stdout=subprocess.PIPE).stdout
    for name in ("solve.json","electric.npz","power.npz"):
        shutil.copyfile(source/name,out/name)
    invoke("plot.py","--samples")
    result=json.loads(invoke("validate.py","--power",out/"power.npz"))
    (out/"full_validation.json").write_text(json.dumps(result,indent=2)+"\n","utf-8")
    if args.shell is not None:
        report=invoke("observe.py","--shell",args.shell)
        product=Path(report.strip().splitlines()[-1])
        check=json.loads(invoke("validate.py","--power",product))
        (out/"shell_validation.json").write_text(json.dumps(check,indent=2)+"\n","utf-8")
    print(args.case,"PASS",out,flush=True)

if __name__=="__main__":
    main()
