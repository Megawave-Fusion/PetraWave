"""Create a fresh CPython 3.12 numerical environment from the included Linux wheels."""
import argparse,os,platform,subprocess,sys,venv
from pathlib import Path

root=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('venv',type=Path,help='New environment directory, preferably on a Linux filesystem')
a=p.parse_args()
if sys.version_info[:2]!=(3,12) or sys.platform!='linux' or platform.machine()!='x86_64':
    p.error('The offline wheel set is for CPython 3.12, Linux x86_64 (including WSL2).')
dest=a.venv.resolve()
if dest.exists() and any(dest.iterdir()):p.error('Use a fresh environment directory')
venv.EnvBuilder(with_pip=False,symlinks=True).create(dest)
py=str(dest/'bin/python')
wheelhouse=root/'wheels_linux_cp312'
pipwheel=next(wheelhouse.glob('pip-*.whl'))
env=dict(os.environ,PYTHONNOUSERSITE='1',PIP_CONFIG_FILE=os.devnull,PIP_NO_INDEX='1')
env.pop('PYTHONHOME',None)
env['PYTHONPATH']=str(pipwheel)
subprocess.run([py,'-m','pip','install','--no-index','--no-deps','--ignore-installed',str(pipwheel)],check=True,env=env)
env.pop('PYTHONPATH')
subprocess.run([py,'-m','pip','install','--no-index','--find-links',str(wheelhouse),'-r',str(root/'requirements.txt')],check=True,env=env)
subprocess.run([py,'-m','pip','check'],check=True,env=env)
subprocess.run([py,'-c','import mfem.ser, numpy, scipy, matplotlib'],check=True,env=env)
print('Ready:',py)

