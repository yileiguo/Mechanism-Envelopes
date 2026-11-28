from __future__ import annotations
import hashlib,json,os,platform,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def clean(x):
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,Path):return str(x)
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [clean(v) for v in x]
    if isinstance(x,float) and not np.isfinite(x):raise ValueError('Nonfinite JSON number')
    return x
def fingerprint(x):return hashlib.sha256(json.dumps(clean(x),sort_keys=True,separators=(',',':')).encode()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp')
    with t.open('w') as f:json.dump(clean(x),f,ensure_ascii=False,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(t,p)
def npz(p,**kw):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp')
    with t.open('wb') as f:np.savez_compressed(f,**kw);f.flush();os.fsync(f.fileno())
    os.replace(t,p)
def rng(*ids):return np.random.default_rng(np.random.SeedSequence([int(v) for v in ids]))
def versions():
    import importlib.metadata as im
    out={'python':sys.version.split()[0],'platform':platform.platform()}
    for n in ['numpy','scipy','cvxpy','clarabel','torch','torchvision','matplotlib','POT']:
        try:out[n]=im.version(n)
        except im.PackageNotFoundError:out[n]=None
    return out
def code_hash():
    return fingerprint({str(p.relative_to(ROOT)):digest(p) for p in sorted(ROOT.rglob('*.py')) if not any(v in p.parts for v in ['cache','runs','__pycache__'])})
class Lock:
    def __init__(self,p):self.p=Path(p)
    def __enter__(self):
        import fcntl
        self.p.parent.mkdir(parents=True,exist_ok=True);self.f=self.p.open('a+')
        try:fcntl.flock(self.f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:self.f.close();raise RuntimeError(f'Another process owns {self.p}')
        return self
    def __exit__(self,*a):
        import fcntl
        fcntl.flock(self.f,fcntl.LOCK_UN);self.f.close()
def lock_spec(p,spec):
    p=Path(p)
    if p.exists():
        if read(p)!=clean(spec):raise RuntimeError(f'Fingerprint changed; use a NEW output directory: {p}')
    else:write(p,spec)
def paths(file=None):
    out=read(file or ROOT/'config/paths.json')
    for k,v in out.items():
        p=Path(v).expanduser();out[k]=p if p.is_absolute() else ROOT/p
    return out
