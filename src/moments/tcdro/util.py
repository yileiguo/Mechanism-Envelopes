from __future__ import annotations
import csv, hashlib, json, os, platform, time
from pathlib import Path
from contextlib import contextmanager
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for a in iter(lambda:f.read(8<<20), b''): h.update(a)
    return h.hexdigest()

def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def write(path, value):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    os.replace(tmp,p)

def csv_write(path,rows):
    if not rows:return
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)

def code_hash():
    h=hashlib.sha256()
    files=[ROOT/'run.py']+sorted((ROOT/'tcdro').glob('*.py'))
    files+=sorted((ROOT/'legacy/confirm').glob('*.py'))
    for p in files:h.update(str(p.relative_to(ROOT)).encode());h.update(p.read_bytes())
    return h.hexdigest()

def lock(out,settings):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    payload={'settings':settings,'code_sha256':code_hash()}
    fp=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    p=out/'study_lock.json'
    if p.exists() and read(p)['fingerprint']!=fp:
        raise ValueError(f'Run settings/input/code changed. Use a new output directory: {out}')
    if not p.exists():
        from importlib.metadata import version
        versions={'python':platform.python_version()}
        for name in ['numpy','scipy','matplotlib','cvxpy','clarabel']:
            versions[name]=version(name)
        write(p,{'fingerprint':fp,**payload,'created_unix':time.time(),'versions':versions})
    return fp

@contextmanager
def exclusive(out):
    import fcntl
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    with (out/'.run.lock').open('w') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError(f'Another process is writing {out}')
        try:yield
        finally:fcntl.flock(f,fcntl.LOCK_UN)

def status(out,stage,done,total):
    write(Path(out)/'status.json',{'stage':stage,'completed':done,'total':total,'updated_unix':time.time()})

def save_selection(out,key,fp,models,W,b,context,audit,geometries=None):
    p=Path(out)/'selected'/(key+'.npz');p.parent.mkdir(parents=True,exist_ok=True)
    a={'w':np.asarray(W),'b':np.asarray(b)}
    if geometries is not None:a['geometry']=np.asarray(geometries)
    tmp=p.with_name(p.stem+'.tmp.npz');np.savez_compressed(tmp,**a);os.replace(tmp,p)
    write(p.with_suffix('.json'),{'fingerprint':fp,'models':models,'context':context,
        'audit':audit,'weights_sha256':digest(p),'test_opened_during_selection':False})

def load_selection(out,key,fp):
    p=Path(out)/'selected'/(key+'.json');v=read(p)
    if v['fingerprint']!=fp or digest(p.with_suffix('.npz'))!=v['weights_sha256']:
        raise ValueError(f'Selected artifact changed: {p}')
    return v,np.load(p.with_suffix('.npz'),allow_pickle=False)

def ready(out,key,fp):
    if not (Path(out)/'selected'/(key+'.json')).exists():return False
    _,a=load_selection(out,key,fp);a.close();return True
