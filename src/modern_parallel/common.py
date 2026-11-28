from __future__ import annotations
import os,sys,json,hashlib,math
from pathlib import Path

def project_modules(root):
    root=Path(root).expanduser().resolve()
    if not (root/'mdlab/runner.py').is_file():raise FileNotFoundError('Experiment project not found: '+str(root))
    if Path(__file__).resolve().is_relative_to(root):raise RuntimeError('Place this utility OUTSIDE the original experiment project to preserve its source fingerprint.')
    if 'mdlab.io' in sys.modules and Path(sys.modules['mdlab.io'].ROOT).resolve()!=root:raise RuntimeError('Use one project per process; start a fresh process for another project.')
    sys.path.insert(0,str(root))
    from mdlab.resources import configure
    configure()
    from mdlab import io
    from mdlab import runner
    return io,runner,io.paths(root/'config/paths.json')

def resource_budget():
    def read(p):
        try:return Path(p).read_text().strip()
        except OSError:return None
    affinity=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count() or 1
    quotas=[float(affinity)];raw=read('/sys/fs/cgroup/cpu.max')
    if raw and not raw.startswith('max'):
        q,p=map(int,raw.split());quotas.append(q/p)
    else:
        q=read('/sys/fs/cgroup/cpu/cpu.cfs_quota_us');p=read('/sys/fs/cgroup/cpu/cpu.cfs_period_us')
        if q and p and int(q)>0:quotas.append(int(q)/int(p))
    effective=min(quotas);mem={}
    for line in (read('/proc/meminfo') or '').splitlines():
        a=line.split()
        if len(a)>=2:mem[a[0].rstrip(':')]=int(a[1])*1024
    host_available=mem.get('MemAvailable',mem.get('MemTotal',2*2**30));limits=[];available=[host_available]
    for limit_p,current_p in [('/sys/fs/cgroup/memory.max','/sys/fs/cgroup/memory.current'),('/sys/fs/cgroup/memory/memory.limit_in_bytes','/sys/fs/cgroup/memory/memory.usage_in_bytes')]:
        a=read(limit_p);b=read(current_p)
        if a and a.isdigit() and int(a)<2**60:
            limit=int(a);limits.append(limit)
            available.append(max(0,limit-(int(b) if b and b.isdigit() else 0)))
    free=min(available);reserve=768*2**20;per_worker=1280*2**20
    cpu_cap=max(1,int(effective));memory_cap=max(1,int(max(0,free-reserve)//per_worker))
    cap=max(1,min(4,cpu_cap,memory_cap))
    return {'effective_cpus':effective,'memory_limit_bytes':min(limits+[mem.get('MemTotal',host_available)]),'available_memory_bytes':free,
        'reserved_parent_memory_bytes':reserve,'estimated_bytes_per_worker':per_worker,'safe_worker_ceiling':cap,'blas_threads_per_worker':1,'maximum_default_workers':4}

def verify_done(io,folder):
    a=io.read(folder/'done.json')
    for name,sha in a['files'].items():
        if io.digest(folder/name)!=sha:raise RuntimeError('Completed output checksum mismatch: '+str(folder/name))
    return a
