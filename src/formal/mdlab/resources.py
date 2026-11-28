"""Use cgroup limits, not host advertised cores/RAM."""
import os,shutil
from pathlib import Path
def _text(p):
    try:return Path(p).read_text().strip()
    except OSError:return None
def resources():
    affinity=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count() or 1
    quota=None;s=_text('/sys/fs/cgroup/cpu.max')
    if s and not s.startswith('max'):a,b=map(int,s.split());quota=a/b
    if quota is None:
        a=_text('/sys/fs/cgroup/cpu/cpu.cfs_quota_us');b=_text('/sys/fs/cgroup/cpu/cpu.cfs_period_us')
        if a and b and int(a)>0:quota=int(a)/int(b)
    lims=[]
    for p in ['/sys/fs/cgroup/memory.max','/sys/fs/cgroup/memory/memory.limit_in_bytes']:
        s=_text(p)
        if s and s.isdigit() and int(s)<2**60:lims.append(int(s))
    ram=os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES');limit=min(lims+[ram])
    return {'affinity_cpus':affinity,'cpu_quota':quota,'effective_cpus':min(affinity,quota or affinity),
        'memory_limit_bytes':limit,'blas_threads':1,'solver_jobs':1,'dataloader_workers':0,
        'feature_batch_default':4 if limit<4*2**30 else 64}
def configure():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        os.environ[k]='1'
