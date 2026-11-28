import numpy as np
from .io import rng

def balanced_order(objects,y,seed,mpi=False):
    r=rng(*seed);groups=[]
    for obj in sorted(np.unique(objects)):
        ix=np.flatnonzero(objects==obj)
        if mpi:
            neg=r.permutation(ix[y[ix]<0]);pos=r.permutation(ix[y[ix]>0]);v=[]
            for a,b in zip(neg,pos):v.extend([a,b] if r.integers(2) else [b,a])
            if len(v)!=len(ix):raise ValueError('MPI3D labels not balanced')
            ix=np.array(v)
        else:ix=r.permutation(ix)
        groups.append(ix)
    order=[]
    for j in range(max(map(len,groups))):
        for g in r.permutation(len(groups)):
            if j<len(groups[g]):order.append(int(groups[g][j]))
    return np.array(order)

def mpi_roles(fold):
    f=rng(20261104).permutation(36);remain=f[18:]
    if fold:remain=rng([20261104,20261108,20261109][fold]).permutation(remain)
    return dict(R=f[:18],C=remain[:3],D=remain[3:6],V=remain[6:9],T=remain[9:])
def norb_roles(fold):
    out={k:[] for k in 'RCDVT'};seed=[20261104,20261108,20261109][fold]
    for cat in range(5):
        p=rng(seed,cat).permutation([4,6,7,8,9])
        for role,ix in [('R',p[:2]),('C',p[2:3]),('D',p[3:4]),('V',p[4:])]:out[role].extend((10*cat+ix).tolist())
        out['T'].extend([10*cat+i for i in [0,1,2,3,5]])
    return {k:np.array(v) for k,v in out.items()}
def assert_roles(roles):
    for a in roles:
        for b in roles:
            if a<b and set(roles[a])&set(roles[b]):raise ValueError('Overlapping object roles')
