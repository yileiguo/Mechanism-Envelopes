"""Adapters to the exact previously supplied confirm code and frozen feature cache."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
from . import util
sys.path.insert(0,str(util.ROOT/'legacy'))
from confirm import synthetic

BASELINES=['ERM','RankScale_task','RankScale_reconstruction','Full_task_continuous','Soft_task',
           'NonlinearShrink_task_continuous','GroupDRO_regularized','WDRO_Ridge_path','Paired_augmentation','Anchor_regression']

def gaussian(seed,spectrum,m):
    """Identical RNG calls to confirm.synthetic.observation; expose observed moments."""
    d,k,ep=40,12,1.2;noise=.8
    rng=np.random.default_rng(np.random.SeedSequence([seed,1,12345]))
    a=np.zeros(d);a[0]=1;a[1:9]=1;sd=np.ones(d);sd[1:13]=.35
    def sample(n):
        y=rng.normal(size=n);x=y[:,None]*a+rng.normal(size=(n,d))*sd
        return np.r_[x,-x],np.r_[y,-y]
    x,y=sample(160);xv,yv=sample(300)
    r=np.random.default_rng(np.random.SeedSequence([seed,0 if spectrum=='rank2' else 1,m,80,96]))
    V=np.linalg.qr(r.normal(size=(k,k)))[0]
    sv=np.r_[1.5,.8,np.zeros(k-2)] if spectrum=='rank2' else 1.5*.5**np.arange(k)
    B=(np.eye(d)[:,1:13]*sv)@V.T
    Bh=B+noise/np.sqrt(m)*r.normal(size=(d,k))
    Bv=B+noise/np.sqrt(96)*r.normal(size=(d,k))
    K=x.T@x/len(y);b=x.T@y/len(y)
    Hv=xv.T@xv/len(yv);cv=xv.T@yv/len(yv);qv=float(yv@yv/len(yv))
    scoreH=Hv+ep**2*(Bv@Bv.T-k*noise**2/96*np.eye(d))
    obs,truth=synthetic.observation(seed,spectrum,m)
    if not np.array_equal(Bh,obs['Bhat']) or not np.array_equal(x,obs['x']):
        raise RuntimeError('Gaussian legacy compatibility check failed')
    return {'K':K,'b':b,'xm':np.zeros(d),'ym':0.,'Bhat':Bh,'Bval':Bv,
        'Hv':Hv,'cv':cv,'qv':qv,'scoreH':scoreH,'epsilon':ep,'entry_sd':noise/np.sqrt(m),
        'obs':obs,'truth':truth,'N0':160,'Nv':300,'mv':96}
