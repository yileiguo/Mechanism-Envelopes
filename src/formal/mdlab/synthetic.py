import numpy as np
from . import io
from .solvers import maxquad

def environments(k,eps):return np.concatenate([np.zeros((1,k)),eps*np.eye(k),-eps*np.eye(k)])
def truth(seed,d=40,k=12,spectrum='rank2',namespace=5):
    a=np.zeros(d);a[:9 if d==40 else 5]=1;sd=np.ones(d);sd[1:k+1]=.35
    V=np.linalg.qr(io.rng(namespace,seed,444,0 if spectrum=='rank2' else 1).normal(size=(k,k)))[0]
    sv=np.r_[1.5,.8,np.zeros(k-2)] if spectrum=='rank2' else 1.5*.5**np.arange(k)
    B=(np.eye(d)[:,1:k+1]*sv)@V.T;Sigma=np.outer(a,a)+np.diag(sd**2)
    return dict(a=a,sd=sd,B=B,Sigma=Sigma,c=a,eps=1.2)
def sample(t,seed,n,stream,namespace=5):
    r=io.rng(namespace,seed,stream);y=r.normal(size=n);x=y[:,None]*t['a']+r.normal(size=(n,len(t['a'])))*t['sd']
    return x,y
def shifted(t,x,y):
    eta=environments(t['B'].shape[1],t['eps']);z=x[:,None,:]+eta[None]@t['B'].T
    return dict(z=z,y=y,obj=np.zeros(len(y),int),ids=np.arange(len(y)))
def observed(seed,spectrum,m,nd,modern=False):
    namespace=6 if modern else 5;t=truth(seed,12 if modern else 40,4 if modern else 12,spectrum,namespace);k=t['B'].shape[1];dim=len(t['a'])
    # Fixed D/V realization across calibration budgets; nested D across task budgets.
    x,y=sample(t,seed,128 if not modern else 64,101,namespace);xv,yv=sample(t,seed,128,102,namespace)
    Bhat=t['B']+.8/np.sqrt(m)*io.rng(namespace,seed,m,103).normal(size=(dim,k))
    d=dict(D=shifted(t,x[:nd],y[:nd]),V=shifted(t,xv,yv),K=t['Sigma'],b=t['c'],xm=np.zeros(dim),ym=0.,eps=t['eps'],seed=seed,fold=0,dataset_id=namespace)
    if modern:
        xr,yr=sample(t,seed,160,104,namespace);xm=xr.mean(0);ym=yr.mean();xx=xr-xm;yy=yr-ym
        d.update(K=xx.T@xx/len(xx),b=xx.T@yy/len(xx),xm=xm,ym=float(ym),R_x=xr,R_y=yr)
    # C is not used as additional supervised data in E05/E06.
    return d,Bhat,t

def popmoments(t,free=False,bias=0.):
    shift=environments(t['B'].shape[1],t['eps'])@t['B'].T;d=len(t['a']);E=len(shift)
    Q=np.stack([t['Sigma']+np.outer(s,s) for s in shift]);C=np.repeat(t['c'][None],E,axis=0);q=np.ones(E)
    if free:
        Z=np.zeros((E,d+1,d+1));Z[:,:d,:d]=Q;Z[:,:d,d]=shift;Z[:,d,:d]=shift;Z[:,d,d]=1
        return Z,np.c_[C,np.zeros(E)],q
    # Fixed known nonzero deployed intercept; E05 bias=0.
    return Q,C-bias*shift,q+bias*bias

def oracle(t,space=None):
    m=popmoments(t);w,a=maxquad(*m,space=space);return w,a
