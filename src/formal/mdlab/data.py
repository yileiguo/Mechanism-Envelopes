from __future__ import annotations
import numpy as np
from . import io
from .sampling import mpi_roles,norb_roles,assert_roles,balanced_order
from .solvers import weighted_rows,moments

def pca(x,d=64):
    mean=x.mean(0);xx=np.asarray(x,float)-mean;ev,U=np.linalg.eigh(xx.T@xx/len(xx));ix=np.argsort(ev)[::-1][:d]
    if len(ix)!=d or ev[ix].min()<=1e-10:raise ValueError('Reference PCA rank below fixed scientific dimension 64')
    P=U[:,ix]/np.sqrt(ev[ix]);return mean,P

def _project(f,mean,P):
    z=np.empty((*f.shape[:-1],P.shape[1]),np.float64)
    for j in range(0,len(f),128):z[j:j+128]=(np.asarray(f[j:j+128],float)-mean)@P
    if not np.isfinite(z).all():raise ValueError('Invalid projected features')
    return z

class RealData:
    """Read-only frozen features. No predictor training uses a test slice."""
    def __init__(self,paths,dataset,fold):
        self.dataset=dataset;self.fold=fold;self.scale=400 if dataset=='smallnorb' else 1
        self.roles=mpi_roles(fold) if dataset=='mpi3d' else norb_roles(fold);assert_roles(self.roles)
        if dataset=='mpi3d':self._mpi(paths)
        elif dataset=='smallnorb':self._norb(paths)
        else:raise ValueError(dataset)
        self.E=self.z.shape[1];R=self.slice('R');ref=R['z'][:,0];y=R['y']
        self.xm=ref.mean(0);self.ym=float(y.mean());a=ref-self.xm;t=y-self.ym
        self.K=a.T@a/len(a);self.b=a.T@t/len(t);np.linalg.cholesky(self.K)
        for name in self.roles:
            if len(np.unique(self.obj[np.isin(self.obj,self.roles[name])]))!=len(self.roles[name]):raise ValueError(f'Missing {name} objects')
        self.info.update({'dataset':dataset,'fold':fold,'roles':self.roles,'mean':self.mean,'projection':self.P,
                          'K':self.K,'b':self.b,'xm':self.xm,'ym':self.ym,'scale':self.scale})
    def _mpi(self,paths):
        root=paths['mpi3d_root'];ff=root/'outputs/mpi3d_features_vit_b16';pp=root/'outputs/mpi3d_plan';proj=root/'outputs/mpi3d_vit_b16/projection.npz'
        fm=io.read(ff/'manifest.json');plan=io.read(pp/'plan.json')
        if fm['spec']['plan_fingerprint']!=plan['fingerprint']:raise ValueError('MPI3D plan/feature fingerprint mismatch')
        if 'ARTIFICIAL' in str(plan):raise ValueError('Artificial cache prohibited in real experiments')
        expected=mpi_roles(0)['R']
        if set(plan['family_split']['train'])!=set(expected):raise ValueError('Original R families differ')
        if fm['spec'].get('backbone')!='vit_b16' or fm['spec'].get('dimension')!=768:raise ValueError('Expected frozen ViT-B/16 768-D cache')
        p=np.load(proj,allow_pickle=False);self.mean=p['mean'];self.P=p['projection']
        if self.P.shape!=(768,64):raise ValueError('Original projection must be 768x64')
        zs=[];ys=[];os=[];ids=[]
        for idx,role in enumerate(['train','calibration','validation','test']):
            meta=pp/(role+'_meta.npz');f=ff/(role+'_features.npy')
            if io.digest(meta)!=plan['metadata_sha256'][role] or io.digest(f)!=fm['files'][role]:raise ValueError('MPI3D cache hash mismatch')
            a=np.load(f,mmap_mode='r',allow_pickle=False);m=np.load(meta,allow_pickle=False)
            if len(a)!=len(m['y']) or a.shape[-1]!=768:raise ValueError('MPI3D dimensions disagree')
            z=_project(a,self.mean,self.P)
            if role=='train':
                if z.shape[1]!=1:raise ValueError('Reference cache must be nominal-only')
                z=np.repeat(z,9,axis=1)
            elif z.shape[1]!=9:raise ValueError('Non-reference cache must contain nine paired environments')
            zs.append(z);ys.append(m['y']);os.append(m['objects']);ids.append(m['rows'][:,0])
        self.z=np.concatenate(zs);self.y=np.concatenate(ys);self.obj=np.concatenate(os);self.ids=np.concatenate(ids)
        if len(np.unique(self.ids))!=len(self.ids):raise ValueError('Duplicate MPI pair IDs')
        self.info={'feature_manifest':fm,'plan_fingerprint':plan['fingerprint'],'projection_sha':io.digest(proj)}
        # Verify the reused PCA really belongs to R alone.
        if not np.allclose(self.z[np.isin(self.obj,self.roles['R']),0].mean(0),0,atol=1e-5):raise ValueError('Reused R projection mean mismatch')
        ref=self.z[np.isin(self.obj,self.roles['R']),0]
        if not np.allclose(ref.T@ref/len(ref),np.eye(64),atol=1e-4,rtol=1e-4):raise ValueError('Reused R whitening covariance mismatch')
    def _norb(self,paths):
        out=paths['cache']/'smallnorb/features';fm=io.read(out/'manifest.json');features=[];cats=[];infos=[]
        for split in ['training','testing']:
            f=out/(split+'.npy');m=out/(split+'_meta.npz')
            if io.digest(f)!=fm['files'][split] or io.digest(m)!=fm['metadata'][split]:raise ValueError('NORB feature hash mismatch')
            features.append(np.load(f,mmap_mode='r',allow_pickle=False));a=np.load(m,allow_pickle=False);cats.append(a['category']);infos.append(a['info'])
        # Raw feature arrays total ~95 MB; no images or encoder stay in solver memory.
        raw=np.concatenate(features);cat=np.concatenate(cats).astype(int);info=np.concatenate(infos).astype(int)
        obj=cat*10+info[:,0];el=info[:,1];az=info[:,2];light=info[:,3]
        key=np.stack([cat,info[:,0],el,az],axis=1);keys,inv=np.unique(key,axis=0,return_inverse=True)
        rows=np.full((len(keys),6),-1,dtype=int)
        for i,g in enumerate(inv):
            if rows[g,light[i]]!=-1:raise ValueError('Duplicate NORB light for pose')
            rows[g,light[i]]=i
        if np.any(rows<0):raise ValueError('Incomplete six-light NORB pairs')
        self.obj=keys[:,0]*10+keys[:,1];self.y=(30+5*keys[:,2]-50)/20;self.ids=np.arange(len(keys))
        refrows=rows[np.isin(self.obj,self.roles['R']),0];self.mean,self.P=pca(raw[refrows])
        zz=_project(raw,self.mean,self.P);self.z=zz[rows];self.info={'feature_manifest':fm,'pose_keys':keys,'official_train_test_objects_disjoint':True}
    def slice(self,role):
        ix=np.flatnonzero(np.isin(self.obj,self.roles[role]));return {k:v[ix] for k,v in dict(z=self.z,y=self.y,obj=self.obj,ids=self.ids).items()}
    def case(self,seed,nc,nd):
        stream=1 if self.dataset=='mpi3d' else 2
        out={};audit={'role_objects':self.roles,'seed':seed,'n_C':nc,'n_D':nd}
        for role,n,ns in [('C',nc,101),('D',nd,102),('V',128,103)]:
            s=self.slice(role)
            order=io.rng(stream,self.fold,seed,ns).permutation(len(s['y'])) if role=='C' else balanced_order(s['obj'],s['y'],[stream,self.fold,seed,ns],self.dataset=='mpi3d')
            ix=order[:n]
            if len(ix)!=n:raise ValueError('Insufficient blocks for budget')
            out[role]={k:v[ix] for k,v in s.items()};audit[role]={'ids':s['ids'][ix],'objects':s['obj'][ix],'targets':s['y'][ix]}
        out.update(K=self.K,b=self.b,xm=self.xm,ym=self.ym,eps=1.,audit=audit)
        return out

def observed_moments(s,xm,ym,free=False):
    return moments(*weighted_rows(s['z'],s['y'],s['obj'],free,xm,ym))
def evaluate(z,y,obj,w,b,dataset):
    pred=z@w+b;err=(pred-y[:,None])**2;ids=np.unique(obj);loss=np.stack([err[obj==o].mean(0) for o in ids])
    # Independently recompute through per-object augmented quadratic moments.
    X=np.concatenate([z,np.ones((*z.shape[:2],1))],axis=2);theta=np.r_[w,b]
    for i,o in enumerate(ids):
        m=observed_moments(dict(z=z[obj==o],y=y[obj==o],obj=obj[obj==o]),np.zeros(z.shape[-1]),0,True)
        from .solvers import risk
        if not np.allclose(loss[i],risk(theta,*m),atol=1e-8,rtol=1e-8):raise RuntimeError('Direct versus quadratic evaluation mismatch')
    ev=loss.mean(0);r={'test_worst_mse':float(ev.max()),'test_mean_mse':float(ev.mean()),'test_nominal_mse':float(ev[0])}
    if dataset=='smallnorb':r.update({k.replace('mse','degree2'):v*400 for k,v in list(r.items())})
    if dataset=='mpi3d':
        acc=np.stack([((pred[obj==o]>=0)==(y[obj==o,None]>0)).mean(0) for o in ids]).mean(0)
        r['test_worst_accuracy']=float(acc.min())
    return r,loss,ids
