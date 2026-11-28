"""Read frozen projections; select D or gated T only. Never refit a representation."""
from pathlib import Path
import numpy as np

class FrozenFeatureStore:
    def __init__(self,io,paths,assets,allow_artificial=False):
        self.io=io;self.paths=paths;self.assets=assets;self.test_enabled=False;self.loaded={};self.inputs={}
        self.allow_artificial=allow_artificial
        if not allow_artificial:
            for (ds,fold),a in assets.items():
                if np.asarray(a['K']).shape!=(64,64) or len(a['b'])!=64 or np.asarray(a['projection']).shape[1]!=64:raise RuntimeError('Frozen scientific dimension must remain 64')
                if 'ARTIFICIAL' in str(a):raise RuntimeError('Artificial reference assets prohibited')
        self.metadata={};self.raw={}
        self._inspect_mpi();self._inspect_norb()
    def _check(self,p,sha):
        if self.io.digest(p)!=sha:raise RuntimeError('Frozen feature/meta hash mismatch: '+str(p))
        self.inputs[str(p)]=sha
    def _manifest(self,ds,p):
        fm=self.io.read(p);self.inputs[str(p)]=self.io.digest(p)
        if not self.allow_artificial and 'ARTIFICIAL' in str(fm):raise RuntimeError('Artificial features prohibited')
        for f in sorted(f for d,f in self.assets if d==ds):
            if self.assets[ds,f]['feature_manifest']!=fm:raise RuntimeError('Frozen feature manifest changed')
        return fm
    def _inspect_mpi(self):
        root=self.paths['mpi3d_root']/'outputs';ff=root/'mpi3d_features_vit_b16';pp=root/'mpi3d_plan'
        fm=self._manifest('mpi3d',ff/'manifest.json');p=pp/'plan.json';plan=self.io.read(p);self.inputs[str(p)]=self.io.digest(p)
        if fm['spec']['plan_fingerprint']!=plan['fingerprint']:raise RuntimeError('MPI plan fingerprint mismatch')
        if not self.allow_artificial and ('ARTIFICIAL' in str(plan) or fm['spec'].get('backbone')!='vit_b16' or fm['spec'].get('dimension')!=768):raise RuntimeError('Expected original real ViT features')
        proj=root/'mpi3d_vit_b16/projection.npz'
        for fold in sorted(f for d,f in self.assets if d=='mpi3d'):
            a=self.assets['mpi3d',fold]
            if a['plan_fingerprint']!=plan['fingerprint']:raise RuntimeError('Saved MPI plan changed')
            self._check(proj,a['projection_sha'])
        # Opening a memmap does not fit/read test feature values. SHA verification is integrity-only.
        for role in ['train','calibration','validation','test']:
            fp=ff/(role+'_features.npy');mp=pp/(role+'_meta.npz');self._check(fp,fm['files'][role]);self._check(mp,plan['metadata_sha256'][role])
            with np.load(mp,allow_pickle=False) as m:
                ids=m['rows'][:,0].copy();y=m['y'].copy();obj=m['objects'].copy()
            raw=np.load(fp,mmap_mode='r',allow_pickle=False)
            if raw.ndim!=3 or len(raw)!=len(y) or raw.shape[1]!=(1 if role=='train' else 9):raise RuntimeError('MPI paired feature shape mismatch')
            self.metadata['mpi3d',role]=(ids,y,obj);self.raw['mpi3d',role]=raw
    def _inspect_norb(self):
        root=self.paths['cache']/'smallnorb/features';fm=self._manifest('smallnorb',root/'manifest.json')
        for split in ['training','testing']:
            fp=root/(split+'.npy');mp=root/(split+'_meta.npz');self._check(fp,fm['files'][split]);self._check(mp,fm['metadata'][split])
            with np.load(mp,allow_pickle=False) as m:cat=m['category'].astype(int);info=m['info'].astype(int)
            raw=np.load(fp,mmap_mode='r',allow_pickle=False)
            if raw.ndim!=2 or len(raw)!=len(cat):raise RuntimeError('NORB feature shape mismatch')
            mapping={}
            for i,(c,row) in enumerate(zip(cat,info)):
                key=(int(c),*map(int,row[:3]));light=int(row[3])
                if light<0 or light>5:raise RuntimeError('Invalid light')
                if key not in mapping:mapping[key]=np.full(6,-1,int)
                if mapping[key][light]!=-1:raise RuntimeError('Duplicate pose/light')
                mapping[key][light]=i
            if any((r<0).any() for r in mapping.values()):raise RuntimeError('Incomplete NORB light group')
            self.metadata['smallnorb',split]=mapping;self.raw['smallnorb',split]=raw
    def enable_test(self,all_heads_frozen):
        if not all_heads_frozen:raise RuntimeError('All planned sensitivity heads must be frozen before evaluating T')
        self.test_enabled=True
    def role(self,ds,fold,role):
        if role not in ['D','T']:raise RuntimeError('Only D and gated T are exposed; C/V are not fitting inputs')
        if role=='T' and not self.test_enabled:raise RuntimeError('Test gate is closed')
        ck=(ds,fold,role)
        if ck in self.loaded:return self.loaded[ck]
        a=self.assets[ds,fold];mean=np.asarray(a['mean'],float);P=np.asarray(a['projection'],float)
        objects=a['roles'][role]
        if ds=='mpi3d':
            zs=[];ys=[];os=[];ids=[]
            for source in ['calibration','validation','test']:
                ii,y,o=self.metadata[ds,source];ix=np.flatnonzero(np.isin(o,objects));raw=self.raw[ds,source]
                if not len(ix):continue
                z=np.empty((len(ix),9,P.shape[1]))
                for j in range(0,len(ix),128):z[j:j+128]=(np.asarray(raw[ix[j:j+128]],float)-mean)@P
                zs.append(z);ys.append(y[ix]);os.append(o[ix]);ids.append(ii[ix])
            if not zs:raise RuntimeError('No MPI role data')
            out=dict(z=np.concatenate(zs),y=np.concatenate(ys),obj=np.concatenate(os),ids=np.concatenate(ids))
        else:
            keys=np.asarray(a['pose_keys'],int);obj=keys[:,0]*10+keys[:,1];ix=np.flatnonzero(np.isin(obj,objects));zs=[]
            for pos in ix:
                k=tuple(keys[pos]);found=[s for s in ['training','testing'] if k in self.metadata[ds,s]]
                if len(found)!=1:raise RuntimeError('NORB pose must belong to exactly one official split')
                source=found[0];rows=self.metadata[ds,source][k]
                zs.append((np.asarray(self.raw[ds,source][rows],float)-mean)@P)
            out=dict(z=np.stack(zs),y=(30+5*keys[ix,2]-50)/20,obj=obj[ix],ids=ix)
        if len(np.unique(out['ids']))!=len(out['ids']) or set(np.unique(out['obj']))!=set(objects):raise RuntimeError('Role membership or pair IDs disagree')
        if not np.isfinite(out['z']).all():raise RuntimeError('Nonfinite projected features')
        self.loaded[ck]=out;return out
    def sample(self,ds,fold,saved):
        data=self.role(ds,fold,'D');lookup={int(v):i for i,v in enumerate(data['ids'])}
        try:ix=np.array([lookup[int(v)] for v in saved['ids']])
        except KeyError as e:raise RuntimeError('Saved D pair not in frozen D role') from e
        out={k:v[ix] for k,v in data.items()}
        if not np.array_equal(out['obj'],saved['objects']) or not np.allclose(out['y'],saved['targets'],atol=1e-12,rtol=0):raise RuntimeError('Saved D labels/objects mismatch')
        return out
