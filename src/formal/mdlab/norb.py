from __future__ import annotations
import gzip,os,struct,time
from pathlib import Path
import numpy as np
from . import io
from .resources import resources
WEIGHT_SHA='f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'
def header(p):
    with open(p,'rb') as f:
        magic,nd=struct.unpack('<ii',f.read(8));dims=struct.unpack('<'+'i'*max(3,nd),f.read(4*max(3,nd)))[:nd];offset=f.tell()
    dtype={0x1e3d4c55:np.dtype('u1'),0x1e3d4c54:np.dtype('<i4')}.get(magic)
    if dtype is None:raise ValueError('Unknown NORB magic')
    if Path(p).stat().st_size != offset+int(np.prod(dims))*dtype.itemsize:raise ValueError('Truncated NORB matrix')
    return np.memmap(p,mode='r',dtype=dtype,offset=offset,shape=dims)
def manifest_files():
    m=io.read(io.ROOT/'config/smallnorb_reference_manifest.json')
    return {a['name']:a for a in m['dataset_files']}

def prepare_raw(paths):
    cache=paths['cache']/'smallnorb/raw';cache.mkdir(parents=True,exist_ok=True)
    # Reference manifest is keyed by basename (or list in older protocol).
    files=manifest_files();items=files.items() if isinstance(files,dict) else [(a['filename'],a) for a in files]
    output={}
    for name,rec in items:
        src=paths['smallnorb_raw']/name
        if not src.is_file():raise FileNotFoundError(str(src))
        if io.digest(src)!=rec['sha256']:raise ValueError(f'Raw SHA mismatch: {src}')
        dst=cache/name.removesuffix('.gz');side=dst.with_name(dst.name+'.json')
        if not dst.exists() or not side.exists() or io.read(side).get('source_sha')!=rec['sha256']:
            tmp=dst.with_name(dst.name+'.partial')
            with gzip.open(src,'rb') as f,open(tmp,'wb') as g:
                for block in iter(lambda:f.read(4<<20),b''):g.write(block)
            header(tmp);os.replace(tmp,dst);io.write(side,{'source_sha':rec['sha256'],'uncompressed_sha':io.digest(dst)})
        elif io.digest(dst)!=io.read(side)['uncompressed_sha']:raise ValueError('Uncompressed cache altered')
        header(dst);output[name]=dst
    return output

def extract(paths,device='auto',batch=None):
    import torch,torchvision
    from torchvision.models import resnet18,ResNet18_Weights
    from PIL import Image
    raw=prepare_raw(paths);weights=paths['resnet18_weights']
    if not weights.exists():
        raise FileNotFoundError(f'Place official ResNet18 weight at {weights}. Download on your computer: https://download.pytorch.org/models/resnet18-f37072fd.pth')
    if io.digest(weights)!=WEIGHT_SHA:raise ValueError('ResNet18 weight SHA mismatch')
    dev=('cuda' if torch.cuda.is_available() else 'cpu') if device=='auto' else device
    if dev.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('Requested CUDA unavailable')
    rr=resources();torch.set_num_threads(max(1,min(4,int(rr['effective_cpus']))));torch.manual_seed(20261104)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    if hasattr(torch.backends,'cuda'):torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model=resnet18(weights=None);model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True));model.fc=torch.nn.Identity();model.to(dev).eval()
    transform=ResNet18_Weights.IMAGENET1K_V1.transforms();bs=batch or (rr['feature_batch_default'] if dev.startswith('cuda') else 4)
    out=paths['cache']/'smallnorb/features';out.mkdir(parents=True,exist_ok=True)
    spec={'weights_sha':WEIGHT_SHA,'camera':0,'transform':str(transform),'dtype':'float32','dimension':512,
          'torch':torch.__version__,'torchvision':torchvision.__version__,'device_type':dev.split(':')[0],'device_name':torch.cuda.get_device_name(0) if dev.startswith('cuda') else 'CPU','cuda_runtime':torch.version.cuda,
          'batch_size':bs,'deterministic':True,'tf32':False,'raw':{k:io.digest(v) for k,v in raw.items()}}
    # Same locked extraction settings required on resume. Completed cache can be used on CPU/GPU heads alike.
    io.lock_spec(out/'feature_lock.json',spec)
    for split,tag in [('training','5x46789x9x18x6x2x96x96-training'),('testing','5x01235x9x18x6x2x96x96-testing')]:
        final=out/(split+'.npy');side=out/(split+'.json');n=24300
        if final.exists() and side.exists():
            if io.digest(final)!=io.read(side)['sha256']:raise ValueError('Feature checksum mismatch')
            print(f'[FEATURE READY] {split}',flush=True);continue
        dat=header(raw[f'smallnorb-{tag}-dat.mat.gz']);cat=np.asarray(header(raw[f'smallnorb-{tag}-cat.mat.gz']));meta=np.asarray(header(raw[f'smallnorb-{tag}-info.mat.gz']))
        if dat.shape!=(n,2,96,96) or meta.shape!=(n,4):raise ValueError('Official NORB dimensions differ')
        part=out/(split+'.partial.npy');progress=out/(split+'.progress.json')
        start=io.read(progress)['rows'] if progress.exists() and part.exists() else 0
        dest=np.lib.format.open_memmap(part,mode='r+' if start else 'w+',dtype=np.float32,shape=(n,512))
        for j in range(start,n,bs):
            stop=min(n,j+bs);xs=torch.stack([transform(Image.fromarray(np.asarray(dat[i,0])).convert('RGB')) for i in range(j,stop)])
            with torch.inference_mode():v=model(xs.to(dev)).float().cpu().numpy()
            if not np.isfinite(v).all():raise ValueError('Nonfinite encoded features')
            dest[j:stop]=v;dest.flush();io.write(progress,{'rows':stop,'total':n,'spec':io.fingerprint(spec)})
            if j%(bs*40)==0:print(f'[FEATURE] {split} {stop}/{n} device={dev} batch={bs}',flush=True)
        dest.flush();del dest;os.replace(part,final)
        io.npz(out/(split+'_meta.npz'),category=cat,info=meta)
        io.write(side,{'sha256':io.digest(final),'rows':n,'feature_spec':io.fingerprint(spec)})
    io.write(out/'manifest.json',{'spec':spec,'files':{s:io.digest(out/(s+'.npy')) for s in ['training','testing']},
        'metadata':{s:io.digest(out/(s+'_meta.npz')) for s in ['training','testing']}})
    return out
