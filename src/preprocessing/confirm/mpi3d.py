"""MPI3D-real: bounded-memory paired data preparation, frozen features, CPU heads."""
from __future__ import annotations
import os
for _v in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(_v,'1')
import argparse,hashlib,json,struct,zipfile
from pathlib import Path
import numpy as np
from . import io

FACTORS=(6,6,2,3,3,40,40)

def open_images(path,cache=None,expected_shape=None):
    """Read .npy directly inside an uncompressed NPZ, otherwise stream to disk.

    Never np.load the complete 12.7 GB image array into RAM.
    """
    path=Path(path)
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
        if 'images.npy' not in names:raise ValueError('Expected images.npy in official MPI3D NPZ')
        item=z.getinfo('images.npy')
        if item.compress_type==zipfile.ZIP_STORED:
            with path.open('rb') as f:
                f.seek(item.header_offset);header=f.read(30)
                if header[:4]!=b'PK\x03\x04':raise ValueError('Invalid local ZIP header')
                nl,el=struct.unpack_from('<HH',header,26);f.seek(nl+el,1)
                magic=np.lib.format.read_magic(f)
                if magic==(1,0):shape,fortran,dtype=np.lib.format.read_array_header_1_0(f)
                elif magic==(2,0):shape,fortran,dtype=np.lib.format.read_array_header_2_0(f)
                else:raise ValueError(f'Unsupported NPY version {magic}')
                offset=f.tell()
                if fortran or dtype!=np.dtype('uint8'):raise ValueError('Expected C-order uint8 images')
                end=offset+int(np.prod(shape))*dtype.itemsize
                if end>item.header_offset+30+nl+el+item.file_size:raise ValueError('Truncated image member')
                a=np.memmap(path,mode='r',dtype=dtype,offset=offset,shape=shape)
        else:
            target=Path(cache or path.parent/'mpi3d_stream_cache')/'images.npy';target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists() or target.stat().st_size!=item.file_size:
                tmp=target.with_suffix('.partial.npy')
                with z.open(item) as src,tmp.open('wb') as dst:
                    while True:
                        chunk=src.read(8<<20)
                        if not chunk:break
                        dst.write(chunk)
                os.replace(tmp,target)
            a=np.load(target,mmap_mode='r',allow_pickle=False)
    if expected_shape is not None and tuple(a.shape)!=tuple(expected_shape):raise ValueError(f'Wrong image shape {a.shape}, expected {expected_shape}')
    return a

def prepare(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    images=open_images(args.data,out/'stream_cache',(int(np.prod(FACTORS)),64,64,3))
    # A color-shape family, including both sizes and every pose/light, has one role.
    rng=np.random.default_rng(20261104);fam=rng.permutation(36)
    role_families={'train':fam[:18],'calibration':fam[18:21],'validation':fam[21:24],'test':fam[24:]}
    plan={'dataset':'MPI3D-real','factor_order':['color','shape','size','camera','background','horizontal','vertical'],
          'factor_sizes':list(FACTORS),'seed':20261104,'poses_per_family_and_size':300,
          'label':'size mapped to -1,+1','nominal_environment':[0,0],
          'evaluation_cluster':'color-shape family, both sizes together',
          'environments':[[c,b] for c in range(3) for b in range(3)],
          'family_split':{k:v.tolist() for k,v in role_families.items()},
          'source_bytes':Path(args.data).stat().st_size,'array_shape':list(images.shape)}
    if args.sha256:plan['source_sha256']=io.digest(args.data)
    elif (out/'plan.json').exists():
        prior=io.read_json(out/'plan.json')
        if 'source_sha256' in prior:plan['source_sha256']=prior['source_sha256']
    fp=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    if (out/'plan.json').exists():
        old=io.read_json(out/'plan.json')
        if old['fingerprint']!=fp:raise ValueError('Preparation protocol changed, use another output folder')
    for role,families in role_families.items():
        rows=[];labels=[];objects=[]
        for family in families:
            col,shape=divmod(int(family),6)
            pos=np.random.default_rng(np.random.SeedSequence([20261104,int(family)])).choice(1600,300,replace=False)
            for size in range(2):
                for p in pos:
                    h,v=divmod(int(p),40)
                    rows.append([np.ravel_multi_index((col,shape,size,c,b,h,v),FACTORS) for c,b in plan['environments']])
                    labels.append(2*size-1);objects.append(int(family))
        np.savez_compressed(out/(role+'_meta.npz'),rows=np.array(rows,dtype=np.int64),y=np.array(labels,dtype=float),objects=np.array(objects))
    plan['fingerprint']=fp;plan['metadata_sha256']={r:io.digest(out/(r+'_meta.npz')) for r in role_families}
    io.atomic_json(out/'plan.json',plan)
    print('[PREPARED]',{r:len(v)*600 for r,v in role_families.items()},flush=True)


def extract(args):
    # Imports stay inside GPU command, so scientific verification requires no torch.
    import torch
    import torchvision
    from PIL import Image
    from torch.utils.data import DataLoader,Dataset
    from torchvision.models import resnet18,vit_b_16,ResNet18_Weights,ViT_B_16_Weights
    if not torch.cuda.is_available() and args.device.startswith('cuda'):raise RuntimeError('CUDA unavailable. Use the AutoDL PyTorch image or explicitly --device cpu')
    torch.set_num_threads(4)
    torch.manual_seed(20261104)
    if args.backbone=='resnet18':
        model=resnet18(weights=None);transform=ResNet18_Weights.IMAGENET1K_V1.transforms();dim=512
    else:
        model=vit_b_16(weights=None);transform=ViT_B_16_Weights.IMAGENET1K_V1.transforms();dim=768
    try:state=torch.load(args.weights,map_location='cpu',weights_only=True)
    except TypeError:state=torch.load(args.weights,map_location='cpu')
    model.load_state_dict(state,strict=True)
    if args.backbone=='resnet18':model.fc=torch.nn.Identity()
    else:model.heads=torch.nn.Identity()
    model=model.to(args.device).eval();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    pp=Path(args.plan);plan=io.read_json(pp/'plan.json')
    spec={'plan_fingerprint':plan['fingerprint'],'metadata_sha256':plan['metadata_sha256'],
          'backbone':args.backbone,'weights_sha256':io.digest(args.weights),'dimension':dim,
          'torch':torch.__version__,'torchvision':torchvision.__version__,
          'transforms':str(transform),'source_bytes':Path(args.data).stat().st_size}
    if spec['source_bytes']!=plan['source_bytes']:raise ValueError('Data file differs from prepared data')
    if 'source_sha256' in plan and io.digest(args.data)!=plan['source_sha256']:raise ValueError('Data checksum differs from prepared data')
    if (out/'feature_lock.json').exists():
        if io.read_json(out/'feature_lock.json')!=spec:raise ValueError('Feature protocol changed, use another output folder')
    else:io.atomic_json(out/'feature_lock.json',spec)
    class Rows(Dataset):
        def __init__(self,rows,start):self.rows=rows.reshape(-1);self.start=start;self.images=None
        def __len__(self):return len(self.rows)-self.start
        def __getitem__(self,i):
            if self.images is None:self.images=open_images(args.data,pp/'stream_cache')
            return transform(Image.fromarray(np.asarray(self.images[int(self.rows[self.start+i])])) )
    # Linux/AutoDL uses fork. workers=0 also works on every OS.
    files={};old_manifest=io.read_json(out/'manifest.json') if (out/'manifest.json').exists() else None
    for role in ['train','calibration','validation','test']:
        mp=pp/(role+'_meta.npz')
        if io.digest(mp)!=plan['metadata_sha256'][role]:raise ValueError('Metadata hash mismatch')
        meta=np.load(mp);rows=meta['rows'][:,:1] if role=='train' else meta['rows'];shape=(*rows.shape,dim)
        target=out/(role+'_features.npy');partial=out/(role+'_features.partial.npy');checkpoint=out/(role+'_progress.json')
        if target.exists():
            if np.load(target,mmap_mode='r').shape!=shape:raise ValueError('Wrong completed feature shape')
            files[role]=io.digest(target)
            if old_manifest and files[role]!=old_manifest['files'][role]:raise ValueError('Completed feature checksum mismatch')
            print('[EXTRACT EXISTS]',role,flush=True);continue
        start=0
        if partial.exists() and checkpoint.exists():
            start=int(io.read_json(checkpoint)['completed_images']);dest=np.lib.format.open_memmap(partial,mode='r+')
            if dest.shape!=shape:raise ValueError('Partial feature shape mismatch')
        else:dest=np.lib.format.open_memmap(partial,mode='w+',dtype=np.float32,shape=shape)
        flat=dest.reshape(-1,dim);loader=DataLoader(Rows(rows,start),batch_size=args.batch,shuffle=False,
            num_workers=args.workers,pin_memory=args.device.startswith('cuda'))
        for batch in loader:
            with torch.inference_mode():v=model(batch.to(args.device,non_blocking=True)).float().cpu().numpy()
            if not np.all(np.isfinite(v)):raise ValueError('Nonfinite extracted features')
            flat[start:start+len(v)]=v;start+=len(v);dest.flush()
            io.atomic_json(checkpoint,{'completed_images':start,'total_images':len(flat)})
            if start%(args.batch*20)<args.batch:print(f'[EXTRACT] {role} {start}/{len(flat)}',flush=True)
        dest.flush();del flat,dest;os.replace(partial,target);files[role]=io.digest(target)
        print('[EXTRACT COMPLETE]',role,flush=True)
    io.atomic_json(out/'manifest.json',{'spec':spec,'files':files})

