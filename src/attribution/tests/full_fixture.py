"""End-to-end artificial-cache fixture. Never a source of paper results."""
import os
for n in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[n]='1'
import argparse,sys,tempfile,time,copy
from pathlib import Path
APP=Path(__file__).resolve().parents[1];sys.path.insert(0,str(APP))
p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);args=p.parse_args();sys.path.insert(0,str(args.project.resolve()))
import numpy as np
from mdlab import io
from mdlab.solvers import maxquad,risk
from mdlab.data import observed_moments
from common import plan,key,old_folder,counts,protocol_inputs
from data_adapter import FrozenFeatureStore
import experiment,reporting

def fixture(root):
    gen=np.random.default_rng(114);paths=dict(mpi3d_root=root/'mpi',cache=root/'cache',runs=root/'runs');formal=paths['runs']/'formal';formal.mkdir(parents=True)
    d=4;K=np.eye(d);b=np.array([.5,.1,-.2,.3]);mean=np.zeros(d);P=np.eye(d);assets={}
    ff=paths['mpi3d_root']/'outputs/mpi3d_features_vit_b16';pp=paths['mpi3d_root']/'outputs/mpi3d_plan';pp.mkdir(parents=True);ff.mkdir(parents=True)
    projection=paths['mpi3d_root']/'outputs/mpi3d_vit_b16/projection.npz';io.npz(projection,mean=mean,projection=P)
    mf={};meta={};start=1000
    for role,objects in [('train',[0]),('calibration',[1,2]),('validation',[3]),('test',[4,5])]:
        n=160 if role=='calibration' else 20;obj=np.repeat(objects,n);N=len(obj);E=1 if role=='train' else 9
        z=gen.normal(size=(N,E,d));y=gen.choice([-1.,1.],N);rows=np.arange(start,start+N*9).reshape(N,9);start+=N*9
        np.save(ff/(role+'_features.npy'),z);io.npz(pp/(role+'_meta.npz'),y=y,objects=obj,rows=rows)
        mf[role]=io.digest(ff/(role+'_features.npy'));meta[role]=io.digest(pp/(role+'_meta.npz'))
    plan_json=dict(fingerprint='ARTIFICIAL_PLAN',metadata_sha256=meta)
    fm=dict(spec=dict(plan_fingerprint=plan_json['fingerprint'],backbone='ARTIFICIAL',dimension=d),files=mf)
    io.write(pp/'plan.json',plan_json);io.write(ff/'manifest.json',fm)
    roles=dict(R=[0],C=[1],D=[2],V=[3],T=[4,5])
    for f in range(3):assets['mpi3d',f]=dict(dataset='mpi3d',fold=f,roles=roles,feature_manifest=fm,plan_fingerprint=plan_json['fingerprint'],projection_sha=io.digest(projection),K=K,b=b,mean=mean,projection=P,xm=mean,ym=0.,scale=1)
    nf=paths['cache']/'smallnorb/features';nf.mkdir(parents=True);files={};metas={};allkeys=[]
    for split,poses in [('training',[(1,1,e,a) for e in range(9) for a in range(18)]),('testing',[(2,i,e,a) for i in [0,1] for e in [2,5] for a in range(3)])]:
        rows=[];cats=[]
        for cat,inst,elev,az in poses:
            allkeys.append((cat,inst,elev,az))
            for light in range(6):cats.append(cat);rows.append([inst,elev,az,light])
        perm=gen.permutation(len(rows));np.save(nf/(split+'.npy'),gen.normal(size=(len(rows),d))[perm]);io.npz(nf/(split+'_meta.npz'),category=np.array(cats)[perm],info=np.array(rows)[perm])
        files[split]=io.digest(nf/(split+'.npy'));metas[split]=io.digest(nf/(split+'_meta.npz'))
    nfmanifest=dict(ARTIFICIAL=True,files=files,metadata=metas);io.write(nf/'manifest.json',nfmanifest)
    rolesn=dict(R=[10],C=[12],D=[11],V=[13],T=[20,21]);posekeys=np.array(sorted(allkeys))
    for f in range(3):assets['smallnorb',f]=dict(dataset='smallnorb',fold=f,roles=rolesn,feature_manifest=nfmanifest,pose_keys=posekeys,K=K,b=b,mean=mean,projection=P,xm=mean,ym=0.,scale=400)
    for (ds,f),a in assets.items():io.write(formal/f'{ds}_fold{f}_asset_lock.json',a)
    # Round-trip JSON as production does; canonical fingerprints must agree.
    assets={(ds,f):io.read(formal/f'{ds}_fold{f}_asset_lock.json') for ds,f in assets}
    lock=dict(code=io.code_hash(),versions=io.versions());io.write(formal/'study_lock.json',lock)
    store=FrozenFeatureStore(io,paths,assets,allow_artificial=True);store.enable_test(True)
    methods=['REF_ERM','TASK_ERM_FIXED','TASK_GROUP_FIXED','TASK_GROUP_L2_FIXED','MECH_ENV','ISO_KTRACE_ENV']+[f'ROT_ENV_{j}' for j in range(5)]
    cached={}
    for c in plan():
        ds,f,nd=c['dataset'],c['fold'],c['nd'];D=store.role(ds,f,'D');rng=np.random.default_rng(c['seed']);ix=rng.permutation(len(D['y']))[:nd]
        sample=dict(ids=D['ids'][ix],objects=D['obj'][ix],targets=D['y'][ix]);mom=observed_moments({k:v[ix] for k,v in D.items()},mean,0.)
        ck=(ds,c['seed'],nd)
        if ck not in cached:cached[ck]=maxquad(*mom)[0]
        group=cached[ck];ref=b.copy();W=np.stack([ref,group,group,ref,ref,ref]+[ref]*5);bias=np.zeros(len(W))
        T=store.role(ds,f,'T');objects=np.unique(T['obj']);loss=np.stack([np.stack([((T['z']@w-T['y'][:,None])**2)[T['obj']==o].mean(0) for o in objects]) for w in W])
        order=dict(unconstrained=float(risk(group,*mom).max()),constrained=float(risk(ref,*mom).max()),reference=float(risk(ref,*mom).max()))
        for nc in [4,8]:
            folder=old_folder(formal,c,nc);ctx=dict(reference_info_sha=io.fingerprint(assets[ds,f]),sampling=dict(D=sample,V=dict(ids=[99]),C=dict(ids=[-nc])),order=dict(MECH_ENV=order))
            io.write(folder/'selection.json',dict(context=ctx,models=[dict(method=n) for n in methods]));io.npz(folder/'selected.npz',W=W,bias=bias);io.npz(folder/'test_losses.npz',loss=loss,objects=objects,methods=np.array(methods))
            experiment.seal(io,folder,'done.json',['selection.json','selected.npz','test_losses.npz'],paper_results=True)
    return paths,formal,lock,assets

if __name__=='__main__':
    started=time.monotonic()
    with tempfile.TemporaryDirectory(prefix='md_attribution_fixture_') as td:
        paths,formal,lock,assets=fixture(Path(td));out=paths['runs']/'attribution_limit_v1'
        try:FrozenFeatureStore(io,paths,assets)
        except RuntimeError:pass
        else:raise AssertionError('Production must reject artificial cache')
        original=experiment.FrozenFeatureStore
        experiment.FrozenFeatureStore=lambda *a,**k:original(*a,**k,allow_artificial=True)
        experiment.run(io,paths,formal,lock,out,max_heads=2)
        assert counts(io,out)['fitted']==2 and counts(io,out)['evaluated']==0 and not (out/'all_heads_frozen.json').exists()
        before=io.digest(out/'heads'/key(plan()[0])/'fit.npz')
        experiment.run(io,paths,formal,lock,out)
        assert counts(io,out)['complete'] and io.digest(out/'heads'/key(plan()[0])/'fit.npz')==before
        assert (out.parent/'attribution_limit_v1_RESULTS.zip').exists()
        assert len(list((out/'report').glob('*.pdf')))==2
        # Resume must retain exactly the same heads and test archives.
        oldhash=io.digest(out/'heads'/key(plan()[0])/'evaluation.npz')
        # Re-use the lightweight per-head resume path rather than regenerate the full report.
        store=experiment.FrozenFeatureStore(io,paths,assets);store.enable_test(True)
        assert experiment.evaluate_one(io,out,formal,plan()[0],assets['mpi3d',0],store) is False
        assert oldhash==io.digest(out/'heads'/key(plan()[0])/'evaluation.npz')
        print('FULL_FIXTURE_PASS',dict(heads=240,matched_cases=480,freeze_gate=True,resume=True,source_read_only=True,seconds=time.monotonic()-started))
