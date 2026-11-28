from __future__ import annotations
import hashlib,importlib.metadata,json,os,sys
from pathlib import Path
APP=Path(__file__).resolve().parent
DEFAULT_PROJECT=Path(__file__).resolve().parents[1]/'formal'
def bind(project):
    project=Path(project).expanduser().resolve()
    if APP.is_relative_to(project):raise RuntimeError('请将归因工具包解压到原项目目录外。')
    if not (project/'mdlab/solvers.py').exists():raise FileNotFoundError('找不到原实验项目: '+str(project))
    if 'mdlab.io' in sys.modules and Path(sys.modules['mdlab.io'].ROOT).resolve()!=project:raise RuntimeError('One project per process')
    sys.path.insert(0,str(project))
    from mdlab.resources import configure
    configure()
    from mdlab import io
    paths=io.paths(project/'config/paths.json')
    formal=paths['runs']/'formal';lock=io.read(formal/'study_lock.json')
    if lock['code']!=io.code_hash():raise RuntimeError('原项目源码与正式实验版本锁不同，请保留已修复v1.1源码，不要删锁或覆盖原项目。')
    if lock['versions']!=io.versions():raise RuntimeError('当前依赖版本与正式实验记录不同。请使用原实验环境，不要重新升级依赖。')
    return io,paths,formal,lock

def app_hash(io):
    files=list(APP.glob('*.py'))+list((APP/'tests').glob('*.py'))+[APP/'contract.json']
    return io.fingerprint({str(p.relative_to(APP)):io.digest(p) for p in sorted(files)})
def plan():
    return [dict(dataset=ds,fold=f,seed=s,nd=n) for ds in ['mpi3d','smallnorb'] for f in range(3) for s in range(92000,92010) for n in [16,32,64,128]]
def key(c):return f"{c['dataset']}_f{c['fold']}_s{c['seed']}_n{c['nd']}"
def old_folder(formal,c,nc):return formal/'cases'/f"stage-{c['dataset']}_fold-{c['fold']}_seed-{c['seed']}_nc-{nc}_nd-{c['nd']}"
def verify_done(io,folder):
    r=io.read(folder/'done.json')
    if not r.get('paper_results'):raise RuntimeError('原输入不是正式实验: '+str(folder))
    for name,sha in r['files'].items():
        p=(folder/name).resolve()
        if not p.is_relative_to(folder.resolve()) or io.digest(p)!=sha:raise RuntimeError('原案例哈希不匹配: '+str(p))
    return r

def protocol_inputs(io,paths,formal,original_lock):
    inputs={str(formal/'study_lock.json'):io.digest(formal/'study_lock.json')};assets={};samples={}
    for ds in ['mpi3d','smallnorb']:
        for fold in range(3):
            p=formal/f'{ds}_fold{fold}_asset_lock.json';assets[ds,fold]=io.read(p);inputs[str(p)]=io.digest(p)
    for c in plan():
        records=[]
        for nc in [4,8]:
            folder=old_folder(formal,c,nc);verify_done(io,folder)
            for name in ['done.json','selection.json','selected.npz','test_losses.npz']:inputs[str(folder/name)]=io.digest(folder/name)
            r=io.read(folder/'selection.json');ctx=r['context'];asset=assets[c['dataset'],c['fold']]
            if ctx['reference_info_sha']!=io.fingerprint(asset):raise RuntimeError('Frozen reference fingerprint mismatch')
            records.append(ctx['sampling'])
        if records[0]['D']!=records[1]['D'] or records[0]['V']!=records[1]['V']:raise RuntimeError('D/V differ between original calibration budgets')
        if len(records[0]['D']['ids'])!=c['nd']:raise RuntimeError('Task budget mismatch')
        # Only D is forwarded. Neither C nor V is used to fit the new method.
        samples[key(c)]=records[0]['D']
    return {'source_code':original_lock['code'],'source_study_lock_sha256':io.digest(formal/'study_lock.json'),
            'source_case_and_reference_sha256':inputs,'attribution_code':app_hash(io),'versions':io.versions(),
            'contract':io.read(APP/'contract.json'),'paths':{k:str(v.resolve()) for k,v in paths.items()}},assets,samples

def counts(io,out):
    cases=plan();fit=0;done=0
    for c in cases:
        p=out/'heads'/key(c)
        if (p/'fit_done.json').exists():fit+=1
        if (p/'done.json').exists():done+=1
    return {'planned':240,'fitted':fit,'evaluated':done,'complete':done==240}
