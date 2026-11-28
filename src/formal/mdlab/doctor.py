import importlib,shutil
from pathlib import Path
from . import io
from .resources import resources

def doctor(paths,full=False):
    r={'kind':'PREFLIGHT_NOT_EXPERIMENT_RESULTS','resources':resources(),'versions':io.versions(),'paths':{k:str(v) for k,v in paths.items()},'checks':{}}
    ch=r['checks'];ch['smallnorb_raw_exists']=paths['smallnorb_raw'].is_dir();ch['resnet18_weights_exists']=paths['resnet18_weights'].is_file()
    from .norb import manifest_files,WEIGHT_SHA
    if ch['resnet18_weights_exists']:ch['resnet18_weight_hash_correct']=io.digest(paths['resnet18_weights'])==WEIGHT_SHA
    files=[]
    for name,rec in manifest_files().items():
        p=paths['smallnorb_raw']/name;a=dict(name=name,exists=p.is_file(),size_ok=p.is_file() and p.stat().st_size==rec['size_bytes'])
        if full and p.is_file():a['sha_ok']=io.digest(p)==rec['sha256']
        files.append(a)
    r['smallnorb_files']=files
    base=paths['mpi3d_root'];ch['mpi3d_cache_paths_exist']=all((base/p).exists() for p in ['outputs/mpi3d_plan/plan.json','outputs/mpi3d_features_vit_b16/manifest.json','outputs/mpi3d_vit_b16/projection.npz'])
    if full and ch['mpi3d_cache_paths_exist']:
        try:
            from .data import RealData
            data=RealData(paths,'mpi3d',0);ch['mpi3d_full_validation']=True;r['mpi3d_reference_dimension']=len(data.b)
        except Exception as e:ch['mpi3d_full_validation']=False;r['mpi3d_validation_error']=str(e)
    try:
        import torch,torchvision
        r['gpu']={'cuda_available':torch.cuda.is_available(),'cuda_runtime':torch.version.cuda,'torchvision':torchvision.__version__}
        if torch.cuda.is_available():
            r['gpu'].update(name=torch.cuda.get_device_name(0),total_memory_bytes=torch.cuda.get_device_properties(0).total_memory)
        ch['torch_torchvision_import']=True
    except Exception as e:ch['torch_torchvision_import']=False;r['gpu']={'error':str(e)}
    try:
        import cvxpy as cp
        ch['CLARABEL_available']='CLARABEL' in cp.installed_solvers()
    except Exception as e:ch['CLARABEL_available']=False;r['cvxpy_error']=str(e)
    try:import ot;ch['POT_available']=True
    except ImportError:ch['POT_available']=False
    r['disk_free_bytes']=shutil.disk_usage(io.ROOT).free
    r['ready_for_full_pipeline']=all(ch.values()) and all(a.get('sha_ok',a['size_ok']) for a in files)
    r['weight_download_url']='https://download.pytorch.org/models/resnet18-f37072fd.pth'
    r['important']='GPU is used only for frozen feature extraction. CVXPY/CLARABEL heads run on CPU; cgroup limits apply.'
    return r
