#!/usr/bin/env python3
"""Independent extension; never installs, modifies or reruns the original experiments."""
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[name]='1'
import argparse,json
from pathlib import Path
from common import DEFAULT_PROJECT,bind,counts
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['doctor','run','status','report','export'])
    p.add_argument('--project',type=Path,default=DEFAULT_PROJECT);p.add_argument('--max-heads',type=int,help='Fit-only pilot; no T evaluation until all 240 weights exist')
    a=p.parse_args()
    if a.max_heads is not None and (a.command!='run' or a.max_heads<1):p.error('--max-heads must be positive and is only for run')
    io,paths,formal,lock=bind(a.project);out=paths['runs']/'attribution_limit_v1'
    if a.command=='status':
        state=counts(io,out);state.update(output=str(out),formal_results_read_only=True)
        if (out/'last_failure.json').exists():state['last_failure']=io.read(out/'last_failure.json')
        print(json.dumps(state,ensure_ascii=False,indent=2));return
    if a.command=='doctor':
        from experiment import prepare
        # Doctor verifies inputs but does not create a run lock/spec or any predictors.
        from common import protocol_inputs
        from data_adapter import FrozenFeatureStore
        spec,assets,samples=protocol_inputs(io,paths,formal,lock);store=FrozenFeatureStore(io,paths,assets)
        print(json.dumps(dict(ready=True,unique_new_heads=240,original_real_cases=480,source_code=lock['code'],
            projected_dimension=len(assets['mpi3d',0]['b']),gpu_required=False,new_downloads=False,
            original_versions_preserved=True,source_feature_files_verified=len(store.inputs),output=str(out)),ensure_ascii=False,indent=2));return
    if a.command=='run':
        from experiment import run
        run(io,paths,formal,lock,out,a.max_heads)
    elif a.command=='report':
        from reporting import report
        report(io,out)
    else:
        from reporting import export_results
        export_results(io,out)
if __name__=='__main__':main()
