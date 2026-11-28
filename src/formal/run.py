#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,sys,time
from pathlib import Path
from mdlab.resources import configure
configure()
from mdlab import io

def main():
    p=argparse.ArgumentParser(description='Mechanism-envelope formal experiments, 4090/CPU auto execution')
    p.add_argument('--paths',type=Path,default=io.ROOT/'config/paths.json')
    sub=p.add_subparsers(dest='command',required=True)
    d=sub.add_parser('doctor',help='Inspect server and data without training');d.add_argument('--full-integrity',action='store_true')
    f=sub.add_parser('features',help='Frozen ResNet18 inference on SmallNORB');f.add_argument('--device',default='auto',choices=['auto','cpu','cuda']);f.add_argument('--batch',type=int)
    a=sub.add_parser('run',help='Run full scientific budgets, or clearly labeled smoke profile');a.add_argument('--stages',nargs='+',default=['mpi3d','smallnorb','gaussian','modern'],choices=['mpi3d','smallnorb','gaussian','modern']);a.add_argument('--profile',default='formal',choices=['formal','smoke']);a.add_argument('--device',default='auto',choices=['auto','cpu','cuda']);a.add_argument('--batch',type=int);a.add_argument('--max-cases',type=int);a.add_argument('--modern-iterations',type=int)
    for name in ['status','report','export']:
        z=sub.add_parser(name);z.add_argument('--profile',default='formal',choices=['formal','smoke'])
    z=sub.add_parser('official-demo',help='Author linear regression smoke with original generator');z.add_argument('--iterations',type=int,default=3)
    args=p.parse_args();paths=io.paths(args.paths)
    if args.command=='doctor':
        from mdlab.doctor import doctor
        r=doctor(paths,args.full_integrity);io.write(io.ROOT/'preflight.json',r);print(json.dumps(io.clean(r),ensure_ascii=False,indent=2));return
    if args.command=='features':
        from mdlab.norb import extract
        with io.Lock(paths['cache']/'.feature.lock'):extract(paths,args.device,args.batch)
        return
    if args.command=='official-demo':
        from mdlab.lossaware import demo
        print(io.clean(demo(paths['runs']/'official_demo',args.iterations)));return
    if args.command=='run':
        from mdlab.runner import run_stage
        if 'smallnorb' in args.stages:
            ready=paths['cache']/'smallnorb/features/manifest.json'
            if not ready.exists():
                from mdlab.norb import extract
                with io.Lock(paths['cache']/'.feature.lock'):extract(paths,args.device,args.batch)
        for stage in args.stages:run_stage(paths,stage,args.profile,args.modern_iterations,args.max_cases)
        from mdlab.report import report
        print(json.dumps(report(paths,args.profile),indent=2));return
    if args.command=='status':
        from mdlab.runner import expected,key
        out=paths['runs']/args.profile
        for stage in ['mpi3d','smallnorb','gaussian','modern']:
            cases=expected(stage,args.profile!='formal');done=sum((out/'cases'/key(c)/'done.json').exists() for c in cases)
            print(f'{stage}: {done}/{len(cases)}')
        failures=list((out/'cases').glob('*/failure.json'));print('failed cases:',len(failures))
        for q in failures[:10]:print(q)
        return
    from mdlab.report import report,export
    if args.command=='report':print(json.dumps(report(paths,args.profile),indent=2))
    if args.command=='export':report(paths,args.profile);export(paths,args.profile)
if __name__=='__main__':main()
