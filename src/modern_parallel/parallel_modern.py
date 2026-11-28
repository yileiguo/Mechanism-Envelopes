#!/usr/bin/env python3
"""Run independent modern seeds in isolated processes without changing project source."""
from __future__ import annotations
import argparse,concurrent.futures,contextlib,datetime,json,multiprocessing,os,time,traceback
from pathlib import Path
from common import project_modules,resource_budget,verify_done
DEFAULT=Path(__file__).resolve().parents[1]/'formal'

def execute_case(project,profile,c,iterations):
    io,runner,paths=project_modules(project);out=paths['runs']/profile;folder=out/'cases'/runner.key(c);folder.mkdir(parents=True,exist_ok=True)
    # Parent owns the same study-wide lock as the original serial runner.
    if (folder/'done.json').exists():verify_done(io,folder);return {'case':c,'status':'reused'}
    start=time.monotonic()
    try:
        runner._case_gaussian(folder,c,out,iterations)
        io.write(folder/'execution_parallel.json',{'mode':'independent_seed_process','pid':os.getpid(),'wall_seconds':time.monotonic()-start,'blas_threads':1,'source_code':io.code_hash(),'scientific_settings_changed':False})
        files={str(p.relative_to(folder)):io.digest(p) for p in folder.rglob('*') if p.is_file() and p.name not in ['done.json','failure.json']}
        io.write(folder/'done.json',{'case':c,'files':files,'paper_results':profile=='formal'})
        if (folder/'failure.json').exists():(folder/'failure.json').unlink()
        return {'case':c,'status':'done','wall_seconds':time.monotonic()-start}
    except Exception as e:
        io.write(folder/'failure.json',{'case':c,'error':str(e),'traceback':traceback.format_exc(),'execution_mode':'independent_seed_process'})
        raise

def study_spec(io,runner,paths,profile,iterations):
    return dict(protocol=io.fingerprint(runner.PROTOCOL),code=io.code_hash(),versions=io.versions(),profile=profile,paper_results=profile=='formal',paths={k:str(v.resolve()) for k,v in paths.items()},modern_iterations=iterations)

def run(project=DEFAULT,profile='formal',workers='auto',dry_run=False,export=True,case_limit=None):
    io,runner,paths=project_modules(project);out=paths['runs']/profile;budget=resource_budget();cap=budget['safe_worker_ceiling']
    requested=cap if str(workers)=='auto' else int(workers)
    if requested<1 or requested>cap:raise ValueError(f'Workers must be 1..{cap} under the current conservative resource budget; got {requested}.')
    print('[RESOURCES]',json.dumps(budget),flush=True)
    cases=runner.expected('modern',profile!='formal');done=[];pending=[]
    for c in cases:
        folder=out/'cases'/runner.key(c)
        if (folder/'done.json').exists():verify_done(io,folder);done.append(c)
        else:pending.append(c)
    print(f'[PLAN] completed={len(done)}/{len(cases)}, pending={len(pending)}, workers={requested}',flush=True)
    if dry_run:return {'completed':len(done),'pending':len(pending),'workers':requested,'resource_budget':budget}
    if requested==1:print('[ONE WORKER] Current quota permits one worker; no parallel speedup is expected.',flush=True)
    iterations=1000000 if profile=='formal' else 3
    scheduled=pending[:case_limit] if case_limit else pending
    # This lock prevents simultaneous serial/parallel writes. No running process is killed automatically.
    with io.Lock(out/'.running.lock'):
        io.lock_spec(out/'study_lock.json',study_spec(io,runner,paths,profile,iterations))
        io.write(out/'modern_plan.json',{'cases':cases,'count':len(cases)})
        stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ');log=out/'parallel_execution'/('modern_'+stamp+'.json')
        stage_start=time.monotonic()
        meta={'mode':'independent_case_parallel','workers':requested,'budget':budget,'initial_completed':done,'scheduled':scheduled,'results':[],
              'source_code':io.code_hash(),'same_original_fitting_function':True,'iteration_cap':iterations,'all_original_stopping_rules_preserved':True,'started_utc':stamp}
        io.write(log,meta)
        executor=concurrent.futures.ProcessPoolExecutor(max_workers=requested,mp_context=multiprocessing.get_context('spawn'))
        try:
            futures={executor.submit(execute_case,str(Path(project).resolve()),profile,c,iterations):c for c in scheduled}
            completed=len(done)
            for f in concurrent.futures.as_completed(futures):
                c=futures[f]
                try:r=f.result()
                except Exception as e:
                    for other in futures:other.cancel()
                    meta['failure']={'case':c,'error':str(e)};io.write(log,meta)
                    print('[FAILED]',runner.key(c),str(e),flush=True);raise
                meta['results'].append(r);io.write(log,meta);completed+=1
                print(f'[DONE] modern {completed}/{len(cases)} {runner.key(c)} parallel={requested}',flush=True)
        except KeyboardInterrupt:
            for f in futures:f.cancel()
            meta['interrupted']=True;io.write(log,meta);print('[INTERRUPTED] Completed case outputs are preserved; unfinished cases restart on the next run.',flush=True);raise
        finally:executor.shutdown(wait=True,cancel_futures=True)
        n=sum((out/'cases'/runner.key(c)/'done.json').exists() for c in cases)
        io.write(out/'modern_status.json',{'planned':len(cases),'completed':n,'requested_this_call':len(scheduled)})
        meta['completed_after']=n;meta['stage_wall_seconds']=time.monotonic()-stage_start;io.write(log,meta)
    if export:
        from mdlab.report import report,export as export_results
        print(json.dumps(report(paths,profile),indent=2));export_results(paths,profile)
    return {'completed':n,'planned':len(cases),'workers':requested}
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,default=DEFAULT);p.add_argument('--profile',choices=['formal','smoke'],default='formal');p.add_argument('--workers',default='auto');p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    try:run(a.project,a.profile,a.workers,a.dry_run)
    except BlockingIOError:raise SystemExit('A study process is still running. Keep one execution process: stop the serial run before starting the parallel runner.')
    except RuntimeError as e:
        if 'Another process owns' in str(e):raise SystemExit('原串行进程仍在运行。请先结束原进程，再启动并行；已完成案例会保留。')
        raise
