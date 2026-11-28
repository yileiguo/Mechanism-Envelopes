from __future__ import annotations
import csv,zipfile
from pathlib import Path
import numpy as np
from . import io
from .runner import expected,key
COLORS={'MECH_ENV':'#173F5F','TASK_GROUP_FIXED':'#BD5281','TASK_GROUP_L2_FIXED':'#D28E2B','ISO_KTRACE_ENV':'#6A9F58','ROT_ENV_MEAN':'#8B7CB6','TASK_W2_FREE':'#E66000','TASK_ANCHOR_FREE':'#2C7FB8','PAIRED_AUGMENT_FREE':'#757575','TASK_GROUP_L2_FREE':'#B13F75','LOSS_AWARE_DRO_OFFICIAL_ADAPTED':'#008B8B','REF_ERM':'#999999','TASK_ERM_FIXED':'#999944'}
LABELS={'MECH_ENV':'Mechanism envelope','TASK_GROUP_FIXED':'Group DRO','TASK_GROUP_L2_FIXED':'Group DRO + L2','ISO_KTRACE_ENV':'Isotropic envelope','ROT_ENV_MEAN':'Rotated envelopes','LOSS_AWARE_DRO_OFFICIAL_ADAPTED':'Loss-Aware DRO (adapted)'}
def csvwrite(p,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r));p.parent.mkdir(parents=True,exist_ok=True)
    with open(p,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def collect(out):
    rows=[];audit=[];fail=[]
    for p in sorted((out/'cases').glob('*/done.json')):
        rec=io.read(p)
        if not all(io.digest(p.parent/k)==v for k,v in rec['files'].items()):raise RuntimeError(f'Output hash changed: {p.parent}')
        rr=io.read(p.parent/'metrics.json');rows.extend(rr);sel=io.read(p.parent/'selection.json')
        for m in sel['models']:
            a={k:v for k,v in m['audit'].items() if v is None or isinstance(v,(str,bool,int,float))}
            audit.append(dict(**sel['case'],method=m['method'],**a))
    for p in (out/'cases').glob('*/failure.json'):fail.append(io.read(p))
    return rows,audit,fail

def bootstrap_real(out,dataset,fold=0,B=2000):
    store={};names=None;objects=None
    for seed in range(92000,92010):
        for nc in [4,8]:
            c=dict(stage=dataset,fold=fold,seed=seed,nc=nc,nd=64);p=out/'cases'/key(c)/'test_losses.npz'
            if not p.exists():return [],[]
            a=np.load(p,allow_pickle=False);nn=list(a['methods']);oo=a['objects']
            if names is None:names=nn;objects=oo
            if nn!=names or not np.array_equal(oo,objects):raise ValueError('Paired bootstrap method/object alignment differs')
            store[seed,nc]=a['loss']
    # losses[S,C,M,O,E]. Every replicate resamples same S/O for all methods and both budgets.
    losses=np.array([[store[s,c] for c in [4,8]] for s in range(92000,92010)])
    methods=[n for n in names if not n.startswith('ROT_ENV_')]+['ROT_ENV_MEAN']
    groups={n:[names.index(n)] for n in names if not n.startswith('ROT_ENV_')};groups['ROT_ENV_MEAN']=[i for i,n in enumerate(names) if n.startswith('ROT_ENV_')]
    def stat(v):
        # Average per-object MSE, max over environments per trained model, THEN average rotations.
        model=v.mean(axis=3).max(axis=-1).mean(axis=(0,1));return np.array([model[groups[n]].mean() for n in methods])
    point=stat(losses);samples=np.empty((B,len(methods)));r=io.rng(337119,1 if dataset=='mpi3d' else 2,fold)
    for b in range(B):
        si=r.integers(10,size=10);oi=r.integers(len(objects),size=len(objects));samples[b]=stat(losses[si][:,:,:,oi,:])
    scale=400 if dataset=='smallnorb' else 1;summary=[];contrasts=[];our=methods.index('MECH_ENV')
    for j,n in enumerate(methods):
        lo,hi=np.quantile(samples[:,j],[.025,.975]);summary.append(dict(dataset=dataset,fold=fold,method=n,metric='worst-light degree^2' if scale==400 else 'worst-environment MSE',mean=point[j]*scale,ci_low=lo*scale,ci_high=hi*scale,seeds=10,calibration_budgets=2,test_objects=len(objects),bootstrap_replicates=B))
        diff=samples[:,our]-samples[:,j];lo,hi=np.quantile(diff,[.025,.975]);contrasts.append(dict(dataset=dataset,fold=fold,reference='MECH_ENV',comparator=n,difference=(point[our]-point[j])*scale,ci_low=lo*scale,ci_high=hi*scale))
    return summary,contrasts

def plots(report,rows,summary):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','DejaVu Serif'],'mathtext.fontset':'stix','font.size':9,'axes.labelsize':9,'axes.titlesize':10,'axes.titleweight':'bold','axes.linewidth':.7,'xtick.labelsize':8,'ytick.labelsize':8,'xtick.major.size':3,'ytick.major.size':3,'legend.fontsize':7,'svg.fonttype':'none','savefig.facecolor':'white','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
    figs=report/'figures';figs.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout()
        for ext,kw in [('pdf',{}),('svg',{}),('png',{'dpi':300})]:fig.savefig(figs/(name+'.'+ext),bbox_inches='tight',**kw)
        plt.close(fig)
    for data in ['mpi3d','smallnorb']:
        rr=[r for r in rows if r['stage']==data and r.get('fold')==0];scale=400 if data=='smallnorb' else 1
        if not rr:continue
        fig,ax=plt.subplots(figsize=(5,3.4))
        for name in ['MECH_ENV','TASK_GROUP_FIXED','TASK_GROUP_L2_FIXED','ISO_KTRACE_ENV']:
            xx=[];yy=[]
            for nd in [16,32,64,128]:
                a=[r['test_worst_mse']*scale for r in rr if r['method']==name and r['nd']==nd]
                if a:xx.append(nd);yy.append(np.mean(a))
            if xx:ax.plot(xx,yy,'o-',ms=4,lw=1.7,color=COLORS[name],label=LABELS.get(name,name))
        ax.set_xlabel('Task blocks');ax.set_ylabel('Worst-light MSE (degree$^2$)' if scale==400 else 'Worst-environment MSE');ax.set_xticks([16,32,64,128]);ax.grid(alpha=.15);ax.legend(frameon=False,fontsize=8);save(fig,data+'_task_budget')
        sm=[r for r in summary if r['dataset']==data and r['fold']==0 and r['method'] in ['MECH_ENV','TASK_GROUP_FIXED','TASK_GROUP_L2_FIXED','ISO_KTRACE_ENV','ROT_ENV_MEAN']]
        if sm:
            fig,ax=plt.subplots(figsize=(6,3.4));x=np.arange(len(sm));v=np.array([r['mean'] for r in sm]);lo=np.array([r['ci_low'] for r in sm]);hi=np.array([r['ci_high'] for r in sm]);ax.bar(x,v,color=[COLORS[r['method']] for r in sm],width=.65)
            # Percentile intervals need not contain point estimate, so draw endpoints independently.
            ax.vlines(x,lo,hi,color='black',lw=1);ax.plot(x,lo,'_',color='black');ax.plot(x,hi,'_',color='black');ax.set_xticks(x,[LABELS.get(r['method'],r['method']) for r in sm],rotation=18,ha='right');ax.set_ylabel('Worst-light MSE (degree$^2$)' if scale==400 else 'Worst-environment MSE');save(fig,data+'_primary')
    rr=[r for r in rows if r['stage']=='gaussian' and r['method']=='MECH_ENV']
    if rr:
        spectra=sorted(set(r['spectrum'] for r in rr));fig,axes=plt.subplots(1,len(spectra),figsize=(4*len(spectra),3.1),squeeze=False);axs=axes.ravel()
        for ax,sp in zip(axs,spectra):
            for field,color,label in [('approximation_error','#8B7CB6','Approximation'),('estimation_excess','#D28E2B','Estimation'),('total_excess','#173F5F','Total')]:
                xx=[];yy=[]
                for n in [16,32,64,128]:
                    a=[r[field] for r in rr if r['spectrum']==sp and r['nd']==n]
                    if a:xx.append(n);yy.append(np.mean(a))
                if xx:ax.plot(xx,yy,'o-',color=color,label=label,lw=1.6,ms=4)
            ax.set_title(sp);ax.set_xlabel('Task blocks');ax.set_ylabel('Population excess MSE');ax.grid(alpha=.15)
        axs[0].legend(frameon=False,fontsize=8);save(fig,'gaussian_decomposition')

def report(paths,profile='formal'):
    out=paths['runs']/profile;rep=out/'report';rep.mkdir(parents=True,exist_ok=True);rows,audit,fail=collect(out)
    csvwrite(rep/'all_metrics.csv',rows);csvwrite(rep/'solver_checks.csv',audit)
    summary=[];differences=[]
    for d in ['mpi3d','smallnorb']:
        for f in range(3):
            sm,di=bootstrap_real(out,d,f);summary+=sm;differences+=di
    csvwrite(rep/'primary_and_stability.csv',summary);csvwrite(rep/'paired_comparisons.csv',differences)
    complete={s:{'planned':len(expected(s,profile!='formal')),'completed':sum((out/'cases'/key(c)/'done.json').exists() for c in expected(s,profile!='formal'))} for s in ['mpi3d','smallnorb','gaussian','modern']}
    state={'profile':profile,'paper_results':profile=='formal','counts':complete,'failed_cases':len(fail),'selected_rows':len(rows),
       'all_required_complete':all(v['planned']==v['completed'] for v in complete.values()) and not fail and (out/'E00/legacy_import.json').exists() and len(rows)==(8840 if profile=='formal' else 40),
       'expected_formal_selected_rows':8840,'bootstrap':'two-way paired seed + test object; rotations max before replicate averaging'}
    io.write(rep/'completion.json',state);plots(rep,rows,summary)
    text=['# 实验输出','',f"运行配置：{profile}；已完成模型结果行：{len(rows)}。",'', '完整性以 completion.json 为准；成功标志不要求任何方法获胜。','',
          'all_metrics.csv：每个案例的独立测试指标。primary_and_stability.csv：主划分与另外两组角色划分分别计算的区间。paired_comparisons.csv：机制方法减去比较方法的配对差。',
          'solver_checks.csv：有符号对偶间隙、可行性、显式恢复与曲率诊断。失败案例保留在原案例目录，不从报告中消失。',
          'SmallNORB 同时保存标准化 MSE 和 degree²；图表使用 degree²。旋转方法报告五个模型各自最坏环境风险的平均。',
          'figures/：PDF、SVG、300 dpi PNG。all_metrics.csv 是预算曲线的数据源；primary_and_stability.csv 是区间图的数据源。',
          '', 'E05 的近似误差使用同一有限环境集合上的总体 QCQP；不使用连续球替代。E06 适配细节见各案例 official/adaptation.json。']
    (rep/'RESULTS.md').write_text('\n'.join(text));return state

def export(paths,profile='formal'):
    out=paths['runs']/profile;target=paths['runs']/(profile+'_RESULTS.zip')
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.rglob('*'):
            if p.is_file() and p.name!='.running.lock':z.write(p,str(p.relative_to(out.parent)))
    print('[RESULT ZIP]',target,flush=True);return target
