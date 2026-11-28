"""Rebuild sensitivity tables from frozen result CSVs; no training."""
from pathlib import Path
import argparse
import csv
r=Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=r / "generated/tables")
output = parser.parse_args().output
output.mkdir(parents=True, exist_ok=True)
dst = r / "results/archive/sensitivity"
rows=list(csv.DictReader((dst/'report/sensitivity_summary.csv').open()))
configs=['gamma9_xi1','gamma2_xi1','gamma_adaptive_xi1','gamma9_xi0p5','gamma9_xi2']
labels=[r'$9,\xi$ (original)',r'$2,\xi$',r'$\gamma_{\mathrm{ad}},\xi$',r'$9,\xi/2$',r'$9,2\xi$']
lookup={(x['dataset'],x['nc'],x['configuration']):x for x in rows}
t=[r'\begin{table}[t]',r'\centering\small\setlength{\tabcolsep}{7pt}',r'\begin{tabular}{@{}lrr@{}}\toprule',r'Configuration $(\gamma,\text{radius})$ & MPI3D & SmallNORB\\\midrule']
for conf,label in zip(configs,labels):
 a=float(lookup['mpi3d','both',conf]['worst_risk']);b=float(lookup['smallnorb','both',conf]['worst_risk'])
 t.append(f'{label} & {a:.6f} & {b:.3f}'+r'\\')
a=float(lookup['mpi3d','both','reference_limit']['worst_risk']);b=float(lookup['smallnorb','both','reference_limit']['worst_risk'])
t.extend([r'\midrule',f'Reference-only limit & {a:.6f} & {b:.3f}'+r'\\\bottomrule',r'\end{tabular}',r'\caption{Envelope sensitivity at split 0 and $n_D=64$, averaging ten seeds and $n_C\in\{4,8\}$. SmallNORB uses degree$^2$. The original configuration is retained for the primary comparison. The adaptive choice $\gamma_{\mathrm{ad}}$ is defined in Section~\ref{sec:sensitivity}. Paired differences appear in Appendix~\ref{app:sensitivity-results}.}',r'\label{tab:sensitivity-main}',r'\end{table}'])
(output/'sensitivity.tex').write_text('\n'.join(t)+'\n')
t=[]
for ds,title,digits in [('mpi3d','MPI3D',6),('smallnorb','SmallNORB',3)]:
 t.extend([r'\begin{table}[htbp]',r'\centering\footnotesize\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{@{}lrr@{}}\toprule',r'Configuration & Difference from original & Difference from reference-only limit\\',r'& Estimate [95\% interval] & Estimate [95\% interval]\\\midrule'])
 for conf,label in zip(configs,labels):
  x=lookup[ds,'both',conf]
  cells=[]
  for pref,lo,hi in [('delta_vs_gamma9','delta9_ci_low','delta9_ci_high'),('delta_vs_reference_limit','delta_limit_ci_low','delta_limit_ci_high')]:
   if conf=='gamma9_xi1' and pref=='delta_vs_gamma9':cells.append('0 [0, 0]')
   else:cells.append(f"{float(x[pref]):.{digits}f} [{float(x[lo]):.{digits}f}, {float(x[hi]):.{digits}f}]")
  t.append(label+' & '+' & '.join(cells)+r'\\')
 t.extend([r'\bottomrule\end{tabular}',rf'\caption{{Paired sensitivity differences for {title}, split 0 and $n_D=64$. Negative differences favor the current configuration. Intervals resample sampling seeds and held-out objects and are pointwise.}}',r'\end{table}'])
(output/'sensitivity_intervals.tex').write_text('\n'.join(t)+'\n')
