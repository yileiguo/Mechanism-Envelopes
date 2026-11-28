from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from . import util

def style():
    # Exact rcParams from the user's TCSDRO_Paper_Figures/plot_results.py.
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','DejaVu Serif'],
      'mathtext.fontset':'stix','font.size':9,'axes.labelsize':9,'axes.titlesize':10,
      'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,
      'axes.linewidth':.7,'xtick.labelsize':8,'ytick.labelsize':8,'xtick.major.size':3,'ytick.major.size':3,
      'legend.fontsize':7,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})

def axes_style(ax):ax.grid(axis='y',color='#E5E9EE',linewidth=.6);ax.set_axisbelow(True)

def save(fig,out,name,caption):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for ext in ['pdf','svg','png']:fig.savefig(out/(name+'.'+ext),dpi=300,bbox_inches='tight',pad_inches=.05)
    (out/(name+'_caption.txt')).write_text(caption,encoding='utf-8');plt.close(fig)

