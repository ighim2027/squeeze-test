"""Reproduce the dot-and-interval plot from the project simulations.

Requires Python 3, numpy, matplotlib and Arial (regular and bold).
Run with no arguments to use the original full-precision summaries.
Optional: python Error_Reduction.py --trials path/to/model/trials.csv --out .
Use --fonts path/to/ttfs if Arial has not been installed system-wide.
"""
import argparse
import csv
import math
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

# Each value is the reduction in percent, calculated within a virtual experiment
# before taking quartiles. Data order: 25th percentile, median, 75th percentile.
STATS = {
    'full': (29.82678848672468, 37.43682610693974, 43.81421769881184),
    'shared': (21.548334563181477, 26.45464487895744, 31.241496731740966),
    'shared_half': (10.587737538177747, 14.086686687925205, 17.815213723257752),
    'shared_gel2x': (10.75026668161736, 14.567023411304397, 18.529768486517987),
    'shared_2x': (3.8763000048486234, 6.819856605653479, 10.103988469636255),
    'shared_zero': (-0.9759615149738887, -0.117646117188408, 0.455583722120409),
}
LABELS = ('Full pressure range', 'Shared pressures', 'Pressure signal halved',
          'Gel variation doubled', 'All noise doubled', 'No pressure signal')
EXPECTED = (37.4, 26.5, 14.1, 14.6, 6.8, -0.1)

def recompute(path):
    by_design={key:{} for key in STATS}
    with open(path,encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            key=row['design']
            seed=int(row['seed'])
            if seed in by_design[key]:
                raise ValueError('Duplicate seed in '+key)
            best=min(float(row['score_force']),float(row['score_fluid']))
            gain=1-float(row['score_both'])/best
            if not math.isclose(gain,float(row['gain']),abs_tol=1e-12):
                raise ValueError('Stored reduction differs from recomputed value')
            by_design[key][seed]=100*float(row['gain'])
    stats={}
    for key,data in by_design.items():
        if set(data)!=set(range(2000)):
            raise ValueError('Expected seeds 0 to 1999 in '+key)
        stats[key]=np.percentile(list(data.values()),[25,50,75],method='linear')
        np.testing.assert_allclose(stats[key],STATS[key],rtol=0,atol=1e-10)
    return stats

def draw(stats,out,fonts):
    if fonts:
        for f in fonts.rglob('*'):
            if f.suffix.lower() in ('.ttf','.otf'):
                fm.fontManager.addfont(str(f))
    for w in ['normal','bold']:
        font=fm.get_font(fm.findfont(fm.FontProperties(family='Arial',weight=w),
                                    fallback_to_default=False))
        if font.family_name!='Arial' or ('bold' in font.style_name.lower()) != (w=='bold'):
            raise RuntimeError('Please supply both Arial Regular and Arial Bold.')
    mpl.rcdefaults()
    mpl.rcParams.update({'font.family':'Arial','font.size':8,
        'axes.linewidth':.8,'axes.edgecolor':'black','axes.grid':False,
        'axes.spines.right':False,'axes.spines.top':False,
        'pdf.fonttype':42,'pdf.use14corefonts':False,'lines.solid_capstyle':'butt',
        'savefig.facecolor':'white','figure.facecolor':'white','axes.facecolor':'white'})
    width,height=468,172.8  # 6.5 by 2.4 inches in points
    left,right,top,bottom=125,421,17,133
    fig=plt.figure(figsize=(width/72,height/72),dpi=150)
    ax=fig.add_axes([left/width,1-bottom/height,(right-left)/width,(bottom-top)/height])
    ax.set_xlim(-5,50)
    ax.set_ylim(bottom,top)
    ax.set_xticks(list(range(0,51,10)))
    ax.set_yticks([])
    ax.tick_params(axis='x',direction='out',width=.8,length=3,pad=3,labelsize=8)
    ax.set_xlabel('Reduction in combined error vs. better single sensor (%)',
                  fontsize=8,labelpad=5)
    ax.axvline(0,color='#4F4F4F',lw=.52,zorder=1)
    ax.axvline(25,color='#777777',lw=.6,ls=(0,(3,2.5)),zorder=1)
    black='#000000'
    gray='#595959'
    def label(x,y,s,c=black,align='left',bold=False):
        return fig.text(x/width,1-y/height,s,va='center',ha=align,fontsize=8,
                        color=c,weight='bold' if bold else 'normal')
    label(left+30/55*(right-left),9,'Goal','#595959','center')
    label(444,9,'Median',black,'center',True)
    label(6,15,'Main tests',black,bold=True)
    label(6,64,'Shared-pressure stress tests',gray,bold=True)
    row_y=(29,43,78,92,106,120)
    for i,(key,text,y) in enumerate(zip(STATS,LABELS,row_y)):
        lo,med,hi=stats[key]
        assert lo<=med<=hi and round(float(med),1)==EXPECTED[i]
        color=black if i<2 else gray
        label(15,y,text,color)
        ax.plot([lo,hi],[y,y],color=color,lw=.85,solid_capstyle='butt',zorder=2)
        ax.plot([med],[y],marker='o',ms=4.5,markerfacecolor=color,markeredgewidth=0,
                linestyle='none',zorder=3)
        label(457,y,f'{med:.1f}%'.replace('-', '\N{MINUS SIGN}'),color,'right')
    out.mkdir(exist_ok=True,parents=True)
    for ext in ('pdf','png'):
        fig.savefig(out/('Error_Reduction.'+ext),dpi=600,bbox_inches=None)
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fonts',type=Path)
    p.add_argument('--trials',type=Path)
    p.add_argument('--out',type=Path,default=Path('.'))
    a=p.parse_args()
    stats=recompute(a.trials) if a.trials else STATS
    for label,(q1,m,q3) in zip(LABELS,stats.values()):
        print(f'{label}: {m:.1f} ({q1:.1f}, {q3:.1f})')
    draw(stats,a.out,a.fonts)
