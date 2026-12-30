"""Paired checks of the squeeze-test estimator. Run from the repository with python proposal-results/checks.py 2000 4.
The secondary design fixes absolute pressure and stiffness independently.
The estimate always uses continuous candidate grids, never the four hidden labels.
"""
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from pathlib import Path
import os

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent/'model'
sys.path.insert(0,str(MODEL))
# The original module discovers saved JSON states relative to its working directory.
saved = Path.cwd()
try:
    os.chdir(MODEL)
    import experiment3d as original
finally:
    os.chdir(saved)


TRAIN = np.array([8, 8.8, 9.6, 10.4, 11.2, 12])
TEST = np.array([8.25, 9, 9.5, 10, 10.75, 11.75])
PRESSURES = np.array([0., 3., 6., 9.])
GE, GP = [x.ravel() for x in np.meshgrid(np.linspace(8,12,33),np.linspace(0,9,37))]
METHODS = {'force':[0], 'fluid':[1], 'both':[0,1], 'guess':[]}

def shared(seed, k=1., half=1., gelx=1.):
    rng = np.random.default_rng(seed)
    noise = {name:k*np.asarray(v) for name,v in original.N0.items()}
    group = np.repeat(np.arange(6),4)

    def observations(moduli):
        # The gel and mean placement offsets are shared across settings within a gel.
        e, p = moduli[group], np.tile(PRESSURES,6)
        y = original.truth(e,p/e)
        z = original.truth(e,p*0)[:,1]
        slope = half*(1+rng.normal(0,noise['signal'],6)[group])
        y[:,1] = z + (y[:,1]-z)*slope
        y += rng.normal(size=(6,2))[group]*noise['gel']*gelx*np.sqrt(2/3)
        y += rng.normal(size=(6,2))[group]*noise['place']/np.sqrt(3)
        y += rng.normal(size=y.shape)*noise['press']/np.sqrt(6)
        y += rng.normal(size=y.shape)*noise['setting']
        lab = e*np.exp(rng.normal(0,noise['lab'],6)[group])
        bottle = np.maximum(p+rng.normal(0,noise['bottle'],24),0)
        return y, lab, bottle

    train, e, p = observations(TRAIN)
    test, er, pr = observations(TEST)
    ll = []
    for j in range(2):
        m = original.FT(e,p/e,j)
        def fit(mask):
            return np.linalg.lstsq(m[mask],train[mask,j],rcond=None)[0]
        holdout = np.concatenate([train[group==g,j]-m[group==g]@fit(group!=g) for g in range(6)])
        scale = np.sqrt(np.mean(holdout**2))
        surface = original.FT(GE,GP/GE,j)@fit(slice(None))
        ll.append(-.5*((test[:,j,None]-surface)/scale)**2)
    result = {'P':{},'E':{}}
    for name,indices in METHODS.items():
        logw = sum((ll[i] for i in indices),np.zeros_like(ll[0]))
        w = np.exp(logw-logw.max(axis=1,keepdims=True))
        w /= w.sum(axis=1,keepdims=True)
        for field,grid,ref in [('P',GP,pr),('E',GE,er)]:
            result[field][name] = np.abs(w@grid-ref).mean()
    return result

def scores(res):
    p,e = res['P'],res['E']
    scores = {q:(p[q]/15+e[q]/8)/2 for q in METHODS}
    split = (p['fluid']/15+e['force']/8)/2
    gain = 1-scores['both']/min(scores['force'],scores['fluid'])
    if 'cut' in res:
        assert abs(gain-res['cut'])<1e-10
    return [gain,1-scores['both']/split,*[v[q] for v in [p,e,scores] for q in METHODS],split]

FIELDS = ['gain','gain_vs_split']+[a+'_'+q for a in ['P','E','score'] for q in METHODS]+['score_split']
TESTS = {'full':None, 'shared':{},'shared_2x':dict(k=2.), 'shared_half':dict(half=.5),
         'shared_zero':dict(half=0.),'shared_gel2x':dict(gelx=2.)}
def batch(args):
    name,start,end = args
    return name,start,[scores(original.run(i) if name=='full' else shared(i,**TESTS[name])) for i in range(start,end)]
if __name__=='__main__':
    count = int(sys.argv[1]) if len(sys.argv)>1 else 2000
    workers = int(sys.argv[2]) if len(sys.argv)>2 else 2
    assert len(original.RS)==20 and set(TRAIN).isdisjoint(TEST)
    jobs = [(n,a,min(a+100,count)) for n in TESTS for a in range(0,count,100)]
    data = {n:[] for n in TESTS}
    with open(HERE/'trials.csv','w',newline='') as f, ProcessPoolExecutor(workers) as pool:
        out=csv.writer(f)
        out.writerow(['design','seed',*FIELDS])
        for n,a,rows in pool.map(batch,jobs):
            data[n].extend(rows)
            out.writerows([[n,i,*row] for i,row in enumerate(rows,a)])
    summary={}
    for n,rows in data.items():
        a=np.array(rows)
        assert np.isfinite(a).all()
        d=summary[n]=dict(zip(FIELDS[2:],a.mean(axis=0)[2:]))
        d.update(runs=count,median_gain=np.median(a[:,0]),target_rate=np.mean(a[:,0]>=.25),
                 median_vs_split=np.median(a[:,1]),win_vs_split=np.mean(a[:,1]>0),
                 q25=np.quantile(a[:,0],.25),q75=np.quantile(a[:,0],.75))
        print(n,*(round(d[key],4) for key in ('median_gain','target_rate','median_vs_split','P_both','E_both')))
    with open(HERE/'checks.json','w') as f:
        json.dump(summary,f,indent=2)
