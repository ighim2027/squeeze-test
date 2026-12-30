"""Run in place. Export Table 1, Figure 4 values and the conductivity check."""
from pathlib import Path
import json
import csv
import numpy as np

here=Path(__file__).resolve().parent
results=json.loads((here/'checks.json').read_text())
def save(name,headers,rows):
    with (here/name).open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)

s=results['shared']
rows=[]
for name,p,e in [('Force alone','force','force'),('Impedance alone','fluid','fluid'),
                 ('Split','fluid','force'),('Joint fit','both','both')]:
    rows.append([name,format(s['P_'+p],'.2f'),format(s['E_'+e],'.2f')])
assert [q[1:] for q in rows]==[['2.97','0.53'],['1.73','1.03'],['1.73','0.53'],['1.66','0.54']]
save('Table1.csv',['method','pressure_MAE_mmHg','stiffness_MAE_kPa'],rows)

names=['full','shared','shared_half','shared_gel2x','shared_2x','shared_zero']
values=[]
for key in names:
    r=results[key]
    values.append([key,r['runs'],*[f'{100*r[k]:.6f}' for k in ('q25','median_gain','q75','target_rate','median_vs_split')]])
assert [round(float(row[3]),1) for row in values]==[37.4,26.5,14.1,14.6,6.8,-.1]
assert abs(s['target_rate']-.5775)<1e-10 and s['runs']==2000
save('Figure4.csv',['scenario','runs','q25_pct','median_pct','q75_pct','goal_rate_pct','median_vs_split_pct'],values)

# Recalculate the principal summaries from raw runs if the user regenerated them.
if (here/'trials.csv').exists():
    with (here/'trials.csv').open(newline='') as f:
        runs=list(csv.DictReader(f))
    for key in names:
        a=[r for r in runs if r['design']==key]
        assert sorted(int(r['seed']) for r in a)==list(range(2000))
        col=lambda k: np.array([float(r[k]) for r in a])
        scores={k:(col('P_'+k)/15+col('E_'+k)/8)/2 for k in ('force','fluid','both')}
        gains=1-scores['both']/np.minimum(scores['force'],scores['fluid'])
        split=(col('P_fluid')/15+col('E_force')/8)/2
        r=results[key]
        assert np.allclose(np.quantile(gains,[.25,.5,.75]),[r['q25'],r['median_gain'],r['q75']])
        assert np.isclose(np.mean(gains>=.25),r['target_rate'])
        assert np.isclose(np.median(1-scores['both']/split),r['median_vs_split'])
        for field in ['P','E']:
            for q in ['force','fluid','both']:
                assert np.isclose(col(field+'_'+q).mean(),r[field+'_'+q])
    print('Checked the 12,000 seeded trial rows.')

rows=[]
for ratio in [1,2,4]:
    drops=[]
    for pressure in [0,10]:
        state=here.parent/'model'/'states3d'/f'main_8_{pressure}_2.2.json'
        z=json.loads(state.read_text())['Z'][f'slide {ratio}.0']
        drops.append(100*(1-z[-1]/z[0]))
    delta=drops[1]-drops[0]
    rows.append([ratio,*[f'{x:.6f}' for x in [*drops,delta]]])
assert [round(float(r[-1]),2) for r in rows]==[2.47,2.47,2.25]
save('Conductivity.csv',['conductivity_ratio','drop_at_0_pct','drop_at_10_pct','difference_percentage_points'],rows)
print(f"Shared pressure median {100*s['median_gain']:.4f}% and target frequency {100*s['target_rate']:.2f}%.")
print('Table 1, Figure 4 and the conductivity comparison verified.')
