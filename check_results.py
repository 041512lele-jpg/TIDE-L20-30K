#!/usr/bin/env python3
"""Read CSV logs only. Doesn't invent missing data."""
from pathlib import Path
import argparse,csv,math,statistics
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('runs',type=Path);parser.add_argument('--steps',type=int,default=30000);a=parser.parse_args()
    for g in ('baseline','ils','tan','full'):
        path=a.runs/g/'metrics.csv'
        if not path.exists():print(g,'NOT_RUN');continue
        with path.open() as fp:rows=list(csv.DictReader(fp))
        steps=[int(r['step']) for r in rows]
        assert steps==list(range(1,a.steps+1)),f'{g}: step range'
        assert all(math.isfinite(float(v)) for r in rows for k,v in r.items() if v not in ('',None))
        assert all(abs(float(r['sum_mse'])-sum(float(r[k]) for k in ('image_mse','depth_mse','mask_mse')))<1e-5 for r in rows)
        v=statistics.mean(float(r['sum_mse']) for r in rows[-1000:]);print(g,round(v,6),'last probe',rows[-1].get('probe_train32','missing'))
if __name__=='__main__':main()
