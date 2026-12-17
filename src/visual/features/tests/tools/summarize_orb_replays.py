"""Summarize the standalone ORB replay CSVs; compare complete binary outputs.

Four-camera ExtractWall is deduplicated by (repeat, group), never summed.
Groups 0..11 are saved Hilti images; group 14 is the deterministic dense case.
"""
from pathlib import Path
import argparse,csv,hashlib,json,re,statistics

def percentile(values,p):
    v=sorted(values);x=(len(v)-1)*p;a=int(x);b=min(a+1,len(v)-1)
    return v[a]+(v[b]-v[a])*(x-a)

def summarize(directory,prefix):
    summary={};equivalence={}
    for path in sorted(directory.glob(prefix+'*.csv')):
        if not re.search(r'_f\d+_c\d+_gpu[01]_single[01]_detail[01]_ref[01]$',path.stem):continue
        rows=list(csv.DictReader(path.open(encoding='utf8')))
        # Benchmark always writes three measured replays of twenty rig groups.
        if len(rows)!=240:raise ValueError(f'Incomplete replay {path}: {len(rows)} rows')
        report={}
        for scope,selected in [('real',[r for r in rows if int(r['group'])<12]),('dense',[r for r in rows if int(r['group'])==14]),('all',rows)]:
            metrics={}
            for key in rows[0]:
                if key in ['repeat','group','camera']:continue
                values=[float(r[key]) for r in selected if key!='extract_wall_ms' or int(r['camera'])==0]
                metrics[key]={'mean':statistics.mean(values),'p50':percentile(values,.5),'p95':percentile(values,.95)}
            report[scope]=metrics
        summary[path.stem]=report
        if not path.stem.startswith(prefix+'baseline_'):
            stem=re.sub(r'^'+re.escape(prefix)+r'[^_]+_',prefix+'baseline_',path.stem)
            stem=re.sub(r'_single[01]_detail[01]_ref[01]$','_single0_detail1_ref0',stem)
            reference=directory/(stem+'.bin');actual=path.with_suffix('.bin')
            if not reference.exists():raise FileNotFoundError(reference)
            expected=hashlib.sha256(reference.read_bytes()).hexdigest()
            observed=hashlib.sha256(actual.read_bytes()).hexdigest()
            equivalence[path.stem]={'reference':reference.name,'exact':observed==expected,'sha256':observed}
    return {'metrics':summary,'equivalence':equivalence}

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path);parser.add_argument('--prefix',default='stable_')
    args=parser.parse_args();result=summarize(args.directory,args.prefix)
    (args.directory/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    with (args.directory/'summary.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.writer(f);writer.writerow(['run','scope','metric','mean','p50','p95'])
        for run,scopes in result['metrics'].items():
            for scope,metrics in scopes.items():
                for metric,values in metrics.items():writer.writerow([run,scope,metric,values['mean'],values['p50'],values['p95']])
    mismatches=[name for name,value in result['equivalence'].items() if not value['exact']]
    print(len(result['metrics']),'runs;',len(result['equivalence']),'binary comparisons;',len(mismatches),'mismatches')
    if mismatches:raise SystemExit('\n'.join(mismatches))
