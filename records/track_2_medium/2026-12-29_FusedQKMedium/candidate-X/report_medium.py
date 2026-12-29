"""Create tables and one loss/speed diagnostic for the fixed Medium confirmation."""
from pathlib import Path
import statistics as s, json, argparse, csv, math, html
from check_logs import summary,inspect
from audit_anchor import scan_archive
from pairs import tcdf,critical
def page(rows,traces,stats):
    # SVG has no network resources, script or path dependencies.
    g=['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="740" viewBox="0 0 1120 740" role="img" aria-labelledby="chart-title chart-desc">',
       '<title id="chart-title">Track 2 · same-node time and loss by seed</title>',
       '<desc id="chart-desc">Each row is one pair on eight H100s. The lower plot compares cumulative savings at synchronized validation boundaries.</desc>',
       '<style>text{font-family:Inter,Helvetica,Arial,sans-serif;font-size:15px;fill:#17304a;font-variant-numeric:tabular-nums}.h{font-size:24px;font-weight:bold}.f{font-size:13px;fill:#536578}.b{font-weight:bold}.s{font-size:13px;font-weight:bold;fill:#006955}</style>',
       '<rect width="1120" height="740" rx="12" fill="#fafbfd"/>']
    def line(x1,y1,x2,y2,color='#dce4ed',w=1):
        g.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" stroke-width="{w}" stroke-linecap="round"/>')
    def label(x,y,t,cls='',align='start'):
        g.append(f'<text x="{x:.2f}" y="{y:.2f}" class="{cls}" text-anchor="{align}">{html.escape(str(t))}</text>')
    def circle(x,y,r,c):
        g.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{c}"/>')
    green='#007c68'
    navy='#3e64a9'
    red='#b95027'
    muted='#a0afbd'
    label(40,43,'Track 2   /   Fused QK and packed gradients on 8×H100','h')
    label(40,72,'Matched against #457   ·   4,150 steps   ·   Each row uses the same seed and node within the pair.','f')
    label(1060,44,'8 MATCHED PAIRS','s','end')
    label(42,117,'Seed','b')
    label(112,117,'First','b')
    label(221,117,'Time saved (s)','b')
    label(640,117,'Validation loss','b')
    circle(791,111,4,navy)
    label(801,117,'#457','f')
    circle(876,111,4,green)
    label(886,117,'Kernel+view','f')
    label(1084,117,'New loss','f','end')
    low=min(0,min(r['saved_ms']/1000 for r in rows))
    high=max(.01,max(r['saved_ms']/1000 for r in rows))
    x=lambda v:226+278*((v-low)/(high-low))
    floor=min([2.919]+[r[k]for r in rows for k in ['base_loss','trial_loss']])-.0005
    ceil=max([2.92]+[r[k]for r in rows for k in ['base_loss','trial_loss']])+.0005
    z=lambda v:644+336*(v-floor)/(ceil-floor)
    line(x(0),132,x(0),397,muted)
    line(z(2.92),132,z(2.92),397,red,1.5)
    for i,r in enumerate(rows):
        yy=153+i*32
        if i%2: g.append(f'<rect x="32" y="{yy-15}" width="184" height="30" rx="3" fill="#edf2f6"/>')
        label(44,yy+5,r['seed'],'b')
        label(112,yy+5,'#457' if r['first']=='base' else 'Kernel+view','f')
        val=r['saved_ms']/1000
        line(x(0),yy,x(val),yy,green if val>0 else red,9)
        label(579,yy+5,f'{val:+.3f}','b','end')
        b,t=r['base_loss'],r['trial_loss']
        line(z(b),yy-3,z(t),yy+3,muted,1.6)
        circle(z(b),yy-3,4.5,navy)
        circle(z(t),yy+3,4.5,green)
        label(1084,yy+5,f'{t:.6f}','f','end')
    label(x(0),409,'0','f','middle')
    label(z(floor),409,f'{floor:.4f}','f','middle')
    label(z(2.92),409,'2.9200','f','middle')
    label(40,449,'Accumulated training time saved (s)','b')
    label(1048,449,'By training step   ·   paired average in green   ·   individual seeds in gray','f','end')
    curves=[]
    for r in rows:
        t=traces[r['seed']]
        curves.append([(a[0],(a[2]-b[2])/1000)for a,b in zip(t['base'],t['trial'])])
    avg=[(c[0][0],s.mean(p[1]for p in c)) for c in zip(*curves)]
    bounds=[p[1] for c in curves for p in c]
    lo=min(min(bounds),0.0)
    hi=max(max(bounds),.1)
    Y=lambda v:647-(v-lo)/(hi-lo)*168
    X=lambda t:104+941*t/4150
    for v in [lo,(lo+hi)/2,hi]:
        line(X(0),Y(v),X(4150),Y(v))
        label(91,Y(v)+5,f'{v:.1f}','f','end')
    if lo<0<hi:line(X(0),Y(0),X(4150),Y(0),muted)
    for t in [0,1000,2000,3000,4150]:
        label(X(t),672,t,'f','middle')
        line(X(t),477,X(t),647)
    for i,c in enumerate(curves+[avg]):
        points=' '.join(f'{X(a):.2f},{Y(b):.2f}'for a,b in c)
        color,w=(green,3.2)if i==len(curves)else ('#b2c2d2',1)
        g.append(f'<polyline fill="none" stroke="{color}" stroke-width="{w}" points="{points}"/>')
    for t,v in avg:circle(X(t),Y(v),3.2,green)
    lab=stats['saving_ms']
    label(40,712,f"Mean saving  {lab['mean']/1000:.3f} s     ·     Paired 95% CI  [{lab['ci95'][0]/1000:.3f}, {lab['ci95'][1]/1000:.3f}] s     ·     Mean candidate loss  {stats['trial_loss']['mean']:.7f}",'b')
    g.append('</svg>')
    return '\n'.join(g)+'\n'

def final(root):
    rows=[];traces={}
    for seed in range(901,909):
        r,t=inspect(root/'confirmation'/str(seed),root/'source')
        assert r['seed']==seed
        rows.append(r);traces[seed]=t
    result=summary(rows)
    out=root/'analysis'
    out.mkdir()
    def write(name,items):
        with (out/name).open('x',newline='')as f:
            w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
    write('pairs.csv',rows)
    trace=[]
    for seed,t in traces.items():
        for b,a in zip(t['base'],t['trial']):
            assert b[0]==a[0]
            trace.append(dict(seed=seed,step=b[0],base_loss=b[1],trial_loss=a[1],base_ms=b[2],trial_ms=a[2],saved_ms=b[2]-a[2]))
    write('boundaries.csv',trace)
    (out/'summary.json').write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
    (out/'paired.svg').write_text(page(rows,traces,result))
    print('Mean seconds saved',result['saving_ms']['mean']/1000,'loss',result['trial_loss']['mean'])
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,nargs='?',default=Path(__file__).resolve().parent)
    assert __debug__
    final(p.parse_args().root)
