"""Generate held-out expression DAGs AFTER stencil extraction, then benchmark."""
from pathlib import Path
import random, subprocess, time, hashlib, csv, statistics, sys
from collections import defaultdict
SEED=8271493
def kernels():
    rng=random.Random(SEED)
    for i in range(48):
        ops=[]
        def value(op):
            ops.append(op)
            return len(ops)-1
        pool=rng.sample(range(32),32)
        # Vary live width and depth independently. Every value reaches a store.
        width=2+i%7
        active=[value(f'load {pool.pop()}') for j in range(width)]
        for step in range([1,5,12,22,32,40][i//8]):
            j=rng.randrange(len(active))
            a,b=active[j],rng.choice(active)
            if step%9==6 and len(ops)<48:
                b=value(f'load {pool.pop()}')
            active[j]=value(f'{rng.choice(["add","mul","sub"])} {a} {b}')
        outputs=1+i%min(4,width)
        while len(active)>outputs:
            a=active.pop()
            j=rng.randrange(len(active))
            active[j]=value(f'add {a} {active[j]}')
        for v,plane in zip(active,rng.sample(range(8),outputs)):
            ops.append(f'store {plane} {v}')
        assert len(ops)<=64
        yield f'k{i:02}', '\n'.join(ops)+'\n'
def ptx(src,sm):
    rows=src.splitlines()
    out=[f""".version 8.0
.target sm_{sm}
.address_size 64
.visible .entry kernel(.param .u64 data) {{
.reg .u64 ptr,ofs;
.reg .u32 t;
.reg .f32 v<64>;
mov.u32 t,%tid.x;
mul.wide.u32 ofs,t,4;
ld.param.u64 ptr,[data];
add.u64 ptr,ptr,ofs;"""]
    for i,row in enumerate(rows):
        op,*args=row.split()
        a=int(args[0])
        if op=='load': out.append(f'ld.global.f32 v{i},[ptr+{a*4096}];')
        elif op=='store': out.append(f'st.global.f32 [ptr+{(32+a)*4096}],v{args[1]};')
        else: out.append(f'{op}.rn.f32 v{i},v{a},v{args[1]};')
    return '\n'.join(out+['ret;','}'])+'\n'
def batch(sm,files,exe,ext,suffix,reps):
    pairs=''.join(f'{p}.{ext} {p}.{suffix}\n' for p in files)
    r=subprocess.run(['./build/'+exe,f'packs/sm{sm}.pack','--batch','-',str(reps)],input=pairs,text=True,stdout=subprocess.PIPE,check=True)
    for row in csv.reader(r.stdout.splitlines()):
        yield [sm,exe,Path(row[0]).stem,*map(int,row[1:])]
def main():
    root=Path('results');root.mkdir(exist_ok=True)
    corpus=dict(kernels())
    assert len(set(corpus.values()))==48
    print('corpus sha256',hashlib.sha256(''.join(corpus.values()).encode()).hexdigest(),flush=True)
    rows=[]
    for sm in (80,89,90):
        d=Path(f'tests/fixtures/{sm}');d.mkdir(parents=True,exist_ok=True)
        fs=[d/k for k in corpus]
        for name,src in corpus.items():
            (d/(name+'.ir')).write_text(src)
            (d/(name+'.ptx')).write_text(ptx(src,sm))
        random.Random(sm).shuffle(fs)
        # Untimed initialization inputs also give separate first-library-use rows.
        warm=d/'warm'
        warm.with_suffix('.ir').write_text(Path('examples/example.ir').read_text())
        warm.with_suffix('.ptx').write_text(ptx(Path('examples/example.ir').read_text(),sm))
        for which,ext,suf in [('spark','ir','native'),('nvbench','ptx','lib')]:
            rows.extend(batch(sm,[warm]+fs,which,ext,suf,1))
        for p in fs:
            cmd=['ptxas',f'-arch=sm_{sm}','-O3',str(p)+'.ptx','-o',str(p)+'.ref']
            t=time.perf_counter_ns();subprocess.run(cmd,check=True);ns=time.perf_counter_ns()-t
            rows.append([sm,'ptxas',p.name,0,ns,p.with_suffix('.ref').stat().st_size])
        for exe in ('spark','nvbench','ptxas'):
            x=sorted(ns/1000 for target,e,k,_,ns,size in rows if e==exe and k!='warm' and sm==target)
            print(sm,exe,len(x),'p50/p95 us',round(statistics.median(x),3),x[45],flush=True)
    with open(root/'times.csv','w') as f:
        w=csv.writer(f);w.writerow(['sm','compiler','case','iteration','ns','bytes']);w.writerows(rows)
if __name__=='__main__':main()
