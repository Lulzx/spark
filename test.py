from pathlib import Path
from tempfile import TemporaryDirectory
from subprocess import run
import bootstrap, random, sass
def stress(n):
    return ''.join(f'load {i}\n' for i in range(n))+''.join(f'add {0 if i==1 else n+i-2} {i}\n' for i in range(1,n))+f'store 0 {n*2-2}'
bad=['','load 0','load 32 store 0 0','load -1 store 0 0','load 0 store 8 0','load 0 store 0 1','mul 0 0 store 0 0','load 0 store 0 0 store 0 0','load 0 store 1 0 load 1','load 0 div 0 0 store 0 1',stress(29),'load 0 '*64+'store 0 1']
good=[('load 31 store 7 0',8),(stress(28),32),('load 0 '*63+'store 0 62',8),('load 1\n'+''.join(f'add {i} {i}\n' for i in range(62))+'store 7 62',8)]
def fuzz(rng):
    """Random legal program, including unused values, late loads and high pressure."""
    ops=[];n=0;late=rng.random();reach=rng.choice([3,12,64])
    for _ in range(rng.randint(1,60)):
        if not n or rng.random()<late*.7:ops.append(f'load {rng.randrange(32)}')
        else:ops.append(f'{rng.choice(["add","sub","mul"])} {rng.randrange(max(0,n-reach),n)} {rng.randrange(max(0,n-reach),n)}')
        n+=1
    return '\n'.join(ops+[f'store {p} {rng.randrange(n)}' for p in rng.sample(range(8),rng.randint(1,4))])+'\n'
def checked(src,image):
    terms=sass.Terms();ins=sass.decode(image)
    out,_,peak=sass.check(ins,terms)
    assert out==sass.expected(src,terms),src
    return ins,peak
# 32 loads, only 28 registers: loads cannot all go first, so source order must survive.
tight='load 0\n'+''.join(f'load {i%32}\nadd {2*i-2} {2*i-1}\n' for i in range(1,31))+'store 0 60\n'
with TemporaryDirectory() as d:
    path=Path(d)/'test.ir';out=Path(d)/'out'
    for sm in [80,89,90]:
        for src,n in good+[(x,0) for x in bad]:
            path.write_text(src)
            p=run(['./spark',f'sm{sm}.pack',path,out],capture_output=True)
            assert p.returncode==(0 if n else 1),(src,p.stderr)
            if n:
                assert bootstrap.section(out.read_bytes(),'.nv.info')[2][8]==n
    print('PASS: 12 valid and 36 invalid boundary cases')
    rng=random.Random(5);ran=rejected=caught=0;peak=0
    for sm in [80,89,90]:
        programs=[tight]+[fuzz(rng) for _ in range(400)]
        for j,src in enumerate(programs):
            path.write_text(src)
            p=run(['./spark',f'sm{sm}.pack',path,out],capture_output=True,text=True)
            if p.returncode:
                assert 'register pressure' in p.stderr and j,(src,p.stderr);rejected+=1;continue
            ins,width=checked(src,out.read_bytes());ran+=1;peak=max(peak,width)
            # The checker must notice each needed wait going missing.
            for n,i in enumerate(ins):
                if i.wait:
                    try:sass.check(ins[:n]+[i._replace(wait=0)]+ins[n+1:],sass.Terms())
                    except ValueError:caught+=1
                    else:raise AssertionError(('missing wait not caught',n,src))
    print(f'PASS: {ran} random programs ({rejected} over the register limit), up to {peak} loads in flight, {caught} removed waits caught')
