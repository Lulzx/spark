from pathlib import Path
from tempfile import TemporaryDirectory
from subprocess import run
import sys
import random
from tools import bootstrap, sass
targets=[int(x) for x in sys.argv[1:]] or [80,89,90]   # python3 -m tests.test 80 runs one target
def stress(n):
    return ''.join(f'load {i}\n' for i in range(n))+''.join(f'add {0 if i==1 else n+i-2} {i}\n' for i in range(1,n))+f'store 0 {n*2-2}'
bad=['','load 0','load 32 store 0 0','load -1 store 0 0','load 0 store 8 0','load 0 store 0 1','mul 0 0 store 0 0','load 0 store 0 0 store 0 0','load 0 store 1 0 load 1','load 0 div 0 0 store 0 1','arrays load 4094 store 0 0','arrays const 1 store 4095 0',
     'const','const x store 0 0','const 1e99 store 0 0','const inf store 0 0','const 0x1p3 store 0 0','const 0x123456789 store 0 0','load 0 fma 0 0 store 0 1','load 0 min 0 1 store 0 1','arrays','load 0 arrays store 0 0','arrays arrays load 0 store 0 0']
good=[(stress(29),35),('load 0 '*64+'store 0 1',8),('load 31 store 7 0',8),(stress(28),34),('load 0 '*63+'store 0 62',8),('load 0 load 1 const 1.5 const -2e-3 const 0x7fc00000 fma 0 2 3 min 5 1 max 6 4 store 0 7',11),('load 1\n'+''.join(f'add {i} {i}\n' for i in range(62))+'store 7 62',8)]
def fuzz(rng):
    """Random legal program, with late loads, high pressure and now and then unused values."""
    ops=[];n=0;unused=[];late=rng.random();reach=rng.choice([3,12,64])
    for _ in range(rng.randint(1,60)):
        if not n or rng.random()<late*.7:ops.append(f'load {rng.randrange(32)}')
        elif rng.random()<.1:ops.append('const '+rng.choice(['1','-0.0','0.1','-2.5e-3','0x7f800000',f'0x{rng.randrange(1<<32):08x}']))
        else:
            op=rng.choice(['add','sub','mul','fma','min','max'])
            # Spark drops what no output needs, so mostly pick values nothing has used yet.
            use=[rng.choice(unused[-reach:]) if unused and rng.random()<.6 else rng.randrange(max(0,n-reach),n) for _ in range(3 if op=='fma' else 2)]
            unused=[v for v in unused if v not in use];ops.append(' '.join([op]+[str(v) for v in use]))
        unused.append(n);n+=1
    planes=rng.sample(range(8),rng.randint(1,4))
    while len(unused)>len(planes) and n+len(planes)<64 and rng.random()<.98:
        ops.append(f'add {unused.pop(0)} {unused.pop(0)}');unused.append(n);n+=1
    return '\n'.join(ops+[f'store {p} {unused.pop() if unused else rng.randrange(n)}' for p in planes])+'\n'
def checked(src,image,sm,kernel='kernel'):
    terms=sass.Terms();ins=sass.decode(image,kernel)
    out,_,peak=sass.check(ins,terms,**mode(src,sm))
    assert out==sass.expected(src,terms),src
    return ins,peak
def mode(src,sm):return dict(arrays=sass.shape(src),base=0x210 if sm>=90 else 0x160)
# 32 loads, only 28 registers: loads cannot all go first, so source order must survive.
tight='load 0\n'+''.join(f'load {i%32}\nadd {2*i-2} {2*i-1}\n' for i in range(1,31))+'store 0 60\n'
ALU={'FADD','FMUL','FFMA','FMIN','FMAX','MOV'}
# every output, each needing its own address, with values still live
wide=''.join(f'load {i}\n' for i in range(24))+''.join(f'store {i} {3*i}\n' for i in range(8))
with TemporaryDirectory() as d:
    path=Path(d)/'test.ir';out=Path(d)/'out'
    for sm in targets:
        for src,n in good+[(x,0) for x in bad]:
            path.write_text(src)
            p=run(['./build/spark',f'packs/sm{sm}.pack',path,out],capture_output=True)
            assert p.returncode==(0 if n else 1),(src,p.stderr)
            if n:
                assert bootstrap.section(out.read_bytes(),'.nv.info')[2][8]==n
        # Operations no output needs are dropped, loads included.
        made=[]
        for src in('load 3 load 1 load 0 mul 0 2 fma 1 2 2 const 7 add 4 5 store 2 4','load 1 load 0 fma 0 1 1 store 2 2'):
            path.write_text(src);assert run(['./build/spark',f'packs/sm{sm}.pack',path,out],capture_output=True).returncode==0
            made.append(out.read_bytes())
        assert made[0]==made[1]
        chain='load 0\n'+''.join(f'add {i} {i}\n' for i in range(4096))+'store 0 4096\n'
        for src in [chain,'arrays\n'+chain,'arrays\n'+stress(58),'arrays\n'+stress(512),
                    stress(512).replace('load ', 'const '),
                    'arrays\nload 4093\nstore 0 0\n',
                    'arrays\n'+''.join(f'const {i}\n' for i in range(100))+''.join(f'store {i} {i}\n' for i in range(100)),
                    'arrays\nconst 1\n'+''.join(f'store {i} 0\n' for i in range(100))]:
            path.write_text(src)
            run(['./build/spark',f'packs/sm{sm}.pack',path,out,'2'],check=True,capture_output=True)
            checked(src,out.read_bytes(),sm,'kernel_0000' if src.startswith('arrays') else 'kernel')
    print(f'PASS: {len(good)*len(targets)} valid and {len(bad)*len(targets)} invalid boundary cases')
    rng=random.Random(5);ran=rejected=caught=linked=tight_waits=0;peak=0
    for sm in targets:
        programs=[tight]+[fuzz(rng) for _ in range(300)]
        # The same kinds of program, and the register limits, with separate arrays.
        programs+=['arrays\n'+x for x in [tight,stress(28),stress(20),wide]+[fuzz(rng) for _ in range(300)]]
        fits=[] # a batch rejects everything if one program is over the register limit
        for j,src in enumerate(programs):
            path.write_text(src)
            p=run(['./build/spark',f'packs/sm{sm}.pack',path,out],capture_output=True,text=True)
            if p.returncode:
                assert 'register pressure' in p.stderr and j,(src,p.stderr);rejected+=1;continue
            arrays=src.startswith('arrays');name='kernel_0000' if arrays else 'kernel'
            fits.append(src);ins,width=checked(src,out.read_bytes(),sm,name);ran+=1
            pairs={'WIDE','LDC'}
            top=max(5,*(r for i in ins for r in (*i.src,(i.dst or 0)+(i.op in pairs))))
            assert bootstrap.section(out.read_bytes(),'.nv.info')[2][8]==top+3,src;peak=max(peak,width)
            # The checker must notice each needed wait going missing.
            for n,i in enumerate(ins[:-1]):
                # Arithmetic waits longer than the minimum are there for an operand, so none
                # may be a cycle longer than needed, and the checker must notice one cycle less.
                if i.op in ALU and ins[n+1].op in ALU and i.stall>2:
                    try:sass.check(ins[:n]+[i._replace(stall=i.stall-1)]+ins[n+1:],sass.Terms(),**mode(src,sm))
                    except ValueError:tight_waits+=1
                    else:raise AssertionError(('wait longer than needed',n,src))
            for n,i in enumerate(ins):
                for b in range(6):
                    if not i.wait>>b&1:continue
                    try:sass.check(ins[:n]+[i._replace(wait=i.wait&~(1<<b))]+ins[n+1:],sass.Terms(),**mode(src,sm))
                    except ValueError:caught+=1
                    else:raise AssertionError(('missing wait not caught',n,src))
        programs=fits
        # One cubin for all of them: same instructions as separate compilation, own registers and exit.
        paths=[Path(d)/f'{j}.ir' for j in range(len(programs))]
        for p,src in zip(paths,programs):p.write_text(src)
        def link(files):return run(['./build/spark',f'packs/sm{sm}.pack','--link',out],input='\n'.join(map(str,files)),capture_output=True,text=True)
        assert link(paths).returncode==0
        image=out.read_bytes();regs=bootstrap.section(image,'.nv.info')[2]
        for j,(p,src) in enumerate(zip(paths,programs)):
            name=f'kernel_{j:04}';ins,_=checked(src,image,sm,name);arrays=src.startswith('arrays')
            assert run(['./build/spark',f'packs/sm{sm}.pack',p,out],capture_output=True).returncode==0
            one=out.read_bytes()
            assert ins==sass.decode(one,'kernel_0000' if arrays else 'kernel')
            assert regs[24*j+8]==bootstrap.section(one,'.nv.info')[2][8]
            local=bootstrap.section(image,'.nv.info.'+name)[2];at=local.index(bytes.fromhex('041c0800' if arrays else '041c0400'))+(8 if arrays else 4)
            assert int.from_bytes(local[at:at+4],'little')==16*(len(ins)+(0 if arrays else sass.BODY)-1)
        assert link([paths[0]]*10001).returncode==0
        large=out.read_bytes()
        for j in (0,9999,10000):checked(programs[0],large,sm,f'kernel_{j:04}')
        assert link([]).returncode==1
        path.write_text(bad[2]);assert link([paths[0],path]).returncode==1
        linked+=len(paths)
    print(f'PASS: {linked} kernels in {len(targets)} cubins match separate compilation')
    print(f'PASS: {ran} random programs ({rejected} over the register limit), up to {peak} loads in flight, {caught} removed waits and {tight_waits} shortened ones caught')
