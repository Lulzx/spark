"""Compare IR semantics and two disassemblies, without relying on compiler operand fields."""
import subprocess,re,csv,sys,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from tools import sass as local
from tools.bootstrap import section
DECODE="--decode" in sys.argv   # no nvdisasm: use sass.py for Spark output
def dump(p):
    text=subprocess.check_output(['nvdisasm','-c',str(p)],text=True)
    Path(str(p)+'.sass').write_text(text)
def interpret_ir(code,mem):
    values=[]; out={}
    for line in code.splitlines():
        op,*ids=line.split()
        a=int(ids[0])
        if op=='load':values.append(mem[a])
        elif op=='store':out[a+32]=values[int(ids[1])]
        else:
            x,y=values[a],values[int(ids[1])]
            values.append({'mul':np.multiply,'add':np.add,'sub':np.subtract}[op](x,y))
    return out
def sass(path):
    txt=Path(str(path)+'.sass').read_text()
    return [s.strip().replace('desc[UR4]','').replace('.reuse','') for s in re.findall(r'/\*[0-9a-f]+\*/\s*([^;]+);',txt)]
def simulate(ins,mem):
    r={};outputs={}
    def operand(t):return -r[t[1:]] if t.startswith('-') else r[t]
    for s in ins:
        if s=='EXIT':return outputs
        if s=='NOP':continue
        op,args=s.split(None,1)
        args=args.split(', ')
        if op in ('LDG.E','STG.E'):
            dst,addr=args if op=='LDG.E' else args[::-1]
            m=re.fullmatch(r'\[R2\.64(?:\+(0x[0-9a-f]+))?\]',addr)
            if not m:raise ValueError(s)
            off=int(m[1] or '0',16)
            assert off%4096==0
            if op=='LDG.E':r[dst]=mem[off//4096]
            else:
                assert off//4096 not in outputs
                outputs[off//4096]=r[dst]
        elif op in ('FADD','FMUL'):
            d,a,b=args
            r[d]=(np.add if op=='FADD' else np.multiply)(operand(a),operand(b))
        else:raise ValueError(s)
    raise ValueError('no EXIT')
def verify(p,mem):
    code=p.read_text()
    expected=interpret_ir(code,mem)
    native=p.with_suffix('.native');ref=p.with_suffix('.ref')
    assert ref.read_bytes()==p.with_suffix('.lib').read_bytes()
    b=sass(ref)
    # sass.py must reproduce nvdisasm on NVIDIA's own binary before it is trusted here.
    assert [local.text(i) for i in local.decode(ref.read_bytes())]==b[5:b.index('EXIT')+1],ref
    ins=local.decode(native.read_bytes())
    if DECODE:
        x,y=(section(f.read_bytes(),'.text.kernel')[2][:80] for f in (native,ref))
        assert x==y,(p,'prologue')
        a=b[:5]+[local.text(i) for i in ins]
    else:a=sass(native)
    terms=local.Terms()
    assert local.check(ins,terms)[0]==local.expected(code,terms),p
    assert a[:5]==b[:5],(p,a[:5],b[:5])
    assert a[4].startswith('IMAD.WIDE.U32 R2,')
    for ins in (a,b):
        got=simulate(ins[5:],mem)
        assert got.keys()==expected.keys()
        for j in expected:
            np.testing.assert_array_equal(got[j].view('u4'),expected[j].view('u4'))
    image=native.read_bytes()
    _,_,info=section(image,'.nv.info')
    _,_,loc=section(image,'.nv.info.kernel')
    n=info[8]
    if p.parent.name=="90":assert bytes.fromhex("0436040008000000") in loc
    else:assert image[section(image,".text.kernel")[0]+47]==n
    # ptxas declares two registers beyond the highest it uses. Fewer faults on hardware.
    for ins,count in((a,n),(b,section(ref.read_bytes(),'.nv.info')[2][8])):
        assert count==3+max(int(x) for s in ins[:ins.index('EXIT')] for x in re.findall(r'\bR(\d+)',s)),p
    i=loc.index(bytes.fromhex('041c0400'))+4
    assert int.from_bytes(loc[i:i+4],'little')==16*a.index('EXIT')
    return [p.parent.name,p.stem,len(code.splitlines()),code.count('load'),len(expected),n,a.index('EXIT')+1,b.index('EXIT')+1,len(expected)*mem.shape[1]]
if __name__=='__main__':
    if not __debug__:raise SystemExit('assertions required')
    root=Path('tests/fixtures');files=sorted(root.glob('*/k*.ir'));assert len(files)==144
    if not DECODE and '--reuse-dumps' not in sys.argv:
        with ThreadPoolExecutor(4) as ex:list(ex.map(dump,[p.with_suffix(ext) for p in files for ext in ('.native','.ref')]))
    mem=np.random.default_rng(97431).uniform(-0.12,0.12,(32,1024)).astype('f4')
    np.seterr(over='raise',invalid='raise')
    rows=[verify(p,mem) for p in files]
    with open('results/verification.csv','w') as f:
        w=csv.writer(f);w.writerow('sm case ops loads stores registers native_slots reference_slots checked_floats'.split());w.writerows(rows)
    print('Passed cases',len(rows),'FP32 outputs per backend',sum(row[-1] for row in rows))
