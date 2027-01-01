"""Write the gpuspeed programs: benchmarks/inputs/NAME.ir and equivalent PTX for each target."""
from pathlib import Path
from tools.bootstrap import array_ptx
import struct
def programs():
    yield 'add','load 0\nload 1\nadd 0 1\nstore 0 2\n'
    yield 'normalize','load 0\nload 1\nload 2\nload 3\nsub 0 1\nfma 4 2 3\nconst 0\nmax 5 6\nconst 6\nmin 7 8\nstore 0 9\n'
    # degree-12 polynomial in one array
    yield 'polynomial','load 0\n'+''.join(f'const {1/(k+1):.6f}\n' for k in range(13))+'fma 13 0 12\n'+''.join(f'fma {14+k} 0 {11-k}\n' for k in range(11))+'fma 25 0 1\nstore 0 26\n'
    yield 'sum12',''.join(f'load {i}\n' for i in range(12))+'add 0 1\n'+''.join(f'add {i+10} {i}\n' for i in range(2,12))+'store 0 22\n'
    yield 'outputs8','load 0\nload 1\n'+''.join(f'{op} {a} {b}\n' for op,a,b in [('add',0,1),('sub',0,1),('mul',0,1),('min',0,1),('max',0,1),('mul',2,3),('mul',4,2),('mul',4,3)])+''.join(f'store {i} {i+2}\n' for i in range(8))
    # a long dependent chain: arithmetic dominates memory
    yield 'chain','load 0\nload 1\n'+'fma 0 0 1\n'+''.join(f'fma {i-1} {i-1} 1\n' for i in range(3,62))+'store 0 61\n'
def body(src):
    """PTX for the value operations. v<i> is input i and x<i> is value i."""
    out=['.reg .f32 x<64>;'];k=0
    for row in src.splitlines():
        op,*a=row.split()
        if op=='store':out.append(f'mov.f32 w{a[0]},x{a[1]};');continue
        if op=='load':out.append(f'mov.f32 x{k},v{a[0]};')
        elif op=='const':out.append(f'mov.f32 x{k},0f{struct.pack(">f",float(a[0])).hex()};')
        else:out.append({'add':'add.rn','sub':'sub.rn','mul':'mul.rn','fma':'fma.rn','min':'min','max':'max'}[op]+f'.f32 x{k},'+','.join('x'+i for i in a)+';')
        k+=1
    return '\n'.join(out)+'\n'
if __name__=='__main__':
    root=Path('benchmarks/inputs');root.mkdir(parents=True,exist_ok=True)
    for name,src in programs():
        (root/(name+'.ir')).write_text('arrays\n'+src)
        count=lambda op:1+max(int(r.split()[1]) for r in src.splitlines() if r.startswith(op))
        for sm in(80,89,90):
            head,text=array_ptx(sm,count('load'),count('store'),body(src))
            (root/f'{name}.{sm}.ptx').write_text(head+text)
