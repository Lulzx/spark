"""Regenerate the ptxas multi-kernel cubins used by linkcheck. Needs ptxas 12.9.86."""
import subprocess,tempfile
from pathlib import Path
from tools.bootstrap import array_ptx
def assemble(sm,text,name):
    with tempfile.NamedTemporaryFile('w',suffix='.ptx') as f:
        f.write(text);f.flush()
        subprocess.run(['ptxas','-O3',f'-arch=sm_{sm}',f.name,'-o',f'tests/fixtures/{sm}/{name}.ref'],check=True)
def arrays(sm):
    """Array kernels of several shapes, with a fixed-plane kernel between them."""
    text=''
    for k,shape in enumerate([(1,1),(2,1),None,(6,2),(12,4),(3,8)]):
        if shape:
            i,o=shape
            body=''.join(f'add.rn.f32 v0,v0,v{j};\n' for j in range(1,i))+''.join(f'mul.rn.f32 w{j},v0,v{j%i};\n' for j in range(o))
            head,kernel=array_ptx(sm,i,o,body,f'kernel_{k:04}')
        else:
            plain=Path(f'tests/fixtures/{sm}/k10.ptx').read_text()
            kernel=plain[plain.index('.visible'):].replace('entry kernel(',f'entry kernel_{k:04}(')
        text+=kernel
    assemble(sm,head+text,'linked_arrays')
def build(sm,n):
    head=body=''
    for i in range(n):
        text=Path(f'tests/fixtures/{sm}/k{i*7%48:02}.ptx').read_text();at=text.index('.visible')
        head=text[:at];body+=text[at:].replace('entry kernel(',f'entry kernel_{i:04}(')
    assemble(sm,head+body,f'linked_{n}')
if __name__=='__main__':
    for sm in (80,89,90):
        for n in (1,2,3,48):build(sm,n)
        arrays(sm)
