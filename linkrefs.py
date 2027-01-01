"""Regenerate the ptxas multi-kernel cubins used by linkcheck. Needs ptxas 12.9.86."""
import subprocess,tempfile
from pathlib import Path
def build(sm,n):
    head=body=''
    for i in range(n):
        text=Path(f'work/{sm}/k{i*7%48:02}.ptx').read_text();at=text.index('.visible')
        head=text[:at];body+=text[at:].replace('entry kernel(',f'entry kernel_{i:04}(')
    with tempfile.NamedTemporaryFile('w',suffix='.ptx') as f:
        f.write(head+body);f.flush()
        subprocess.run(['ptxas','-O3',f'-arch=sm_{sm}',f.name,'-o',f'work/{sm}/linked_{n}.ref'],check=True)
if __name__=='__main__':
    for sm in (80,89,90):
        for n in (1,2,3,48):build(sm,n)
