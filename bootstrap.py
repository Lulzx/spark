"""Create architecture-specific stencil packs once, independently of benchmark inputs."""
import struct, subprocess, tempfile
from pathlib import Path

def section(image,name):
    sh=struct.unpack_from('<Q',image,40)[0]
    count,strings=struct.unpack_from('<HH',image,60)
    names=struct.unpack_from('<Q',image,sh+64*strings+24)[0]
    for h in range(sh,sh+count*64,64):
        i=names+struct.unpack_from('<I',image,h)[0]
        if image[i:image.index(b'\0',i)].decode()==name:
            start,size=struct.unpack_from('<QQ',image,h+24)
            return h,start,image[start:start+size]
    raise ValueError(name)

def build(sm):
    src=f""".version 8.0
.target sm_{sm}
.address_size 64
.visible .entry kernel(.param .u64 data) {{
.reg .u64 p,q;
.reg .u32 t;
.reg .f32 a,b,c,d;
mov.u32 t,%tid.x;
mul.wide.u32 q,t,4;
ld.param.u64 p,[data];
add.u64 p,p,q;
ld.global.f32 a,[p];
ld.global.f32 b,[p+4096];
""" + 'add.rn.f32 a,a,b;\n'*128 + """mul.rn.f32 c,a,b;
sub.rn.f32 d,a,c;
st.global.f32 [p+32768],d;
ret;
}
"""
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'seed.ptx'
        p.write_text(src)
        subprocess.run(['ptxas','-O3','-arch=sm_'+str(sm),str(p),'-o',d+'/seed'],check=True)
        image=Path(d+'/seed').read_bytes()
    h,start,code=section(image,'.text.kernel')
    _,g,info=section(image,'.nv.info')
    _,k,local=section(image,'.nv.info.kernel')
    # Fail closed on an unfamiliar compiler layout.
    known={5:'817905020400000000191e0c00a80e00',7:'21720505000000000000000000c84f00',
           135:'20720000050000000000400000c80f00',136:'21720505000000800000000000ca0f00',
           137:'86790002050080000419100c00e20f00',138:'4d790000000000000000800300ea0f00'}
    for slot,b in known.items():
        if code[16*slot:16*(slot+1)].hex()!=b:
            raise ValueError(f'unrecognized seed at {slot}, use CUDA 12.9.86')
    if not info.startswith(bytes.fromhex('042f08000600000008000000')): raise ValueError('REGCOUNT')
    exitpos=k+local.index(bytes.fromhex('041c0400a0080000'))+4
    # Hopper does not encode SHI_REGISTERS. EIATTR_SW_WAR must stay intact.
    regpos=h+47 if sm<90 else g+8
    if image[regpos]!=8: raise ValueError('register field')
    # Entire entry body including EXIT and tail is filled in by the emitter.
    return struct.pack('<6I',sm,start,len(code)//16,g+8,regpos,exitpos)+image
if __name__=='__main__':
    for sm in [80,89,90]:
        Path(f'sm{sm}.pack').write_bytes(build(sm))
