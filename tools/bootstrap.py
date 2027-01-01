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
def extras(sm):
    """FFMA, FMNMX (min, max) and MOV-immediate templates with operands and scheduling cleared."""
    lines=['fma.rn.f32 c,a,b,d;','min.f32 e,a,b;','max.f32 f,a,b;']
    lines+=[f'st.global.f32 [p+{131072+4096*i}],{r};' for i,r in enumerate('cef')]
    # ptxas spreads constants over several equivalent instructions. Ask for enough to see MOV.
    for i in range(32):lines+=[f'mov.b32 k{i},{0x12345678+i*0x01010101:#x};',f'st.global.b32 [p+{163840+4096*i}],k{i};']
    src=f'''.version 8.0
.target sm_{sm}
.address_size 64
.visible .entry kernel(.param .u64 data) {{
.reg .u64 p,q; .reg .u32 t; .reg .f32 a,b,c,d,e,f; .reg .b32 k<32>;
mov.u32 t,%tid.x; mul.wide.u32 q,t,4; ld.param.u64 p,[data]; add.u64 p,p,q;
ld.global.f32 a,[p]; ld.global.f32 b,[p+4096]; ld.global.f32 d,[p+8192];
'''+'\n'.join(lines)+'\nret;\n}\n'
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'extra.ptx';p.write_text(src)
        subprocess.run(['ptxas','-O3','-arch=sm_'+str(sm),str(p),'-o',d+'/extra'],check=True)
        code=section(Path(d+'/extra').read_bytes(),'.text.kernel')[2]
    grid=arrays(sm)
    # instruction bits left after clearing destination, sources and scheduling
    want={'ffma':0x7223,'min':0x7209|0x0380<<80,'max':0x7209|0x0780<<80,'mov':0x7802|0x0f00<<64}
    ones=lambda at,n:((1<<n)-1)<<at
    clear=ones(16,16)|ones(32,8)|ones(64,8)|ones(105,21)
    def find(code,name,bits,drop):
        for i in range(0,len(code),16):
            w=int.from_bytes(code[i:i+16],'little')&~(drop|ones(105,21))
            if w==bits:return w.to_bytes(16,'little')
        raise ValueError(f'no {name} template for sm_{sm}, use CUDA 12.9.86')
    out=b''
    for name,bits in want.items():
        drop=clear if name!='mov' else ones(16,8)|ones(32,32)|ones(105,21)
        out+=find(code,name,bits,drop)
    # Arrays ABI. Order matches the enum in spark.cpp.
    dst,a,b,c,offset=ones(16,8),ones(24,8),ones(32,8),ones(64,8),ones(40,16)
    new=sm>=90
    for name,bits,drop in[
        ('tid',0x7919|0x21<<72,dst),('ctaid',0x7919|0x25<<72,dst),
        ('predicated exit',0x094d|0x0380<<80,0),
        ('descriptor',0x7ab9|4<<16|(0x208 if new else 0x118)//4<<40|0x0a00<<64,0),
        ('index',0x7c24|0x0f8e02<<72 if new else 0x7a24|0x078e02<<72,dst|a|b|c),
        ('bound',0x7c0c|0x0bf06070<<64 if new else 0x7a0c|0x03f06070<<64,a|b|offset),
        ('wide',0x7825|4<<32|0x078e00<<72 if new else 0x7625|0x078e00<<72,dst|a|c|(0 if new else offset)),
        ('ldc',0x7b82|0xff<<24|0x0a00<<64,dst|offset),('uldc',0x7ab9|0x0800<<64,dst|offset)]:
        # Only Hopper reads arguments through LDC and ULDC.
        out+=bytes(16) if 'ldc' in name and not new else find(grid,name,bits,drop)
    return out
def array_ptx(sm,inputs,outputs,body,name='kernel'):
    """PTX for the arrays ABI. body uses v0.. for loaded inputs and w0.. for outputs."""
    n=inputs+outputs
    head=f'.version 8.0\n.target sm_{sm}\n.address_size 64\n'
    text=f'''.visible .entry {name}({",".join([f".param .u64 p{i}" for i in range(n)]+[".param .u32 count"])}) {{
.reg .u64 a<{n}>,o; .reg .u32 t,nt,c,i,n; .reg .pred q; .reg .f32 v<64>,w<8>;
mov.u32 t,%tid.x; mov.u32 nt,%ntid.x; mov.u32 c,%ctaid.x; mad.lo.u32 i,c,nt,t;
ld.param.u32 n,[count]; setp.ge.u32 q,i,n; @q bra done;
mul.wide.u32 o,i,4;
'''
    for k in range(n):text+=f'ld.param.u64 a{k},[p{k}]; add.u64 a{k},a{k},o;\n'
    for k in range(inputs):text+=f'ld.global.f32 v{k},[a{k}];\n'
    text+=body
    for k in range(outputs):text+=f'st.global.f32 [a{inputs+k}],w{k};\n'
    return head,text+'done: ret;\n}\n'
def arrays(sm):
    head,text=array_ptx(sm,2,1,'add.rn.f32 w0,v0,v1;\n')
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'arrays.ptx';p.write_text(head+text)
        subprocess.run(['ptxas','-O3','-arch=sm_'+str(sm),str(p),'-o',d+'/arrays'],check=True)
        return section(Path(d+'/arrays').read_bytes(),'.text.kernel')[2]
if __name__=='__main__':
    for sm in [80,89,90]:
        raw=build(sm);Path(f'packs/sm{sm}.pack').write_bytes(raw[:24]+extras(sm)+raw[24:])
