"""Decode and check the instruction subset Spark emits, without NVIDIA tools.

decode() is written from the bit layout, not from spark.cpp, and verify.py compares it
with archived nvdisasm output. check() executes the decoded stream symbolically and
enforces register timing, which nvdisasm text and numeric comparison cannot see."""
import struct
from collections import namedtuple
from tools.bootstrap import section
Ins=namedtuple('Ins','op dst src neg offset stall write read wait')
NAMES={0x919:'S2R',0xa24:'IMAD',0xc24:'IMAD',0xa0c:'ISETP',0xc0c:'ISETP',0x625:'WIDE',0x825:'WIDE',0xb82:'LDC',0xab9:'ULDC',0x981:'LDG',0x986:'STG',0x221:'FADD',0x220:'FMUL',0x223:'FFMA',0x209:'FMNMX',0x802:'MOV',0x94d:'EXIT',0x918:'NOP',0x947:'BRA'}
BODY=5          # the address prologue occupies the first five slots
FP={'FADD','FMUL','FFMA'}
def latency(producer,consumer):
    """Shortest producer->consumer distance seen in ptxas output."""
    if producer in FP and consumer in FP or producer in('FMIN','FMAX') and consumer in('FMIN','FMAX','MOV'):return 4
    return 5

def decode(image,kernel='kernel'):
    """Instructions through EXIT. The fixed-plane ABI's common prologue is skipped."""
    code=section(image,'.text.'+kernel)[2];out=[]
    arrays=int.from_bytes(code[:2],'little')&0xfff==0xab9
    for i in range(0 if arrays else 16*BODY,len(code),16):
        w=int.from_bytes(code[i:i+16],'little')
        bits=lambda at,n:w>>at&((1<<n)-1)
        op=NAMES.get(bits(0,12))
        guarded=op=='EXIT' and bits(12,4)==0 # @P0
        if op is None or bits(12,4)!=7 and not guarded:raise ValueError(f'unknown instruction {w:032x} at {i}')
        dst,a,b=bits(16,8),bits(24,8),bits(32,8);neg=(0,0);offset=0
        if op=='LDG':src=(a,);offset=bits(40,24)
        elif op=='STG':src=(a,b);dst=None;offset=bits(40,24)
        elif op in('FADD','FMUL'):src=(a,b);neg=(bits(72,1),bits(63,1))
        elif op=='FFMA':
            src=(a,b,bits(64,8))
            if bits(40,24) or bits(72,32):raise ValueError('FFMA modifier')
        elif op=='FMNMX':
            src=(a,b);op={0x0380:'FMIN',0x0780:'FMAX'}.get(bits(80,16))
            if op is None or bits(40,24) or bits(64,16):raise ValueError('FMNMX modifier')
        elif op=='MOV':
            src=();offset=bits(32,32) # the constant
            if bits(64,16)!=0x0f00:raise ValueError('MOV modifier')
        elif op=='S2R':src=();offset={0x21:'TID',0x25:'CTAID'}[bits(72,8)]
        elif op=='LDC':
            src=();offset=4*bits(40,14)
            if bits(24,8)!=255 or bits(72,8)!=10:raise ValueError('LDC form')
        elif op=='ULDC':src=();offset=(4*bits(40,14),{8:4,10:8}[bits(72,8)])
        elif op=='IMAD':
            src=(a,bits(64,8));offset=('u',b) if bits(0,12)==0xc24 else ('c',4*bits(40,14))
            if bits(72,24)!=(0x0f8e02 if offset[0]=='u' else 0x078e02):raise ValueError('IMAD form')
        elif op=='ISETP':
            src=(a,);dst=None;offset=('u',b) if bits(0,12)==0xc0c else ('c',4*bits(40,14))
            if bits(64,32)!=(0x0bf06070 if offset[0]=='u' else 0x03f06070):raise ValueError('ISETP form')
        elif op=='WIDE':
            if bits(72,24)!=0x078e00:raise ValueError('IMAD.WIDE form')
            if bits(0,12)==0x825:src=(a,bits(64,8),bits(64,8)+1);offset=('imm',bits(32,32))
            else:src=(a,bits(64,8));offset=('c',4*bits(40,14))
        else:src=();dst=None
        if guarded:op='GUARD'
        if bits(105,4)>8 and bits(109,1):raise ValueError(f'undefined stall encoding at {i}')
        out.append(Ins(op,dst,src,neg,offset,bits(105,4),bits(110,3),bits(113,3),bits(116,6)))
        if op=='EXIT':return out
    raise ValueError('no EXIT')

def text(i):
    """Same spelling as nvdisasm with descriptors and reuse flags removed."""
    if i.op in('EXIT','NOP'):return i.op
    if i.op=='GUARD':return '@P0 EXIT'
    if i.op not in TEXT:return f'{i.op} R{i.dst} {i.src} {i.offset}'
    if i.op in('LDG','STG'):
        at=f'[R{i.src[0]}.64'+(f'+0x{i.offset:x}' if i.offset else '')+']'
        return f'LDG.E R{i.dst}, {at}' if i.op=='LDG' else f'STG.E {at}, R{i.src[1]}'
    if i.op=='MOV':return f'MOV R{i.dst}, 0x{i.offset:x}'
    if i.op in('FMIN','FMAX'):return f"FMNMX R{i.dst}, R{i.src[0]}, R{i.src[1]}, {'PT' if i.op=='FMIN' else '!PT'}"
    if i.op=='FFMA':return f'FFMA R{i.dst}, '+', '.join(f'R{r}' for r in i.src)
    return f'{i.op} R{i.dst}, '+', '.join('-'*n+f'R{r}' for n,r in zip(i.neg,i.src))

TEXT={'LDG','STG','FADD','FMUL','FFMA','FMIN','FMAX','MOV'} # the rest have no nvdisasm spelling here

class Terms:
    """Hash-consed expressions: equal id means the same computation."""
    def __init__(self):self.ids={}
    def __call__(self,*key):return self.ids.setdefault(key,len(self.ids))
    def arith(self,op,x,y):return self(op,*sorted((x,y)))   # all of them commute
    def fma(self,x,y,z):return self('FFMA',*sorted((x,y)),z)
    def neg(self,x):return self('neg',x)

def expected(src,terms):
    values=[];out={}
    for line in src.splitlines():
        if line=='arrays':continue
        op,a,*b=line.split()
        if op=='const':
            values.append(terms('const',int(a,16) if a[:2]=='0x' else struct.unpack('<I',struct.pack('<f',float(a)))[0]));continue
        a=int(a)
        if op=='load':values.append(terms('in',a))
        elif op=='store':out[32+a]=values[int(b[0])]
        elif op=='fma':values.append(terms.fma(values[a],*(values[int(i)] for i in b)))
        elif op in('min','max'):values.append(terms.arith('F'+op.upper(),values[a],values[int(b[0])]))
        else:
            x,y=values[a],values[int(b[0])]
            values.append(terms.arith('FMUL' if op=='mul' else 'FADD',x,terms.neg(y) if op=='sub' else y))
    return out

def shape(src):
    """Inputs and outputs of an arrays program, or None."""
    rows=[x.split() for x in src.splitlines()]
    if rows[0]!=['arrays']:return None
    return tuple(1+max([int(r[1]) for r in rows if r[0]==k],default=-1) for k in('load','store'))

def check(ins,terms,load_latency=500,arrays=None,base=0x160):
    """Return (stores, modelled cycles, most loads in flight). Raise on any hazard.

    A loaded register is unusable until an instruction waits on its barrier, however
    long ago the load was issued. load_latency only affects the cycle estimate.
    Registers a memory instruction reads may not be overwritten until it signals having
    read them, or, for a load that signals nothing, until its data has arrived.
    arrays is shape(src), with base the constant-bank offset of the first argument."""
    slot0=0 if arrays else BODY;reading={};uregs={};uready={};guard=None;clock=0 # clock counts only the cycles that are guaranteed, now adds modelled waits
    count=base+8*sum(arrays) if arrays else None
    regs={};ready={};owed={};done={};out={};now=0;peak=0;issued={}
    for n,i in enumerate(ins):
        def fail(why):raise ValueError(f'slot {n+slot0} {text(i)}: {why}')
        for b in range(6):
            if i.wait>>b&1:
                if b in issued and now-issued[b]<2:fail('barrier tested before it is set')
        for b in range(6):
            if i.wait>>b&1:
                now=max(now,done.pop(b,0))
                owed={r:x for r,x in owed.items() if x!=b}
                reading={r:t for r,t in((r,t-{b}) for r,t in reading.items()) if t}
        pair=(i.dst,i.dst+1) if i.op in('WIDE','LDC') else (i.dst,)
        address=(i.src[0]+1,) if arrays and i.op in('LDG','STG') else ()
        for r in pair:
            if r is not None and r in reading:fail(f'R{r} may not have been read yet')
        for r in (*i.src,*address,*pair):
            if r in owed:fail(f'R{r} is still being loaded')
        for r in i.src:
            if (arrays or r!=2) and r not in regs:fail(f'R{r} is undefined')
            if r in ready:
                made,by=ready[r];short=made+latency(by,i.op)-clock
                if short>0:fail(f'R{r} is read {short} cycles early')
        for r in pair:
            # A later write must also land later.
            if r in ready and clock<ready[r][0]+latency(ready[r][1],i.op):fail(f'R{r} is overwritten too soon')
        if not arrays and i.dst in(2,3):fail('address register overwritten')
        if i.op in('LDG','STG'):
            tags={i.read} if i.read<6 else {i.write} if i.op=='LDG' else {'never'}
            for r in (*i.src,i.src[0]+1):reading[r]=reading.get(r,set())|tags
            if i.read<6:issued[i.read]=now;done[i.read]=max(done.get(i.read,0),now+20)
            if arrays:
                if guard is None or clock<guard:fail('access before the bounds check')
                if uregs.get(4)!='descriptor':fail('no descriptor')
                r=i.src[0];where=regs[r]
                if r%2 or regs.get(r+1)!=('high',where) or where[0]!='element' or i.offset:fail('bad address')
                plane=where[1]-base
                if plane%8 or not 0<=plane//8<sum(arrays) or (plane//8<arrays[0])!=(i.op=='LDG'):fail('wrong argument')
                if i.op=='STG' and owed:fail('store before every load has finished')
                i=i._replace(offset=4096*(plane//8+(0 if i.op=='LDG' else 32-arrays[0])))
            elif i.src[0]!=2 or i.offset%4096:fail('bad address')
        if i.op=='LDG':
            if i.write>5:fail('load without a barrier')
            regs[i.dst]=terms('in',i.offset//4096);ready.pop(i.dst,None)
            owed[i.dst]=i.write;done[i.write]=max(done.get(i.write,0),now+load_latency);issued[i.write]=now
            peak=max(peak,len(owed))
        elif i.op=='STG':
            if i.offset//4096 in out:fail('duplicate store')
            out[i.offset//4096]=regs[i.src[1]]
        elif i.op in('FADD','FMUL'):
            x,y=(terms.neg(regs[r]) if s else regs[r] for r,s in zip(i.src,i.neg))
            regs[i.dst]=terms.arith(i.op,x,y);ready[i.dst]=(clock,i.op)
        elif i.op in('FMIN','FMAX','FFMA','MOV'):
            s=[regs[r] for r in i.src]
            regs[i.dst]=terms('const',i.offset) if i.op=='MOV' else terms.fma(*s) if i.op=='FFMA' else terms.arith(i.op,*s)
            ready[i.dst]=(clock,i.op)
        elif i.op=='S2R':
            regs[i.dst]=i.offset;owed[i.dst]=i.write;issued[i.write]=now;done[i.write]=now+50
        elif i.op=='ULDC':
            at,size=i.offset;want={0x118:'descriptor',0x208:'descriptor',0:'NTID',count:'COUNT'}.get(at)
            if want is None or (size==8)!=(want=='descriptor'):fail('unexpected constant')
            uregs[i.dst]=want;uready[i.dst]=clock+4
        elif i.op=='LDC':
            for r in pair:owed[r]=i.write;ready.pop(r,None)
            regs[i.dst]=('pointer',i.offset);regs[i.dst+1]=('high',regs[i.dst])
            issued[i.write]=now;done[i.write]=max(done.get(i.write,0),now+50)
        elif i.op in('IMAD','ISETP'):
            kind,at=i.offset
            if kind=='u' and clock<uready[at]:fail('uniform register is read early')
            other=uregs.get(at) if kind=='u' else {0:'NTID',count:'COUNT'}.get(at)
            if i.op=='IMAD':
                if [regs[r] for r in i.src]+[other]!=['CTAID','TID','NTID']:fail('bad index')
                regs[i.dst]='INDEX';ready[i.dst]=(clock,i.op)
            else:
                if regs[i.src[0]]!='INDEX' or other!='COUNT':fail('bad bound')
                guard=clock+13
        elif i.op=='GUARD':
            if guard is None or clock<guard:fail('predicate is read early')
        elif i.op=='WIDE':
            if regs[i.src[0]]!='INDEX':fail('bad index')
            if i.offset==('imm',4):where=regs[i.src[1]];good=where[0]=='pointer' and regs[i.src[2]]==('high',where)
            else:where=('pointer',i.offset[1]);good=i.offset[0]=='c' and regs[i.src[1]]==terms('const',4)
            if not good:fail('bad address arithmetic')
            regs[i.dst]=('element',where[1]);regs[i.dst+1]=('high',regs[i.dst])
            for r in pair:ready[r]=(clock,i.op)
        elif i.op=='EXIT' and owed:fail('exit with a load outstanding')
        if i.op!='EXIT':now+=i.stall;clock+=i.stall
    return out,now,peak
