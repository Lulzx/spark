"""Decode and check the instruction subset Spark emits, without NVIDIA tools.

decode() is written from the bit layout, not from spark.cpp, and verify.py compares it
with archived nvdisasm output. check() executes the decoded stream symbolically and
enforces register timing, which nvdisasm text and numeric comparison cannot see."""
import struct
from collections import namedtuple
from bootstrap import section
Ins=namedtuple('Ins','op dst src neg offset stall write read wait')
NAMES={0x981:'LDG',0x986:'STG',0x221:'FADD',0x220:'FMUL',0x223:'FFMA',0x209:'FMNMX',0x802:'MOV',0x94d:'EXIT',0x918:'NOP',0x947:'BRA'}
BODY=5          # the address prologue occupies the first five slots
ALU_LATENCY=4   # shortest FADD/FMUL producer->consumer distance seen in ptxas output

def decode(image,kernel='kernel'):
    """Instructions from the end of the prologue through EXIT."""
    code=section(image,'.text.'+kernel)[2];out=[]
    for i in range(16*BODY,len(code),16):
        w=int.from_bytes(code[i:i+16],'little')
        bits=lambda at,n:w>>at&((1<<n)-1)
        op=NAMES.get(bits(0,12))
        if op is None or bits(12,4)!=7:raise ValueError(f'unknown instruction {w:032x} at {i}')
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
        else:src=();dst=None
        out.append(Ins(op,dst,src,neg,offset,bits(105,4),bits(110,3),bits(113,3),bits(116,6)))
        if op=='EXIT':return out
    raise ValueError('no EXIT')

def text(i):
    """Same spelling as nvdisasm with descriptors and reuse flags removed."""
    if i.op in('EXIT','NOP'):return i.op
    if i.op in('LDG','STG'):
        at='[R2.64'+(f'+0x{i.offset:x}' if i.offset else '')+']'
        return f'LDG.E R{i.dst}, {at}' if i.op=='LDG' else f'STG.E {at}, R{i.src[1]}'
    if i.op=='MOV':return f'MOV R{i.dst}, 0x{i.offset:x}'
    if i.op in('FMIN','FMAX'):return f"FMNMX R{i.dst}, R{i.src[0]}, R{i.src[1]}, {'PT' if i.op=='FMIN' else '!PT'}"
    if i.op=='FFMA':return f'FFMA R{i.dst}, '+', '.join(f'R{r}' for r in i.src)
    return f'{i.op} R{i.dst}, '+', '.join('-'*n+f'R{r}' for n,r in zip(i.neg,i.src))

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

def check(ins,terms,load_latency=500):
    """Return (stores, modelled cycles, most loads in flight). Raise on any hazard.

    A loaded register is unusable until an instruction waits on its barrier, however
    long ago the load was issued. load_latency only affects the cycle estimate."""
    regs={};ready={};owed={};done={};out={};now=0;peak=0;issued={}
    for n,i in enumerate(ins):
        def fail(why):raise ValueError(f'slot {n+BODY} {text(i)}: {why}')
        for b in range(6):
            if i.wait>>b&1:
                if b in issued and now-issued[b]<2:fail('barrier tested before it is set')
        for b in range(6):
            if i.wait>>b&1:
                now=max(now,done.pop(b,0))
                owed={r:x for r,x in owed.items() if x!=b}
        for r in (*i.src,i.dst):
            if r in owed:fail(f'R{r} is still being loaded')
        for r in i.src:
            if r!=2 and r not in regs:fail(f'R{r} is undefined')
            if now<ready.get(r,0):fail(f'R{r} is read {ready[r]-now} cycles early')
        if i.dst in(2,3):fail('address register overwritten')
        if i.op in('LDG','STG'):
            if i.src[0]!=2 or i.offset%4096:fail('bad address')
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
            regs[i.dst]=terms.arith(i.op,x,y);ready[i.dst]=now+ALU_LATENCY
        elif i.op in('FMIN','FMAX','FFMA','MOV'):
            s=[regs[r] for r in i.src]
            regs[i.dst]=terms('const',i.offset) if i.op=='MOV' else terms.fma(*s) if i.op=='FFMA' else terms.arith(i.op,*s)
            ready[i.dst]=now+ALU_LATENCY
        elif i.op=='EXIT' and owed:fail('exit with a load outstanding')
        if i.op!='EXIT':now+=i.stall
    return out,now,peak
