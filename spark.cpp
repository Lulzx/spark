// A bounded SSA -> SM80/89/90 native copy-and-patch compiler. C++17, little endian.
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef NVPTX
#include <nvPTXCompiler.h>
#endif
using namespace std;
using Bytes=vector<unsigned char>;
using Clock=chrono::steady_clock;
static void check(bool ok,const char* message){if(!ok)throw runtime_error(message);}
static Bytes readFile(const string &path){
    ifstream f(path,ios::binary); check(f.good(),"cannot open input");
    return Bytes(istreambuf_iterator<char>(f),{});
}
static void save(const string& path,const Bytes& bytes){
    ofstream f(path,ios::binary);
    f.write((const char*)bytes.data(),bytes.size()); f.close(); check(f.good(),"write failed");
}
// imm is a load or store plane, or a constant's bits. src holds n value ids.
struct Op{char kind; int n; unsigned imm; int src[3];};
struct Program {
    array<Op,64> ops{};
    array<int,64> last{};
    int n=0,values=0;
    // With a leading "arrays" the kernel takes one pointer per plane and a count.
    bool arrays=false;
    int inputs=0,outputs=0;
    explicit Program(string_view src){
        auto word=[&](){
            auto a=src.find_first_not_of(" \t\r\n");
            if(a==src.npos){src={};return string_view{};}
            src.remove_prefix(a);
            auto w=src.substr(0,src.find_first_of(" \t\r\n"));
            src.remove_prefix(w.size());return w;
        };
        auto number=[&](string_view w){
            check(!w.empty(),"missing operand");int v;
            auto r=from_chars(w.data(),w.data()+w.size(),v);
            check(r.ec==errc{} && r.ptr==w.data()+w.size() && v>=0,"bad operand");return v;
        };
        auto integer=[&](){return number(word());};
        auto constant=[&]()->unsigned{
            auto w=word();check(!w.empty(),"missing operand");
            if(w.substr(0,2)=="0x"){ // raw FP32 bits
                unsigned v=0;auto r=from_chars(w.data()+2,w.data()+w.size(),v,16);
                check(r.ec==errc{} && r.ptr==w.data()+w.size(),"bad constant");return v;
            }
            char text[64],*end;check(w.size()<sizeof text,"bad constant");
            memcpy(text,w.data(),w.size());text[w.size()]=0;
            // strtof would also take hex floats, inf and nan. Those go through 0x bits.
            check(w.find_first_not_of("0123456789+-.eE")==w.npos,"bad constant");
            float f=strtof(text,&end);check(end==text+w.size()&&f-f==0,"bad constant");
            unsigned v;memcpy(&v,&f,4);return v;
        };
        auto use=[&](int id){check(id<values,"undefined SSA value");};
        unsigned stores=0;
        for(;;){
            auto op=word();if(op.empty())break;
            if(op=="arrays"){check(!n&&!arrays,"arrays must come first");arrays=true;continue;}
            check(n<64,"more than 64 operations");
            Op o{};
            auto sources=[&](char k,int count){
                o.kind=k;o.n=count;for(int i=0;i<count;i++){o.src[i]=integer();use(o.src[i]);}
            };
            if(op=="store"){
                o.imm=integer();
                check(o.imm<8 && !(stores&(1u<<o.imm)),"invalid or duplicate output");
                stores|=1u<<o.imm;sources('s',1);outputs=max(outputs,int(o.imm)+1);
            }else{
                check(!stores,"stores must be terminal");
                if(op=="load"){o.kind='l';o.imm=integer();check(o.imm<32,"invalid input plane");inputs=max(inputs,int(o.imm)+1);}
                else if(op=="const"){o.kind='c';o.imm=constant();}
                else if(op=="add")sources('+',2);
                else if(op=="sub")sources('-',2);
                else if(op=="mul")sources('*',2);
                else if(op=="fma")sources('f',3);
                else if(op=="min")sources('m',2);
                else if(op=="max")sources('M',2);
                else check(false,"unknown opcode");
                values++;
            }
            ops[n++]=o;
        }
        check(stores,"missing store");
        // Drop operations no store depends on. An unused load costs a trip to memory.
        bool live[64]={};int to[64],m=0;
        for(int i=n;i--;){
            live[i]|=ops[i].kind=='s';
            if(live[i])for(int j=0;j<ops[i].n;j++)live[ops[i].src[j]]=true;
        }
        for(int i=0;i<n;i++)if(live[i]){
            Op o=ops[i];
            for(int j=0;j<o.n;j++){o.src[j]=to[o.src[j]];last[o.src[j]]=m;}
            to[i]=m;ops[m++]=o;
        }
        n=m;
    }
    // Would emitting every load first stay within the 28 working registers?
    // Nothing but loads moves, so last[] is valid for either order.
    bool loadsFirstFits()const{
        int live=0,peak=0;
        for(bool loads:{true,false})for(int i=0;i<n;i++){
            auto& o=ops[i];
            if((o.kind=='l')!=loads||o.kind=='s')continue;
            for(int j=0;j<o.n;j++){
                bool repeated=false;for(int q=0;q<j;q++)repeated|=o.src[q]==o.src[j];
                live-=!repeated&&last[o.src[j]]==i;
            }
            peak=max(peak,++live);
        }
        return peak<=28;
    }
};

// One kernel's finished instructions, before they are placed in a container.
// pointers is 0 for the fixed-plane ABI. Otherwise the kernel takes that many pointers
// and a 32-bit count, and firstExit is where threads past the count leave.
struct Body{Bytes text;unsigned exit,regs,pointers=0,firstExit=0;};

struct Pack {
    unsigned sm,start,slots,regA,regB,exitPos;
    Bytes base;
    enum{FFMA,MIN,MAX,MOV,TID,CTAID,EXITP,DESC,INDEX,BOUND,WIDE,LDC,ULDC,EXTRAS};
    unsigned char extra[EXTRAS][16];
    static constexpr unsigned CAPACITY=256; // slots, enough for 64 operations in either ABI
    // Seed sections that link() repeats per kernel, and the fields it patches in them.
    Bytes frame,info,kernelInfo,callgraph,action;
    size_t constSize=0,frameExit=0,infoConst=0,infoExit=0;
    explicit Pack(const string& path){
        Bytes raw=readFile(path);check(raw.size()>24+sizeof extra,"short pack");
        unsigned hdr[6];memcpy(hdr,raw.data(),24);
        sm=hdr[0];start=hdr[1];slots=hdr[2];regA=hdr[3];regB=hdr[4];exitPos=hdr[5];
        memcpy(extra,raw.data()+24,sizeof extra);base.assign(raw.begin()+24+sizeof extra,raw.end());
        check((sm==80||sm==89||sm==90)&&slots>=141&&slots<=256&&
              start+16ull*slots<=base.size()&&regA<base.size()&&regB<base.size()&&
              exitPos+4ull<=base.size(),"invalid pack");
        frame=section(".debug_frame");info=section(".nv.info");
        kernelInfo=section(".nv.info.kernel");callgraph=section(".nv.callgraph");
        if(sm<90)action=section(".nv.rel.action");
        constSize=section(".nv.constant0.kernel").size();
        const unsigned seedExit=138*16; // stencil 138 is the seed's EXIT
        unsigned char cbank[]={4,0x0a,8,0},exits[]={4,0x1c,4,0},advance[4];
        unsigned words=seedExit/4;memcpy(advance,&words,4);
        frameExit=find(frame,advance,0x54);
        infoConst=find(kernelInfo,cbank,0)+4;infoExit=find(kernelInfo,exits,0)+4;
        check(info.size()==36,"unfamiliar .nv.info");
    }
    static size_t find(const Bytes& in,const unsigned char(&key)[4],size_t from){
        check(from<=in.size(),"unfamiliar seed");
        auto at=search(in.begin()+from,in.end(),key,key+4);
        check(in.end()-at>=8||(at!=in.end()&&from),"unfamiliar seed");return at-in.begin();
    }
    Bytes section(const string& name)const{
        auto get=[&](size_t at,auto& v){check(at+sizeof v<=base.size(),"bad seed ELF");memcpy(&v,base.data()+at,sizeof v);};
        uint64_t headers,names,at,size;uint16_t n,strings;uint32_t label;
        get(40,headers);get(60,n);get(62,strings);get(headers+64*strings+24,names);
        for(int i=0;i<n;i++){
            get(headers+64*i,label);get(headers+64*i+24,at);get(headers+64*i+32,size);
            check(names+label+name.size()<base.size(),"bad seed ELF");
            if(memcmp(base.data()+names+label,name.c_str(),name.size()+1))continue;
            check(at+size<=base.size(),"bad seed ELF");
            return Bytes(base.begin()+at,base.begin()+at+size);
        }
        throw runtime_error("seed lacks "+name);
    }
    // Emit prologue, body, EXIT and the trailing self-branch at text, which has room
    // for CAPACITY slots. Returns the slot of EXIT and fills in everything but the text.
    int emitBody(const Program& p,unsigned char* text,Body& meta)const{
        int pc=0;
        auto emit=[&](int stencil){
            check(unsigned(pc)<CAPACITY,"text capacity"); auto d=text+16*pc++;
            memcpy(d,base.data()+start+16*stencil,16);return d;
        };
        const bool hopper=sm>=90;
        const unsigned parameters=hopper?0x210:0x160;
        // An instruction from the extra templates with its scheduling: cycles to the next
        // one, the barriers it signals on writing and on having read (7 is none), waits.
        auto make=[&](int which,unsigned stall,unsigned write=7,unsigned read=7,unsigned wait=0){
            auto d=emit(140);memcpy(d,extra[which],16);schedule(d,stall,write,read,wait);return d;
        };
        auto constant=[](unsigned char* d,unsigned offset){d[5]=offset/4;d[6]=offset/4>>8;};
        if(!p.arrays){memcpy(text,base.data()+start,16*5);pc=5;} // thread address prologue
        else{
            // R0 = ctaid.x * ntid.x + tid.x, and leave if it is not below the count.
            meta.pointers=p.inputs+p.outputs;
            const unsigned count=parameters+8*meta.pointers;
            make(DESC,9);
            if(hopper){auto d=make(ULDC,2);d[2]=6;d=make(ULDC,4);d[2]=7;constant(d,count);}
            else{auto d=make(MOV,2);d[2]=1;d[4]=4;} // R1 = 4, the element size
            make(TID,4,1)[2]=0;make(CTAID,2,1)[2]=2;
            auto d=make(INDEX,5,7,7,2);d[2]=0;d[3]=2;d[8]=0;if(hopper)d[4]=6;
            d=make(BOUND,13);d[3]=0;if(hopper)d[4]=7;else constant(d,count);
            meta.firstExit=16*pc;make(EXITP,5);
        }
        unsigned freeMask=0xfffffff0u; // R0..3 reserved, R2:R3 holds the address
        int reg[64]={}, count=6; // the prologue uses up to R5
        // Loads overlap. Each one signals a dependency barrier (2..5, as ptxas does)
        // and only an instruction touching its register waits. pend[b] holds the
        // registers still owed by barrier 2+b. Barriers count, so loads may share one.
        unsigned pend[4]={};
        // Memory instructions read their registers late. In the arrays ABI each signals
        // barrier 0 once it has, and whoever overwrites one of those registers waits.
        unsigned unread=0;
        auto drain=[&](unsigned char* d,unsigned reads,unsigned writes){
            if(unread&writes){d[14]|=1u<<4;unread=0;}
            for(int b=0;b<4;b++)if(pend[b]&(reads|writes)){
                unsigned bit=1u<<(6+b); // wait mask starts at bit 116, d[14] bit 4
                d[14]|=bit;d[15]|=bit>>8;pend[b]=0;
            }
        };
        // Loads read planes no store can write, so they may all start up front.
        int order[64],m=0;
        if(p.loadsFirstFits()){
            for(int i=0;i<p.n;i++)if(p.ops[i].kind=='l')order[m++]=i;
            for(int i=0;i<p.n;i++)if(p.ops[i].kind!='l')order[m++]=i;
        }else for(;m<p.n;m++)order[m]=m;
        auto signal=[&](unsigned regs){ // the barrier for a load that will fill regs
            int b=0;while(b<3&&pend[b])b++;
            pend[b]|=regs;return 2+b;
        };
        // Arrays ABI: emit the run of loads or stores starting at order[at]. Addresses go
        // to register pairs that are free and idle, so the run overlaps. With none left,
        // R2:R3 serves one access at a time.
        auto run=[&](int at){
            const char k=p.ops[order[at]].kind;
            int pair[64],g=0;
            for(;at+g<p.n&&p.ops[order[at+g]].kind==k;g++){
                unsigned idle=freeMask&~(unread|pend[0]|pend[1]|pend[2]|pend[3]);
                idle&=idle>>1&0x55555555u;
                if(!idle)break;
                pair[g]=__builtin_ctz(idle);freeMask&=~(3u<<pair[g]);count=max(count,pair[g]+2);
            }
            if(!g){pair[0]=2;g=1;}
            // An output may be the same array as an input, so finish every load first.
            const unsigned before=k=='s'?~0u:0;
            auto parameter=[&](int j){
                auto& o=p.ops[order[at+j]];return parameters+8*(o.imm+(k=='s'?p.inputs:0));
            };
            if(hopper)for(int j=0;j<g;j++){
                auto d=make(LDC,j==g-1?4:2,1);d[2]=pair[j];constant(d,parameter(j));
                drain(d,before,3u<<pair[j]);
            }
            for(int j=0;j<g;j++){
                auto d=make(WIDE,j==g-1?6:2,7,7,hopper&&!j?2:0);d[2]=pair[j];d[3]=0;
                if(hopper)d[8]=pair[j];
                else{d[8]=1;constant(d,parameter(j));drain(d,before,3u<<pair[j]);}
            }
            for(int j=0;j<g;j++){
                const int i=order[at+j];auto& o=p.ops[i];
                auto d=emit(k=='l'?5:137);d[3]=pair[j];d[5]=d[6]=d[7]=0;
                if(k=='l'){
                    int dst=pair[j];
                    if(dst==2){
                        check(freeMask!=0,"register pressure exceeds 28 live values");
                        unsigned idle=freeMask&~(unread|pend[0]|pend[1]|pend[2]|pend[3]);
                        dst=__builtin_ctz(idle?idle:freeMask);freeMask&=~(1u<<dst);
                        count=max(count,dst+1);
                    }
                    d[2]=dst;reg[i]=dst;
                    schedule(d,4,7,0,0);drain(d,0,1u<<dst);
                    unsigned bar=signal(1u<<dst)<<6;d[13]=(d[13]&0x3f)|(bar&0xc0);d[14]=(d[14]&0xfe)|(bar>>8);
                    unread|=3u<<pair[j];
                }else{
                    d[4]=reg[o.src[0]];schedule(d,4,7,0,0);
                    unread|=3u<<pair[j]|1u<<d[4];
                }
            }
            for(int j=0;j<g;j++)if(pair[j]!=2)freeMask|=(k=='l'?2u:3u)<<pair[j];
            return g;
        };
        // Arithmetic has a fixed latency: four cycles to a reader in the same unit, five to
        // one in another. Each instruction is emitted with six, and the next arithmetic
        // instruction shortens that to what its own operands need.
        enum{FP,OTHER};
        unsigned char* last=nullptr;int lastUnit=FP,clock=0,ready[2][32]={};
        for(int at=0;at<p.n;at++){
            const int i=order[at];
            if(p.ops[i].kind=='l'||p.ops[i].kind=='s')last=nullptr;
            if(p.arrays&&(p.ops[i].kind=='l'||p.ops[i].kind=='s')){at+=run(at)-1;continue;}
            auto& o=p.ops[i];const char k=o.kind;
            int from[3];unsigned reads=0,writes=0;
            for(int j=0;j<o.n;j++){from[j]=reg[o.src[j]];reads|=1u<<from[j];}
            // Retire the inputs after capturing their physical names. An FP32
            // instruction can write one of its own sources on its last use.
            if(k!='s')for(int j=0;j<o.n;j++)if(p.last[o.src[j]]==i)freeMask|=1u<<from[j];
            int dst=0;
            if(k!='s'){
                check(freeMask!=0,"register pressure exceeds 28 live values");
                dst=__builtin_ctz(freeMask);freeMask&=~(1u<<dst);reg[i]=dst;
                count=max(count,dst+1);writes=1u<<dst;
            }
            auto d=emit(k=='l'?5:k=='s'?137:k=='*'?135:k=='-'?136:7);
            if(k=='f'||k=='m'||k=='M'||k=='c')memcpy(d,extra[k=='f'?0:k=='m'?1:k=='M'?2:3],16);
            if(k=='l'||k=='s'){
                int offset=(o.imm+(k=='s'?32:0))*4096;
                if(k=='l') d[2]=dst;
                else {d[4]=from[0];d[13]=0xe8;}
                d[5]=offset;d[6]=offset>>8;d[7]=offset>>16;
            }else{
                d[2]=dst;
                if(k=='c')memcpy(d+4,&o.imm,4);else{d[3]=from[0];d[4]=from[1];}
                if(k=='f')d[8]=from[2];
                d[13]=0xcc;d[14]=0x0f;d[15]=0;
                const int unit=k=='m'||k=='M'||k=='c'?OTHER:FP;
                if(last){
                    int gap=sm>80&&unit==FP&&lastUnit==FP?1:2; // closest ptxas issues them
                    for(unsigned m=reads|writes;m;m&=m-1)gap=max(gap,ready[unit][__builtin_ctz(m)]-clock);
                    last[13]=(last[13]&~0x3e)|gap<<1|(gap<3)<<5; // the top bit is a hint ptxas gives for short waits
                    clock+=gap;
                }else{clock=0;memset(ready,0,sizeof ready);} // six cycles cover every result so far
                ready[unit][dst]=clock+(k=='c'?5:4);ready[!unit][dst]=clock+5;
                last=d;lastUnit=unit;
            }
            // Sources need their data.
            drain(d,reads,writes);
            if(k=='l'){
                unsigned bar=signal(1u<<dst)<<6; // write barrier index, bits 110..112
                d[13]=(d[13]&0x3f)|(bar&0xc0);d[14]=(d[14]&0xfe)|(bar>>8);
            }
        }
        emit(138);
        emit(139);
        // The hardware keeps two registers of the allocation for itself. ptxas always
        // declares them, and without them the top registers are illegal to touch.
        meta.regs=count+2;meta.exit=16*(pc-2);
        return pc-2;
    }
    static void schedule(unsigned char* d,unsigned stall,unsigned write,unsigned read,unsigned wait){
        // The bit after the stall count is a scheduling hint. Together with a stall over
        // eight it is an undefined encoding, and the GPU does not wait.
        const unsigned brief=stall<=8;
        uint32_t w;memcpy(&w,d+12,4);
        w=(w&0x1ff)|(stall|brief<<4|write<<5|read<<8|wait<<11)<<9;memcpy(d+12,&w,4);
    }
    void nops(unsigned char* text,int from,int to)const{
        for(;from<to;from++)memcpy(text+16*from,base.data()+start+16*140,16);
    }
    // One kernel. In the fixed-plane ABI it is named "kernel" and uses the seed's own
    // fixed-size container. An arrays kernel is linked like a batch, as kernel_0000.
    Bytes compile(string_view src)const{
        Program p(src);
        if(p.arrays)return compile(vector<string_view>{src});
        Bytes out=base;Body meta;unsigned char text[16*CAPACITY];
        int exit=emitBody(p,text,meta);const unsigned regs=meta.regs;
        check(unsigned(exit)+2<=slots,"text capacity");
        memcpy(out.data()+start,text,16*(exit+2));
        nops(out.data()+start,exit+2,slots);
        unsigned exitOffset=16*exit;
        memcpy(out.data()+exitPos,&exitOffset,4);
        out[regA]=out[regB]=regs;
        return out;
    }
    // Many kernels in one cubin, named kernel_0000, kernel_0001, ... in input order.
    Bytes compile(const vector<string_view>& sources)const{
        vector<Body> bodies;bodies.reserve(sources.size());
        vector<unsigned char> text(16*CAPACITY);
        for(auto src:sources){
            Body meta;int exit=emitBody(Program(src),text.data(),meta);
            int end=(exit+2+8+7)&~7; // ptxas leaves at least 8 NOPs, then aligns to 128 bytes
            check(unsigned(end)<=CAPACITY,"text capacity");
            nops(text.data(),exit+2,end);
            meta.text.assign(text.begin(),text.begin()+16*end);bodies.push_back(std::move(meta));
        }
        return link(bodies);
    }
    // .nv.info.KERNEL for the arrays ABI, in the attribute order ptxas uses.
    Bytes argumentInfo(const Body& b,unsigned constant)const{
        Bytes out;
        auto put=[&](auto v){auto c=(const unsigned char*)&v;out.insert(out.end(),c,c+sizeof v);};
        const uint16_t size=8*b.pointers+4;const bool hopper=sm>=90;
        put(0x00043704u);put(0x81u);
        if(sm==80)put(0x00003501u);
        auto block=[&]{put(0x00080a04u);put(constant);put(uint16_t(hopper?0x210:0x160));put(size);};
        auto total=[&]{put(uint16_t(0x1903));put(size);};
        if(!hopper){block();total();}
        for(unsigned i=b.pointers+1;i--;){ // ordinal, offset, size
            put(0x000c1704u);put(0u);put(uint16_t(i));put(uint16_t(8*i));
            put(i==b.pointers?0x0011f000u:0x0021f000u);
        }
        if(hopper)put(0x00005003u);
        put(0x00ff1b03u);put(0x00081c04u);put(b.firstExit);put(b.exit);
        if(hopper){total();block();put(0x00043604u);put(8u);}
        return out;
    }
    // Build the container ptxas would: given ptxas's own instructions this returns
    // ptxas's file byte for byte (linkcheck.cpp), including its reversed kernel order.
    Bytes link(const vector<Body>& bodies)const{
        const unsigned n=bodies.size();const bool hopper=sm>=90;
        check(n>=1&&n<=9999,"a cubin holds 1 to 9999 kernels");
        // Section and symbol numbering. p counts kernels in file order.
        const unsigned graphS=6+n,relS=hopper?7+n:8+n,textS=hopper?8+n:9+2*n,
                       sharedS=8+2*n,constS=hopper?9+2*n:9+n,sections=9+3*n;
        const unsigned frameY=hopper?n+3:2*n+1,funcY=hopper?n+5:2*n+4,
                       symbols=(hopper?2*n+5:2*n+4)+n;
        auto constY=[&](unsigned p){return hopper?2*n+5+p:2+2*p;};
        size_t code=0;for(auto& b:bodies)code+=b.text.size();
        Bytes out;
        out.reserve(2048+code+n*(1024+constSize+frame.size()+kernelInfo.size()));
        auto raw=[&](const void* d,size_t k){auto c=(const unsigned char*)d;out.insert(out.end(),c,c+k);};
        auto put=[&](size_t at,auto v){memcpy(out.data()+at,&v,sizeof v);};
        auto align=[&](size_t a){out.resize((out.size()+a-1)/a*a);};
        struct Header{uint32_t name,type;uint64_t flags,addr,offset,size;uint32_t link,info;uint64_t align,entry;};
        struct Symbol{uint32_t name;uint8_t info,other;uint16_t section;uint64_t value,size;};
        struct Segment{uint32_t type,flags;uint64_t offset,va,pa,file,memory,align;};
        static_assert(sizeof(Header)==64&&sizeof(Symbol)==24&&sizeof(Segment)==56);
        vector<Header> sh(sections);vector<Symbol> sy(symbols);
        raw(base.data(),64);

        // String tables. Both list every name ptxas considers, used or not.
        size_t table=0;
        auto str=[&](const char* s){uint32_t at=out.size()-table;raw(s,strlen(s)+1);return at;};
        vector<array<char,12>> names(n);
        for(unsigned p=0;p<n;p++)snprintf(names[p].data(),12,"kernel_%04u",(n-1-p)%10000);
        auto of=[&](const char* prefix,unsigned p){
            uint32_t at=out.size()-table;raw(prefix,strlen(prefix));raw(names[p].data(),12);return at;
        };
        auto open=[&](unsigned i,uint32_t type,uint64_t flags,uint64_t a,uint32_t link,uint32_t info,uint64_t entry){
            align(a);auto& h=sh[i];h.type=type;h.flags=flags;h.offset=out.size();h.link=link;h.info=info;h.align=a;h.entry=entry;
        };
        auto close=[&](unsigned i){sh[i].size=out.size()-sh[i].offset;};
        for(int t:{1,2}){
            const bool symbolNames=t==2;
            open(t,3,0,1,0,0,0);table=out.size();
            str("");uint32_t at[3];
            at[0]=str(".shstrtab");at[1]=str(".strtab");at[2]=str(".symtab");str(".symtab_shndx");
            uint32_t infoName=str(".nv.info");
            if(!symbolNames){for(int i=0;i<3;i++)sh[1+i].name=at[i];sh[5].name=infoName;}
            auto constName=[&](unsigned p){
                auto x=of(".nv.constant0.",p);
                if(symbolNames)sy[constY(p)].name=x;else sh[constS+p].name=x;
            };
            for(unsigned p=0;p<n;p++){
                auto x=of(".text.",p);
                if(symbolNames)sy[hopper?(p?3+p:1):1+2*p].name=x;else sh[textS+p].name=x;
                x=of(".nv.info.",p);if(!symbolNames)sh[6+p].name=x;
                of(".nv.shared.",p);
                if(!hopper){
                    if(symbolNames){of(".rel.nv.constant0.",p);constName(p);}
                    else{constName(p);of(".rel.nv.constant0.",p);}
                }else if(!p){
                    if(symbolNames)sy[2].name=str(".nv.reservedSmem.offset0");
                    x=str(".nv.shared.reserved.0");
                    if(symbolNames)sy[3].name=str("__nv_reservedSMEM_offset_0_alias");else sh[sharedS].name=x;
                }
            }
            auto frameName=str(".debug_frame"),rel=str(".rel.debug_frame"),rela=str(".rela.debug_frame"),graph=str(".nv.callgraph");
            str(".nv.prototype");
            uint32_t act=hopper?0:str(".nv.rel.action");
            if(symbolNames){
                sy[frameY].name=frameName;sy[frameY+1].name=graph;if(!hopper)sy[frameY+2].name=act;
                for(unsigned p=0;p<n;p++)sy[funcY+p].name=of("",p);
            }else{
                sh[4].name=frameName;sh[graphS].name=graph;sh[relS].name=hopper?rela:rel;
                if(!hopper)sh[7+n].name=act;
            }
            if(hopper)for(unsigned p=0;p<n;p++)constName(p);
            close(t);
            if(hopper&&!symbolNames)out.resize(out.size()+14+29*n); // slack ptxas leaves here
        }

        auto local=[&](unsigned i,unsigned section){sy[i].info=3;sy[i].section=section;};
        for(unsigned p=0;p<n;p++){
            local(hopper?(p?3+p:1):1+2*p,textS+p);local(constY(p),constS+p);
            auto& f=sy[funcY+p];f.info=0x12;f.other=0x10;f.section=textS+p;f.size=bodies[n-1-p].text.size();
        }
        local(frameY,4);local(frameY+1,graphS);
        if(hopper){sy[2].info=0x21;sy[2].size=4;sy[3].info=0x20;sy[3].other=0xa0;sy[3].section=sharedS;}
        else local(frameY+2,7+n);
        open(3,2,0,8,2,funcY,24);raw(sy.data(),24*symbols);close(3);

        open(4,1,0,1,0,0,0);
        for(unsigned p=0;p<n;p++){
            auto& b=bodies[n-1-p];size_t at=out.size();raw(frame.data(),frame.size());
            put(at+0x3c,uint64_t(p*frame.size())); // FDE -> its CIE
            put(at+0x4c,uint64_t(b.text.size()));
            if(!b.pointers)put(at+frameExit,uint32_t(b.exit/4));
            else if(!hopper){ // call frame notes for debuggers: first exit, then last
                put(at+frameExit,uint32_t(b.firstExit/4));
                put(at+frameExit+11,uint32_t((b.exit-b.firstExit-16)/4));
            }else{
                const unsigned char notes[20]={4,0,0,0,0,0x0c,0x81,0x80,0x80,0x28,0,4};
                memcpy(out.data()+at+0x54,notes,20);
                put(at+0x55,uint32_t(b.firstExit/4+4));put(at+0x60,uint32_t((b.exit-b.firstExit-16)/4));
            }
        }
        close(4);
        open(5,0x70000000,0,4,3,0,0);
        for(unsigned p=n;p--;){ // register count, frame size
            size_t at=out.size();raw(info.data(),24);
            put(at+4,funcY+p);put(at+8,uint32_t(bodies[n-1-p].regs));put(at+16,funcY+p);
        }
        for(unsigned p=0;p<n;p++){size_t at=out.size();raw(info.data()+24,12);put(at+4,funcY+p);} // minimum stack
        close(5);
        for(unsigned p=0;p<n;p++){
            open(6+p,0x70000000,0x40,4,3,textS+p,0);
            auto& b=bodies[n-1-p];
            if(b.pointers){auto local=argumentInfo(b,constY(p));raw(local.data(),local.size());}
            else{
                size_t at=out.size();raw(kernelInfo.data(),kernelInfo.size());
                put(at+infoConst,constY(p));put(at+infoExit,uint32_t(b.exit));
            }
            close(6+p);
        }
        open(graphS,0x70000001,0,4,3,0,8);raw(callgraph.data(),callgraph.size());close(graphS);
        if(!hopper){open(7+n,0x7000000b,0,8,0,0,8);raw(action.data(),action.size());close(7+n);}
        open(relS,hopper?4:9,0x40,8,3,4,hopper?24:16);
        for(unsigned p=n;p--;){
            uint64_t rel[3]={p*frame.size()+0x44,uint64_t(funcY+p)<<32|2,0};raw(rel,hopper?24:16);
        }
        close(relS);
        auto constants=[&]{for(unsigned p=0;p<n;p++){
            open(constS+p,1,0x42,4,0,textS+p,0);
            auto& b=bodies[n-1-p];
            out.resize(out.size()+(b.pointers?(hopper?0x210:0x160)+8*b.pointers+4:constSize));close(constS+p);
        }};
        if(!hopper)constants();
        for(unsigned p=0;p<n;p++){
            auto& b=bodies[n-1-p];
            open(textS+p,1,6,128,3,(hopper?0:b.regs<<24)|(funcY+p),0);raw(b.text.data(),b.text.size());close(textS+p);
        }
        if(hopper){open(sharedS,8,3,1,0,0,0);constants();}

        align(8);
        uint64_t headers=out.size(),segments=headers+64*sections;
        auto first=[&](unsigned i){return sh[i].offset;};
        auto end=[&](unsigned i){return sh[i].offset+sh[i].size;};
        vector<Segment> ph;
        auto segment=[&](uint32_t type,uint32_t flags,uint64_t at,uint64_t size){ph.push_back({type,flags,at,0,0,size,size,8});};
        const uint64_t phSize=56*(hopper?5:3);
        segment(6,hopper?4:5,segments,phSize);
        if(hopper){
            segment(1,4,segments,phSize);segment(1,5,first(textS),end(textS+n-1)-first(textS));
            segment(1,6,first(sharedS),0);segment(1,4,first(constS),end(constS+n-1)-first(constS));
        }else{segment(1,5,first(constS),end(textS+n-1)-first(constS));segment(1,5,segments,phSize);}
        raw(sh.data(),64*sections);raw(ph.data(),phSize);
        put(32,segments);put(40,headers);put(60,uint16_t(sections));
        return out;
    }
};
#ifdef NVPTX
static Bytes nvcompile(string_view src,unsigned sm){
    nvPTXCompilerHandle h;
    check(nvPTXCompilerCreate(&h,src.size(),src.data())==NVPTXCOMPILE_SUCCESS,"nv create");
    string arch="--gpu-name=sm_"+to_string(sm);
    const char* opts[]={arch.c_str(),"-O3"};
    check(nvPTXCompilerCompile(h,2,opts)==NVPTXCOMPILE_SUCCESS,"nv compile");
    size_t sz=0;
    check(nvPTXCompilerGetCompiledProgramSize(h,&sz)==NVPTXCOMPILE_SUCCESS,"nv size");
    Bytes image(sz);
    check(nvPTXCompilerGetCompiledProgram(h,image.data())==NVPTXCOMPILE_SUCCESS,"nv image");
    nvPTXCompilerDestroy(&h);
    return image;
}
#endif
int main(int argc,char**argv)try{
    check(argc==4||argc==5,"usage: spark PACK INPUT OUTPUT [REPS]\n"
          "       spark PACK --batch - [REPS]      input/output path pairs on stdin\n"
          "       spark PACK --link OUTPUT [REPS]  input paths on stdin, one cubin with kernel_0000...");
    Pack pack(argv[1]);
    auto one=[&](string in,string out,int reps){
        auto input=readFile(in);string src(input.begin(),input.end());Bytes image;
        check(reps>=1&&reps<=10000,"invalid repetition count");
        for(int i=0;i<reps;i++){
            auto t=Clock::now();
#ifdef NVPTX
            auto b=nvcompile(src,pack.sm);
#else
            auto b=pack.compile(src);
#endif
            auto ns=chrono::duration_cast<chrono::nanoseconds>(Clock::now()-t).count();
            if(i)check(image==b,"inconsistent image");
            image=std::move(b);
            cout<<in<<','<<i<<','<<ns<<','<<image.size()<<'\n';
        }
        save(out,image);
    };
    int reps=argc==5?stoi(argv[4]):1;
#ifndef NVPTX
    if(string(argv[2])=="--link"){
        vector<string> texts;string path;
        while(cin>>path){auto b=readFile(path);texts.emplace_back(b.begin(),b.end());}
        vector<string_view> sources(texts.begin(),texts.end());Bytes image;
        check(reps>=1&&reps<=10000,"invalid repetition count");
        for(int i=0;i<reps;i++){
            auto t=Clock::now();
            auto b=pack.compile(sources);
            auto ns=chrono::duration_cast<chrono::nanoseconds>(Clock::now()-t).count();
            if(i)check(image==b,"inconsistent image");
            image=std::move(b);
            cout<<sources.size()<<" kernels,"<<i<<','<<ns<<','<<image.size()<<'\n';
        }
        save(argv[3],image);return 0;
    }
#endif
    if(string(argv[2])=="--batch"){string a,b;while(cin>>a>>b)one(a,b,reps);}
    else one(argv[2],argv[3],reps);
    return 0;
}catch(const exception& e){cerr<<e.what()<<'\n';return 1;}
