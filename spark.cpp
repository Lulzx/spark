// A bounded SSA -> SM80/89/90 native copy-and-patch compiler. C++17, little endian.
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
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
struct Op{char kind; int a,b;};
struct Program {
    array<Op,64> ops{};
    array<int,64> last{};
    int n=0,values=0;
    explicit Program(string_view src){
        auto word=[&](){
            auto a=src.find_first_not_of(" \t\r\n");
            if(a==src.npos){src={};return string_view{};}
            src.remove_prefix(a);
            auto w=src.substr(0,src.find_first_of(" \t\r\n"));
            src.remove_prefix(w.size());return w;
        };
        auto integer=[&](){
            auto w=word();check(!w.empty(),"missing operand");int v;
            auto r=from_chars(w.data(),w.data()+w.size(),v);
            check(r.ec==errc{} && r.ptr==w.data()+w.size() && v>=0,"bad operand");return v;
        };
        auto use=[&](int id){check(id<values,"undefined SSA value");last[id]=n;};
        unsigned stores=0;
        for(;;){
            auto op=word();if(op.empty())break;
            check(n<64,"more than 64 operations");
            int a=integer(),b=0; char k;
            if(op=="store"){
                check(a<8 && !(stores&(1u<<a)),"invalid or duplicate output");
                stores|=1u<<a; b=integer();use(b);k='s';
            }else{
                check(!stores,"stores must be terminal");
                if(op=="load"){check(a<32,"invalid input plane");k='l';}
                else{
                    check(op=="add"||op=="sub"||op=="mul","unknown opcode");
                    k=op=="add"?'+':op=="sub"?'-':'*'; b=integer();use(a);use(b);
                }
                last[n]=n;values++;
            }
            ops[n++]={k,a,b};
        }
        check(stores,"missing store");
    }
    // Would emitting every load first stay within the 28 working registers?
    // Nothing but loads moves, so last[] is valid for either order.
    bool loadsFirstFits()const{
        int live=0,peak=0;
        for(bool loads:{true,false})for(int i=0;i<n;i++){
            auto [k,a,b]=ops[i];
            if((k=='l')!=loads||k=='s')continue;
            if(k!='l')live-=(last[a]==i)+(b!=a&&last[b]==i);
            peak=max(peak,++live);
            if(last[i]==i)live--;
        }
        return peak<=28;
    }
};

struct Pack {
    unsigned sm,start,slots,regA,regB,exitPos;
    Bytes base;
    explicit Pack(const string& path){
        Bytes raw=readFile(path);check(raw.size()>24,"short pack");
        unsigned hdr[6];memcpy(hdr,raw.data(),24);
        sm=hdr[0];start=hdr[1];slots=hdr[2];regA=hdr[3];regB=hdr[4];exitPos=hdr[5];
        base.assign(raw.begin()+24,raw.end());
        check((sm==80||sm==89||sm==90)&&slots>=141&&slots<=256&&
              start+16ull*slots<=base.size()&&regA<base.size()&&regB<base.size()&&
              exitPos+4ull<=base.size(),"invalid pack");
    }
    Bytes compile(string_view src)const{
        Program p(src);
        Bytes out=base;
        auto slot=[&](int i){return out.data()+start+16*i;};
        // Keep the five-instruction thread address prologue and the entry ABI.
        // The seed has a fixed ELF envelope. The executed body has variable length.
        int pc=5;
        auto emit=[&](int stencil){
            check(unsigned(pc)<slots,"text capacity"); auto d=slot(pc++);
            memcpy(d,base.data()+start+16*stencil,16);return d;
        };
        unsigned freeMask=0xfffffff0u; // R0..3 reserved, R2:R3 holds the address
        int reg[64]={}, count=8;
        // Loads overlap. Each one signals a dependency barrier (2..5, as ptxas does)
        // and only an instruction touching its register waits. pend[b] holds the
        // registers still owed by barrier 2+b. Barriers count, so loads may share one.
        unsigned pend[4]={};
        auto drain=[&](unsigned char* d,unsigned regs){
            for(int b=0;b<4;b++)if(pend[b]&regs){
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
        for(int at=0;at<p.n;at++){
            int i=order[at];
            auto [k,a,b]=p.ops[i];
            int ra=k=='l'||k=='s'?0:reg[a], rb=k=='l'?0:reg[b];
            // Retire both inputs after capturing their physical names. An FP32
            // instruction can write one of its own sources on its last use.
            if(k!='s' && k!='l'){
                if(p.last[a]==i) freeMask|=1u<<ra;
                if(p.last[b]==i) freeMask|=1u<<rb;
            }
            int dst=0;
            if(k!='s'){
                check(freeMask!=0,"register pressure exceeds 28 live values");
                dst=__builtin_ctz(freeMask);freeMask&=~(1u<<dst);reg[i]=dst;
                count=max(count,dst+1);
            }
            auto d=emit(k=='l'?5:k=='s'?137:k=='*'?135:k=='-'?136:7);
            if(k=='l'||k=='s'){
                int offset=(a+(k=='s'?32:0))*4096;
                if(k=='l') d[2]=dst;
                else {d[4]=rb;d[13]=0xe8;}
                d[5]=offset;d[6]=offset>>8;d[7]=offset>>16;
            }else{
                d[2]=dst;d[3]=ra;d[4]=rb;
                d[13]=0xec;d[14]=0x0f; // six cycles for producer -> consumer
            }
            // Sources need their data. A destination can also still be owed to an
            // unused load whose register was recycled.
            drain(d,k=='l'?1u<<dst:k=='s'?1u<<rb:1u<<dst|1u<<ra|1u<<rb);
            if(k=='l'){
                int b=0;while(b<3&&pend[b])b++;
                pend[b]|=1u<<dst;
                unsigned bar=(2+b)<<6; // write barrier index, bits 110..112
                d[13]=(d[13]&0x3f)|(bar&0xc0);d[14]=(d[14]&0xfe)|(bar>>8);
            }
            if(k!='s'&&p.last[i]==i)freeMask|=1u<<dst;
        }
        unsigned exitOffset=16*pc;
        drain(emit(138),~0u); // only loads nobody used are still outstanding here
        emit(139);
        while(unsigned(pc)<slots)emit(140);
        memcpy(out.data()+exitPos,&exitOffset,4);
        count=(count+1)&~1;
        out[regA]=out[regB]=count;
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
    check(argc==4||argc==5,"usage: spark PACK INPUT OUTPUT [REPS] (batch reads input/output pairs from stdin)");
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
    if(string(argv[2])=="--batch"){string a,b;while(cin>>a>>b)one(a,b,reps);}
    else one(argv[2],argv[3],reps);
    return 0;
}catch(const exception& e){cerr<<e.what()<<'\n';return 1;}
