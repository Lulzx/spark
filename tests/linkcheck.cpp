// Rebuild a ptxas multi-kernel cubin from its own instructions and compare every byte.
#define main spark_cli
#include "spark.cpp"
#undef main
int main(int argc,char** argv)try{
    check(argc>=3,"usage: linkcheck PACK REFERENCE...");
    const Pack pack(argv[1]);
    for(int a=2;a<argc;a++){
        Pack ref=pack;ref.base=readFile(argv[a]); // borrow the section reader
        vector<Body> bodies;
        uint16_t sections;memcpy(&sections,ref.base.data()+60,2);
        for(int k=0;k<(sections-9)/3;k++){
            char name[16];snprintf(name,sizeof name,"kernel_%04d",k);
            auto text=ref.section(string(".text.")+name),local=ref.section(string(".nv.info.")+name);
            Body b;b.text=text;b.regs=ref.section(".nv.info")[24*k+8];
            // Walk the attributes. Two exits mean the arrays ABI.
            for(size_t i=0;i+4<=local.size();){
                uint16_t v;memcpy(&v,&local[i+2],2);
                if(local[i]==4&&local[i+1]==0x1c){
                    memcpy(&b.exit,&local[i+v],4);
                    if(v==8){memcpy(&b.firstExit,&local[i+4],4);b.pointers=ref.section(string(".nv.constant0.")+name).size();}
                }
                i+=4+(local[i]==4?v:0);
            }
            if(b.pointers)b.pointers=(b.pointers-(pack.sm>=90?0x210:0x160)-4)/8;
            bodies.push_back(b);
        }
        auto built=pack.link(bodies);
        if(built!=ref.base){
            size_t i=0;while(i<min(built.size(),ref.base.size())&&built[i]==ref.base[i])i++;
            cerr<<argv[a]<<": differs at byte "<<i<<", sizes "<<built.size()<<' '<<ref.base.size()<<'\n';return 1;
        }
        cout<<"PASS: "<<argv[a]<<" rebuilt exactly, "<<bodies.size()<<" kernels, "<<built.size()<<" bytes\n";
    }
}catch(const exception& e){cerr<<e.what()<<'\n';return 1;}
