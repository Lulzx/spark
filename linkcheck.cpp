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
            uint32_t exit;memcpy(&exit,local.data()+pack.infoExit,4);
            bodies.push_back({text,exit,ref.section(".nv.info")[24*k+8]});
        }
        auto built=pack.link(bodies);
        if(built!=ref.base){
            size_t i=0;while(i<min(built.size(),ref.base.size())&&built[i]==ref.base[i])i++;
            cerr<<argv[a]<<": differs at byte "<<i<<", sizes "<<built.size()<<' '<<ref.base.size()<<'\n';return 1;
        }
        cout<<"PASS: "<<argv[a]<<" rebuilt exactly, "<<bodies.size()<<" kernels, "<<built.size()<<" bytes\n";
    }
}catch(const exception& e){cerr<<e.what()<<'\n';return 1;}
