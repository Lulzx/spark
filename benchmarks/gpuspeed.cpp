// Spark against NVIDIA's PTX compiler library on one machine: compile time, time to a
// first result, and execution time on large arrays. Results must match bit for bit.
#define main spark_cli
#include "spark.cpp"
#undef main
#include <cuda.h>
#include <cmath>
static void cu(CUresult r){if(r!=CUDA_SUCCESS){const char* m=nullptr;cuGetErrorString(r,&m);throw runtime_error(m?m:"CUDA failure");}}
static double us(Clock::time_point a){return chrono::duration<double,micro>(Clock::now()-a).count();}
static double median(vector<double> v){sort(v.begin(),v.end());return v[v.size()/2];}
int main(int argc,char** argv)try{
    CUdevice device;CUcontext context;CUstream stream;cu(cuInit(0));cu(cuDeviceGet(&device,0));
    int major,minor;cu(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,device));
    cu(cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,device));
    const string sm=to_string(10*major+minor);Pack pack("packs/sm"+sm+".pack");
    cu(cuDevicePrimaryCtxRetain(&context,device));cu(cuCtxSetCurrent(context));cu(cuStreamCreate(&stream,0));
    const size_t n=argc>1?stoul(argv[1]):1u<<24;const unsigned block=256;
    vector<CUdeviceptr> ptr(20);vector<float> host(n);
    for(size_t i=0;i<ptr.size();i++){
        cu(cuMemAlloc(&ptr[i],n*4));
        if(i<12){
            for(size_t j=0;j<n;j++)host[j]=float((j*2654435761u+i*40503u)%100003)/100003-.5f;
            cu(cuMemcpyHtoD(ptr[i],host.data(),n*4));
        }
    }
    cu(cuCtxSynchronize());
    cout<<"program,spark_compile_us,nvidia_compile_us,spark_first_us,nvidia_first_us,spark_run_us,nvidia_run_us\n";
    for(string name:{"add","normalize","polynomial","sum12","outputs8","chain"}){
        auto text=[&](const string& file){auto b=readFile(file);return string(b.begin(),b.end());};
        const string source[2]={text("benchmarks/inputs/"+name+".ir"),text("benchmarks/inputs/"+name+"."+sm+".ptx")};
        Program p(source[0]);
        vector<void*> args;for(int i=0;i<p.inputs;i++)args.push_back(&ptr[i]);
        for(int i=0;i<p.outputs;i++)args.push_back(&ptr[12+i]);
        unsigned count;args.push_back(&count);
        auto run=[&](CUfunction f,size_t m){
            count=m;cu(cuLaunchKernel(f,(m+block-1)/block,1,1,block,1,1,0,stream,args.data(),nullptr));cu(cuStreamSynchronize(stream));
        };
        auto compile=[&](int which){return which?nvcompile(source[1],pack.sm):pack.compile(source[0]);};
        auto load=[&](const Bytes& b,int which,CUmodule& m){
            CUfunction f;cu(cuModuleLoadData(&m,b.data()));cu(cuModuleGetFunction(&f,m,which?"kernel":"kernel_0000"));return f;
        };
        vector<double> compiled[2],first[2],ran[2];CUmodule m[2];CUfunction f[2];
        for(int round=0;round<21;round++)for(int q=0;q<2;q++){ // alternate order, drop round 0
            const int w=(q+round)%2;
            auto a=Clock::now();auto b=compile(w);double c=us(a);
            CUmodule temporary;run(load(b,w,temporary),4096);double t=us(a);
            cu(cuModuleUnload(temporary));
            if(round){compiled[w].push_back(c);first[w].push_back(t);}
        }
        vector<float> result[2];
        for(int w=0;w<2;w++){
            f[w]=load(compile(w),w,m[w]);
            for(int i=0;i<p.outputs;i++)cu(cuMemsetD32(ptr[12+i],0,n));
            run(f[w],n);
            for(int i=0;i<p.outputs;i++){cu(cuMemcpyDtoH(host.data(),ptr[12+i],n*4));result[w].insert(result[w].end(),host.begin(),host.end());}
        }
        if(memcmp(result[0].data(),result[1].data(),result[0].size()*4))throw runtime_error("results differ: "+name);
        for(int round=0;round<101;round++)for(int q=0;q<2;q++){
            const int w=(q+round)%2;auto a=Clock::now();run(f[w],n);if(round)ran[w].push_back(us(a));
        }
        for(auto x:m)cu(cuModuleUnload(x));
        cout<<name<<','<<median(compiled[0])<<','<<median(compiled[1])<<','<<median(first[0])<<','<<median(first[1])<<','<<median(ran[0])<<','<<median(ran[1])<<endl;
    }
    cerr<<"SM "<<sm<<", "<<n<<" elements, all results identical\n";
}catch(const exception& e){cerr<<e.what()<<'\n';return 1;}
