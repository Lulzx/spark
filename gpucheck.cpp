// Optional hardware differential test. Run only with locally built, trusted inputs.
#define main spark_cli
#include "spark.cpp"
#undef main
#include <cuda.h>
#include <cmath>
#include <random>
#include <iomanip>
static void cu(CUresult r){
    if(r!=CUDA_SUCCESS){const char* msg=nullptr;cuGetErrorString(r,&msg);throw runtime_error(msg?msg:"CUDA failure");}
}
static double delta(Clock::time_point a, Clock::time_point b){
    return chrono::duration<double,micro>(b-a).count();
}
// The IR's meaning, computed on the CPU for every element.
static void evaluate(const string& src,vector<float>& data){
    Program p(src);vector<vector<float>> v(p.n,vector<float>(1024));
    for(int i=0;i<p.n;i++){
        auto& o=p.ops[i];const char k=o.kind;const int a=k=='l'||k=='s'?o.imm:o.src[0],b=k=='s'?o.src[0]:o.src[1];
        float constant;memcpy(&constant,&o.imm,4);
        for(int t=0;t<1024;t++){
            if(k=='l')v[i][t]=data[a*1024+t];
            else if(k=='s')data[(32+a)*1024+t]=v[b][t];
            else if(k=='c')v[i][t]=constant;
            else if(k=='f')v[i][t]=fmaf(v[a][t],v[b][t],v[o.src[2]][t]);
            else if(k=='m'||k=='M'){ // the number if one side is NaN, and -0 < +0
                float x=v[a][t],y=v[b][t];
                bool first=isnan(y)||(!isnan(x)&&(x==y?signbit(x)==(k=='m'):(x<y)==(k=='m')));
                v[i][t]=first?x:y;
            }
            else v[i][t]=k=='+'?v[a][t]+v[b][t]:k=='-'?v[a][t]-v[b][t]:v[a][t]*v[b][t];
        }
    }
}
// Usage: gpucheck [EXTRA.ir ...]. Extra programs are checked against the CPU.
int main(int argc,char** argv)try{
    CUdevice device;CUcontext context;CUstream stream;CUdeviceptr ptr;
    cu(cuInit(0));cu(cuDeviceGet(&device,0));
    int maj,minr,drv;
    cu(cuDeviceGetAttribute(&maj,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,device));
    cu(cuDeviceGetAttribute(&minr,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,device));
    cu(cuDriverGetVersion(&drv));
    string sm=to_string(maj*10+minr);
    cerr<<"SM "<<sm<<" CUDA driver "<<drv<<'\n';
    Pack pack("sm"+sm+".pack");check(pack.sm==unsigned(maj*10+minr),"wrong target");
    cu(cuDevicePrimaryCtxRetain(&context,device));cu(cuCtxSetCurrent(context));
    cu(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING));
    constexpr size_t size=40*1024;
    vector<float> data(size);
    mt19937 rng(42);
    for(auto& v:data)v=uniform_real_distribution<float>(-0.12f,0.12f)(rng);
    cu(cuMemAlloc(&ptr,size*sizeof(float)));
    void* args[]={&ptr};
    cout<<"case,backend,compile_us,load_us,lookup_us,launch_us,sync_us,total_us,unload_us\n";
    vector<string> sources;vector<vector<float>> expected;
    for(int k=-3;k<48;k++){
        string id=k<0?"warm":string("k")+(k<10?"0":"")+to_string(k);
        string stem="work/"+sm+"/"+id;
        auto raw=readFile(stem+".ir");string src(raw.begin(),raw.end());
        Bytes ref=readFile(stem+(k<0?".lib":".ref"));
        vector<float> out[2]={vector<float>(size),vector<float>(size)};
        for(int round=0;round<2;round++){
            bool native=(round==0)==(k%2==0);
            cu(cuMemcpyHtoD(ptr,data.data(),size*sizeof(float)));cu(cuCtxSynchronize());
            CUmodule m;CUfunction f;
            auto a=Clock::now();
            Bytes compiled;if(native)compiled=pack.compile(src);
            auto b=Clock::now();
            cu(cuModuleLoadData(&m,native?compiled.data():ref.data()));
            auto c=Clock::now();cu(cuModuleGetFunction(&f,m,"kernel"));
            auto d=Clock::now();cu(cuLaunchKernel(f,1,1,1,1024,1,1,0,stream,args,nullptr));
            auto e=Clock::now();cu(cuStreamSynchronize(stream));
            auto z=Clock::now();cu(cuMemcpyDtoH(out[native].data(),ptr,size*sizeof(float)));
            auto u=Clock::now();cu(cuModuleUnload(m));auto v=Clock::now();
            if(k>=0)cout<<id<<','<<(native?"spark":"prebuilt_reference")<<','<<delta(a,b)<<','<<delta(b,c)<<','<<delta(c,d)<<','<<delta(d,e)<<','<<delta(e,z)<<','<<delta(a,z)<<','<<delta(u,v)<<'\n';
        }
        for(size_t j=0;j<size;j++){
            float a=out[0][j],b=out[1][j];
            if(memcmp(&a,&b,4) && !(isnan(a)&&isnan(b))){
                cerr<<"Mismatch: "<<id<<" float "<<j<<" ref "<<a<<" got "<<b<<'\n';return 1;
            }
        }
        if(k>=0){sources.push_back(src);expected.push_back(out[0]);}
    }
    // The same kernels packed into one cubin. Columns are totals for the whole batch,
    // so divide by the batch size to compare with the single-kernel rows.
    for(size_t n:{1,4,16,48}){
        vector<string_view> batch(sources.begin(),sources.begin()+n);
        cu(cuMemcpyHtoD(ptr,data.data(),size*sizeof(float)));cu(cuCtxSynchronize());
        CUmodule m;vector<CUfunction> fs(n);char name[32];
        auto a=Clock::now();Bytes compiled=pack.compile(batch);
        auto b=Clock::now();cu(cuModuleLoadData(&m,compiled.data()));
        auto c=Clock::now();
        for(size_t k=0;k<n;k++){snprintf(name,sizeof name,"kernel_%04zu",k);cu(cuModuleGetFunction(&fs[k],m,name));}
        auto d=Clock::now();
        for(auto f:fs)cu(cuLaunchKernel(f,1,1,1,1024,1,1,0,stream,args,nullptr));
        auto e=Clock::now();cu(cuStreamSynchronize(stream));
        auto z=Clock::now();
        // Kernels share output planes, so check each one again on fresh data, untimed.
        vector<float> got(size);
        for(size_t k=0;k<n;k++){
            cu(cuMemcpyHtoD(ptr,data.data(),size*sizeof(float)));cu(cuCtxSynchronize()); // the upload may still be in flight
            cu(cuLaunchKernel(fs[k],1,1,1,1024,1,1,0,stream,args,nullptr));cu(cuStreamSynchronize(stream));
            cu(cuMemcpyDtoH(got.data(),ptr,size*sizeof(float)));
            for(size_t j=0;j<size;j++){
                float x=expected[k][j],y=got[j];
                if(memcmp(&x,&y,4)&&!(isnan(x)&&isnan(y))){
                    cerr<<"Mismatch: batch "<<n<<" kernel "<<k<<" float "<<j<<" ref "<<x<<" got "<<y<<'\n';return 1;
                }
            }
        }
        auto u=Clock::now();cu(cuModuleUnload(m));auto v=Clock::now();
        cout<<"batch"<<n<<",spark,"<<delta(a,b)<<','<<delta(b,c)<<','<<delta(c,d)<<','<<delta(d,e)<<','<<delta(e,z)<<','<<delta(a,z)<<','<<delta(u,v)<<'\n';
    }
    if(argc>1){
        vector<string> extra;
        for(int i=1;i<argc;i++){auto b=readFile(argv[i]);extra.emplace_back(b.begin(),b.end());}
        vector<string_view> views(extra.begin(),extra.end());
        CUmodule m;cu(cuModuleLoadData(&m,pack.compile(views).data()));
        for(size_t k=0;k<extra.size();k++){
            char name[32];snprintf(name,sizeof name,"kernel_%04zu",k);CUfunction f;cu(cuModuleGetFunction(&f,m,name));
            vector<float> want=data,got(size);evaluate(extra[k],want);
            cu(cuMemcpyHtoD(ptr,data.data(),size*sizeof(float)));cu(cuCtxSynchronize()); // the upload may still be in flight
            cu(cuLaunchKernel(f,1,1,1,1024,1,1,0,stream,args,nullptr));
            CUresult r=cuStreamSynchronize(stream);
            if(r!=CUDA_SUCCESS){cerr<<"Failed: "<<argv[k+1]<<'\n';cu(r);}
            cu(cuMemcpyDtoH(got.data(),ptr,size*sizeof(float)));
            for(size_t j=0;j<size;j++)if(memcmp(&want[j],&got[j],4)&&!(isnan(want[j])&&isnan(got[j]))){
                cerr<<"Mismatch: "<<argv[k+1]<<" float "<<j<<" want "<<want[j]<<" got "<<got[j]<<'\n';return 1;
            }
        }
        cu(cuModuleUnload(m));cerr<<extra.size()<<" extra programs match the CPU\n";
    }
    cu(cuMemFree(ptr));cu(cuStreamDestroy(stream));cu(cuDevicePrimaryCtxRelease(device));
    cerr<<"48 kernel pairs and 4 batched cubins agreed\n";return 0;
}catch(const exception& e){cerr<<e.what()<<'\n';return 1;}
