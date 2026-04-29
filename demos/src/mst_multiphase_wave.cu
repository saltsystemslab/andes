// Borůvka MST using multi_wave() flow operator
// 4 phases: Reset → FindMin → Merge → Compress(sync)

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <andes/andes.cuh>
#include <andes/core/multi_wave.cuh>
#include <argparse/argparse.hpp>
#include <fstream>
#include <string>
#include <cstring>
#include <vector>
#include <algorithm>
#include <numeric>
#include <gpu_error/progress_bar.cuh>

using namespace andes;

#define TRACK_EDGE_WEIGHTS 1

struct MSTData {
    uint32_t n_verts, n_edges;
    uint32_t* row_offsets; uint32_t* col_indices; uint32_t* weights;
    unsigned long long* col_weight; uint32_t* parent; unsigned long long* min_edge;
    unsigned long long* mst_weight; float* mst_weight_f; uint32_t* mst_edge_count; uint32_t* changed;
};
__device__ MSTData d_mst;

static constexpr uint32_t EDGE_GRAIN=128, COMPRESS_GRAIN=64, MERGE_GRAIN=64, RESET_GRAIN=256;

__device__ __forceinline__ uint32_t find_root(uint32_t* p, uint32_t x) {
    while(true){uint32_t v=p[x];if(v==x)return x;p[x]=p[v];x=p[v];}
}
__device__ __forceinline__ uint32_t find_root_ro(const uint32_t* p, uint32_t x) {
    while(true){uint32_t v=__ldg(&p[x]);if(v==x)return x;x=v;}
}
__device__ __forceinline__ uint32_t find_src(const uint32_t* ro, uint32_t nv, uint32_t ei) {
    uint32_t lo=0,hi=nv;while(lo<hi){uint32_t m=(lo+hi)/2;if(__ldg(&ro[m+1])<=ei)lo=m+1;else hi=m;}return lo;
}
__host__ __device__ uint32_t edge_weight(uint32_t u, uint32_t v) {
    uint32_t lo=min(u,v),hi=max(u,v);return((lo*2654435761u^hi*2246822519u)&0x00FFFFFF)+1;
}

// Phase functors
struct ResetFunc {
    template<typename Ctx> __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t) {
        uint32_t t=ctx.get_task_id(),s=t*RESET_GRAIN,e=min(s+RESET_GRAIN,d_mst.n_verts);
        for(uint32_t v=s;v<e;v++)d_mst.min_edge[v]=ULLONG_MAX;
        if(t==0)*d_mst.changed=0;
        ctx.kill_task(); return wrap();
    }
};
struct FindMinFunc {
    template<typename Ctx> __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t) {
        uint32_t t=ctx.get_task_id(),es=t*EDGE_GRAIN,ee=min(es+EDGE_GRAIN,d_mst.n_edges);
        if(es>=d_mst.n_edges){ctx.kill_task();return wrap();}
        const uint32_t*ro=d_mst.row_offsets;const unsigned long long*cw=d_mst.col_weight;
        uint32_t cs=find_src(ro,d_mst.n_verts,es),cse=__ldg(&ro[cs+1]),cv=__ldg(&d_mst.parent[cs]);
        unsigned long long lm=ULLONG_MAX;
        for(uint32_t e=es;e<ee;e++){
            if(e>=cse){if(lm!=ULLONG_MAX){atomicMin(&d_mst.min_edge[cv],lm);lm=ULLONG_MAX;}
                cs++;while(cs<d_mst.n_verts&&__ldg(&ro[cs])==__ldg(&ro[cs+1]))cs++;
                if(cs>=d_mst.n_verts)break;cse=__ldg(&ro[cs+1]);cv=__ldg(&d_mst.parent[cs]);}
            unsigned long long pk=__ldg(&cw[e]);uint32_t d=(uint32_t)(pk&0xFFFFFFFFULL);
            uint32_t cd=find_root_ro(d_mst.parent,d);if(cv!=cd&&pk<lm)lm=pk;
        }
        if(lm!=ULLONG_MAX)atomicMin(&d_mst.min_edge[cv],lm);
        ctx.kill_task(); return wrap();
    }
};
struct MergeFunc {
    template<typename Ctx> __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t) {
        uint32_t t=ctx.get_task_id(),s=t*MERGE_GRAIN,e=min(s+MERGE_GRAIN,d_mst.n_verts);
        for(uint32_t v=s;v<e;v++){
            if(d_mst.parent[v]!=v)continue;unsigned long long pk=d_mst.min_edge[v];if(pk==ULLONG_MAX)continue;
            uint32_t w=(uint32_t)(pk>>32),o=(uint32_t)(pk&0xFFFFFFFFULL);
            uint32_t rm=find_root(d_mst.parent,v),ro2=find_root(d_mst.parent,o);
            if(rm!=ro2){uint32_t lo=min(rm,ro2),hi=max(rm,ro2);
                if(atomicCAS(&d_mst.parent[hi],hi,lo)==hi){
#if TRACK_EDGE_WEIGHTS
                    atomicAdd(d_mst.mst_weight,(unsigned long long)w);
                    atomicAdd(d_mst.mst_weight_f,__uint_as_float(w));
                    atomicAdd(d_mst.mst_edge_count,1u);
#endif
                    *d_mst.changed=1U;}}
        }
        ctx.kill_task(); return wrap();
    }
};
struct CompressFunc {
    template<typename Ctx> __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t) {
        uint32_t t=ctx.get_task_id(),s=t*COMPRESS_GRAIN,e=min(s+COMPRESS_GRAIN,d_mst.n_verts);
        for(uint32_t v=s;v<e;v++)d_mst.parent[v]=find_root(d_mst.parent,v);
        ctx.kill_task(); return wrap();
    }
};

// Phase selectors
// Use a dummy value of 255 to signal setup phase
// Selectors — each returns its OWN phase's thread count
// ResetSize: sync — checks convergence from previous iteration before starting new one
struct ResetSize { __device__ uint32_t operator()(uint32_t&) {
    return *d_mst.changed ? (d_mst.n_verts+RESET_GRAIN-1)/RESET_GRAIN : 0;
}};
struct FindMinSize { __device__ uint32_t operator()(uint32_t&) { return (d_mst.n_edges+EDGE_GRAIN-1)/EDGE_GRAIN; } };
struct MergeSize { __device__ uint32_t operator()(uint32_t&) { return (d_mst.n_verts+MERGE_GRAIN-1)/MERGE_GRAIN; } };
struct CompressSize { __device__ uint32_t operator()(uint32_t&) { return (d_mst.n_verts+COMPRESS_GRAIN-1)/COMPRESS_GRAIN; } };

// Graph loading
static std::size_t count_lines(std::istream& is) {
    if(!is||is.bad())return 0;auto st=is.rdstate();is.clear();auto p=is.tellg();is.seekg(0);
    size_t c=std::count(std::istreambuf_iterator<char>(is),std::istreambuf_iterator<char>(),'\n');
    is.clear();is.seekg(p);is.setstate(st);return c;
}
MSTData load_snap_graph(const std::string& fn) {
    std::ifstream f(fn);if(!f)throw std::runtime_error("Failed: "+fn);
    uint64_t lc=count_lines(f);struct DE{uint32_t s,d;};std::vector<DE> ed;ed.reserve(lc*2);
    std::string ln;uint32_t u,v,mx=0;gpu_error::progress_bar bar("Load",lc,0.01);
    while(std::getline(f,ln)){bar.increment();if(ln.empty()||ln[0]=='#')continue;
        if(sscanf(ln.c_str(),"%u %u",&u,&v)!=2)continue;if(u==v)continue;
        ed.push_back({u,v});ed.push_back({v,u});mx=std::max(mx,std::max(u,v));}
    std::sort(ed.begin(),ed.end(),[](const DE&a,const DE&b){return a.s<b.s||(a.s==b.s&&a.d<b.d);});
    auto la=std::unique(ed.begin(),ed.end(),[](const DE&a,const DE&b){return a.s==b.s&&a.d==b.d;});
    ed.erase(la,ed.end());uint32_t nv=mx,ne=(uint32_t)ed.size();
    printf("Graph: %u verts, %u edges\n",nv,ne);
    std::vector<uint32_t> hr(nv+1,0),hc(ne),hw(ne);std::vector<unsigned long long> hcw(ne);
    for(uint32_t i=0;i<ne;i++)hr[ed[i].s-1+1]++;
    for(uint32_t i=1;i<=nv;i++)hr[i]+=hr[i-1];
    std::vector<uint32_t> cur(nv,0);
    for(uint32_t i=0;i<ne;i++){uint32_t s=ed[i].s-1,d=ed[i].d-1,p=hr[s]+cur[s]++;
        hc[p]=d;uint32_t w=edge_weight(s,d);hw[p]=w;hcw[p]=((unsigned long long)w<<32)|(unsigned long long)d;}
    MSTData m;m.n_verts=nv;m.n_edges=ne;
    cudaMalloc(&m.row_offsets,(nv+1)*4);cudaMalloc(&m.col_indices,ne*4);cudaMalloc(&m.weights,ne*4);
    cudaMalloc(&m.col_weight,ne*8);cudaMalloc(&m.parent,nv*4);cudaMalloc(&m.min_edge,nv*8);
    cudaMalloc(&m.mst_weight,8);cudaMalloc(&m.mst_weight_f,4);cudaMalloc(&m.mst_edge_count,4);cudaMalloc(&m.changed,4);
    cudaMemcpy(m.row_offsets,hr.data(),(nv+1)*4,cudaMemcpyHostToDevice);
    cudaMemcpy(m.col_indices,hc.data(),ne*4,cudaMemcpyHostToDevice);
    cudaMemcpy(m.weights,hw.data(),ne*4,cudaMemcpyHostToDevice);
    cudaMemcpy(m.col_weight,hcw.data(),ne*8,cudaMemcpyHostToDevice);
    return m;
}

int main(int argc, char** argv) {
    argparse::ArgumentParser prog("mst_multiphase_wave");
    prog.add_argument("--graph_filename","-g").required();
    try{prog.parse_args(argc,argv);}catch(const std::exception&e){std::cerr<<e.what()<<"\n"<<prog;return 1;}

    andes::init_global_allocator(30ULL*1024*1024*1024,42);
    using Exec = Executor<GpuTaskBase*,TestContext>;
    auto* executor = Exec::generate_on_device(32,100'000'000,25'000ULL,16384,128);
    cudaDeviceSynchronize();

    auto mst = load_snap_graph(prog.get<std::string>("--graph_filename"));
    uint32_t nv=mst.n_verts;
    std::vector<uint32_t> hp(nv);std::iota(hp.begin(),hp.end(),0);
    cudaMemcpy(mst.parent,hp.data(),nv*4,cudaMemcpyHostToDevice);
    cudaMemset(mst.mst_weight,0,8);cudaMemset(mst.mst_weight_f,0,4);cudaMemset(mst.mst_edge_count,0,4);
    uint32_t one = 1;
    cudaMemcpy(mst.changed, &one, 4, cudaMemcpyHostToDevice);  // force first iteration
    cudaMemcpyToSymbol(d_mst,&mst,sizeof(MSTData));
    cudaDeviceSynchronize();

    auto mst_flow = flow(executor)
        .multi_wave(
            wave_phase(ResetFunc{}, wave_sync(ResetSize{})),
            wave_phase(FindMinFunc{}, FindMinSize{}),
            wave_phase(MergeFunc{}, MergeSize{}),
            wave_phase(CompressFunc{}, CompressSize{})
        )
        .finalize();

    mst_flow.submit(0U);

    cudaEvent_t start,stop;cudaEventCreate(&start);cudaEventCreate(&stop);
    cudaDeviceSynchronize();cudaEventRecord(start);
    executor->launch_tasks();
    cudaEventRecord(stop);cudaEventSynchronize(stop);
    float ms=0;cudaEventElapsedTime(&ms,start,stop);

    unsigned long long gw;float gwf;uint32_t gec;
    cudaMemcpy(&gw,mst.mst_weight,8,cudaMemcpyDeviceToHost);
    cudaMemcpy(&gwf,mst.mst_weight_f,4,cudaMemcpyDeviceToHost);
    cudaMemcpy(&gec,mst.mst_edge_count,4,cudaMemcpyDeviceToHost);

    printf("\n=== GPU Boruvka MST (multi_wave) ===\n");
    printf("  Vertices: %u\n  Edges: %u\n",nv,mst.n_edges);
    printf("  MST weight: %llu (float: %f)\n",(unsigned long long)gw,gwf);
    printf("  MST edges: %u (expected %u)\n",gec,nv-1);
    printf("  Time: %.3f ms\n",ms);

    cudaEventDestroy(start);cudaEventDestroy(stop);
    cudaFree(mst.row_offsets);cudaFree(mst.col_indices);cudaFree(mst.weights);
    cudaFree(mst.col_weight);cudaFree(mst.parent);cudaFree(mst.min_edge);
    cudaFree(mst.mst_weight);cudaFree(mst.mst_weight_f);cudaFree(mst.mst_edge_count);cudaFree(mst.changed);
    Exec::free_on_device(executor);andes::free_global_allocator();
    return 0;
}
