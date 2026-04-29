// miniWeather using multi_wave — 24 phases per timestep, no executor round-trip
// Each raw CUDA kernel becomes a wave phase functor.

#define ANDES_ONE_TASK_KERNEL 1

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <andes/andes.cuh>
#include <andes/core/multi_wave.cuh>
#include "miniweather_const.h"

using namespace andes;

struct MWPtrs {
    real *buf_A, *buf_B;
    volatile real *st_init, *st_forcing, *st_out;
    real *d_flux, *d_tend;
    real *d_hdc, *d_hdtc, *d_hdi, *d_hdti, *d_hpi;
    int nx, nz, nx_tot, nz_tot;
    volatile real sub_dt;
};
__device__ MWPtrs d_mw;

constexpr int TPB = 256;

// ============================================================================
// Wave phase functors — each runs directly across threads (no CDP2 child)
// Args: (real etime, real sdt, int dir) passed through wave control block
// ============================================================================

struct WaveHaloX {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, real etime, real sdt, int dir) {
        int idx = ctx.get_task_id();
        int nx=d_mw.nx, nz=d_mw.nz, nx_tot=d_mw.nx_tot, nz_tot=d_mw.nz_tot;
        int total = NUM_VARS * nz;
        if (idx >= total) { ctx.kill_task(); return wrap(); }
        int ll = idx / nz, k = idx % nz;
        real* s = (real*)d_mw.st_forcing;
        s[IDX3(ll,hs+k,0,nz_tot,nx_tot)]     = s[IDX3(ll,hs+k,nx+hs-2,nz_tot,nx_tot)];
        s[IDX3(ll,hs+k,1,nz_tot,nx_tot)]     = s[IDX3(ll,hs+k,nx+hs-1,nz_tot,nx_tot)];
        s[IDX3(ll,hs+k,nx+hs,nz_tot,nx_tot)] = s[IDX3(ll,hs+k,hs,nz_tot,nx_tot)];
        s[IDX3(ll,hs+k,nx+hs+1,nz_tot,nx_tot)] = s[IDX3(ll,hs+k,hs+1,nz_tot,nx_tot)];
        ctx.kill_task(); return wrap();
    }
};

struct WaveHaloZ {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, real etime, real sdt, int dir) {
        int idx = ctx.get_task_id();
        int nx=d_mw.nx, nz=d_mw.nz, nx_tot=d_mw.nx_tot, nz_tot=d_mw.nz_tot;
        int total = NUM_VARS * (nx + 2*hs);
        if (idx >= total) { ctx.kill_task(); return wrap(); }
        int ll = idx / (nx+2*hs), i = idx % (nx+2*hs);
        real* s = (real*)d_mw.st_forcing;
        if (ll == ID_WMOM) {
            s[IDX3(ll,0,i,nz_tot,nx_tot)]=0.; s[IDX3(ll,1,i,nz_tot,nx_tot)]=0.;
            s[IDX3(ll,nz+hs,i,nz_tot,nx_tot)]=0.; s[IDX3(ll,nz+hs+1,i,nz_tot,nx_tot)]=0.;
        } else if (ll == ID_UMOM) {
            s[IDX3(ll,0,i,nz_tot,nx_tot)] = s[IDX3(ll,hs,i,nz_tot,nx_tot)] / d_mw.d_hdc[hs] * d_mw.d_hdc[0];
            s[IDX3(ll,1,i,nz_tot,nx_tot)] = s[IDX3(ll,hs,i,nz_tot,nx_tot)] / d_mw.d_hdc[hs] * d_mw.d_hdc[1];
            s[IDX3(ll,nz+hs,i,nz_tot,nx_tot)] = s[IDX3(ll,nz+hs-1,i,nz_tot,nx_tot)] / d_mw.d_hdc[nz+hs-1] * d_mw.d_hdc[nz+hs];
            s[IDX3(ll,nz+hs+1,i,nz_tot,nx_tot)] = s[IDX3(ll,nz+hs-1,i,nz_tot,nx_tot)] / d_mw.d_hdc[nz+hs-1] * d_mw.d_hdc[nz+hs+1];
        } else {
            s[IDX3(ll,0,i,nz_tot,nx_tot)] = s[IDX3(ll,hs,i,nz_tot,nx_tot)];
            s[IDX3(ll,1,i,nz_tot,nx_tot)] = s[IDX3(ll,hs,i,nz_tot,nx_tot)];
            s[IDX3(ll,nz+hs,i,nz_tot,nx_tot)] = s[IDX3(ll,nz+hs-1,i,nz_tot,nx_tot)];
            s[IDX3(ll,nz+hs+1,i,nz_tot,nx_tot)] = s[IDX3(ll,nz+hs-1,i,nz_tot,nx_tot)];
        }
        ctx.kill_task(); return wrap();
    }
};

struct WaveFluxX {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, real etime, real sdt, int dir) {
        int idx = ctx.get_task_id();
        int nx=d_mw.nx, nz=d_mw.nz, nx_tot=d_mw.nx_tot, nz_tot=d_mw.nz_tot;
        int total = nz*(nx+1);
        if (idx >= total) { ctx.kill_task(); return wrap(); }
        int k = idx/(nx+1), i = idx%(nx+1);
        real sub_dt = (real)d_mw.sub_dt;
        real hv_coef = -hv_beta * dx / (16*sub_dt);
        real* sf = (real*)d_mw.st_forcing;
        real stencil[4], vals[NUM_VARS], d3[NUM_VARS];
        for (int ll=0; ll<NUM_VARS; ll++) {
            for (int s=0; s<sten_size; s++) stencil[s] = sf[IDX3(ll,hs+k,i+s,nz_tot,nx_tot)];
            vals[ll] = -stencil[0]/12+7*stencil[1]/12+7*stencil[2]/12-stencil[3]/12;
            d3[ll] = -stencil[0]+3*stencil[1]-3*stencil[2]+stencil[3];
        }
        real r=vals[ID_DENS]+d_mw.d_hdc[hs+k], u=vals[ID_UMOM]/r, w=vals[ID_WMOM]/r;
        real t=(vals[ID_RHOT]+d_mw.d_hdtc[hs+k])/r, p=C0*pow(r*t,gamm);
        int fi = IDX3F(ID_DENS,k,i,nz,nx+1);
        d_mw.d_flux[fi]=r*u-hv_coef*d3[ID_DENS];
        d_mw.d_flux[fi+nz*(nx+1)]=r*u*u+p-hv_coef*d3[ID_UMOM];
        d_mw.d_flux[fi+2*nz*(nx+1)]=r*u*w-hv_coef*d3[ID_WMOM];
        d_mw.d_flux[fi+3*nz*(nx+1)]=r*u*t-hv_coef*d3[ID_RHOT];
        ctx.kill_task(); return wrap();
    }
};

struct WaveTendX {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, real etime, real sdt, int dir) {
        int idx = ctx.get_task_id();
        int nx=d_mw.nx, nz=d_mw.nz;
        int total = NUM_VARS*nz*nx;
        if (idx >= total) { ctx.kill_task(); return wrap(); }
        int ll=idx/(nz*nx), rem=idx%(nz*nx), k=rem/nx, i=rem%nx;
        int stride = nz*(nx+1);
        d_mw.d_tend[IDX3F(ll,k,i,nz,nx)] = -(d_mw.d_flux[ll*stride+k*(nx+1)+i+1]-d_mw.d_flux[ll*stride+k*(nx+1)+i])/dx;
        ctx.kill_task(); return wrap();
    }
};

struct WaveFluxZ {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, real etime, real sdt, int dir) {
        int idx = ctx.get_task_id();
        int nx=d_mw.nx, nz=d_mw.nz, nx_tot=d_mw.nx_tot, nz_tot=d_mw.nz_tot;
        int total = (nz+1)*nx;
        if (idx >= total) { ctx.kill_task(); return wrap(); }
        int k = idx/nx, i = idx%nx;
        real sub_dt = (real)d_mw.sub_dt;
        real hv_coef = -hv_beta * dz / (16*sub_dt);
        real* sf = (real*)d_mw.st_forcing;
        real stencil[4], vals[NUM_VARS], d3[NUM_VARS];
        for (int ll=0; ll<NUM_VARS; ll++) {
            for (int s=0; s<sten_size; s++) stencil[s] = sf[IDX3(ll,k+s,hs+i,nz_tot,nx_tot)];
            vals[ll] = -stencil[0]/12+7*stencil[1]/12+7*stencil[2]/12-stencil[3]/12;
            d3[ll] = -stencil[0]+3*stencil[1]-3*stencil[2]+stencil[3];
        }
        real r=vals[ID_DENS]+d_mw.d_hdi[k], u=vals[ID_UMOM]/r, w=vals[ID_WMOM]/r;
        real t=(vals[ID_RHOT]+d_mw.d_hdti[k])/r, p=C0*pow(r*t,gamm)-d_mw.d_hpi[k];
        if (k==0||k==nz) { w=0; d3[ID_DENS]=0; }
        int fi = IDX3F(ID_DENS,k,i,nz+1,nx);
        d_mw.d_flux[fi]=r*w-hv_coef*d3[ID_DENS];
        d_mw.d_flux[fi+(nz+1)*nx]=r*w*u-hv_coef*d3[ID_UMOM];
        d_mw.d_flux[fi+2*(nz+1)*nx]=r*w*w+p-hv_coef*d3[ID_WMOM];
        d_mw.d_flux[fi+3*(nz+1)*nx]=r*w*t-hv_coef*d3[ID_RHOT];
        ctx.kill_task(); return wrap();
    }
};

struct WaveTendZ {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, real etime, real sdt, int dir) {
        int idx = ctx.get_task_id();
        int nx=d_mw.nx, nz=d_mw.nz, nx_tot=d_mw.nx_tot, nz_tot=d_mw.nz_tot;
        int total = NUM_VARS*nz*nx;
        if (idx >= total) { ctx.kill_task(); return wrap(); }
        int ll=idx/(nz*nx), rem=idx%(nz*nx), k=rem/nx, i=rem%nx;
        int stride = (nz+1)*nx;
        real* sf = (real*)d_mw.st_forcing;
        d_mw.d_tend[IDX3F(ll,k,i,nz,nx)] = -(d_mw.d_flux[ll*stride+(k+1)*nx+i]-d_mw.d_flux[ll*stride+k*nx+i])/dz;
        if (ll == ID_WMOM)
            d_mw.d_tend[IDX3F(ll,k,i,nz,nx)] -= sf[IDX3(ID_DENS,hs+k,hs+i,nz_tot,nx_tot)]*grav;
        ctx.kill_task(); return wrap();
    }
};

struct WaveApply {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, real etime, real sdt, int dir) {
        int idx = ctx.get_task_id();
        int nx=d_mw.nx, nz=d_mw.nz, nx_tot=d_mw.nx_tot, nz_tot=d_mw.nz_tot;
        int total = NUM_VARS*nz*nx;
        if (idx >= total) { ctx.kill_task(); return wrap(); }
        int ll=idx/(nz*nx), rem=idx%(nz*nx), k=rem/nx, i=rem%nx;
        real* si = (real*)d_mw.st_init;
        real* so = (real*)d_mw.st_out;
        real sub_dt = (real)d_mw.sub_dt;
        so[IDX3(ll,hs+k,hs+i,nz_tot,nx_tot)] =
            si[IDX3(ll,hs+k,hs+i,nz_tot,nx_tot)] + sub_dt * d_mw.d_tend[IDX3F(ll,k,i,nz,nx)];
        ctx.kill_task(); return wrap();
    }
};

// ============================================================================
// Selectors — each returns its own phase's thread count.
// SetPtrs logic is folded into the Halo selectors (first op of each sub-step).
// ============================================================================

// Helper: configure d_mw pointers for a sub-step
__device__ void set_ptrs(int init_sel, int forcing_sel, int out_sel, int dt_div, real sdt) {
    d_mw.st_init    = init_sel    ? d_mw.buf_B : d_mw.buf_A;
    d_mw.st_forcing = forcing_sel ? d_mw.buf_B : d_mw.buf_A;
    d_mw.st_out     = out_sel     ? d_mw.buf_B : d_mw.buf_A;
    d_mw.sub_dt = sdt / dt_div;
    __threadfence();
}

// Clamp dt + set first sub-step pointers
struct SelHaloX_S1 { int is, fs, os, dd;
    __device__ uint32_t operator()(real& et, real& sdt, int& dir) {
        if (et + sdt > sim_time) sdt = sim_time - et;
        set_ptrs(is, fs, os, dd, sdt);
        return NUM_VARS * d_mw.nz;
    }
};
struct SelHaloZ_S1 { int is, fs, os, dd;
    __device__ uint32_t operator()(real& et, real& sdt, int& dir) {
        if (et + sdt > sim_time) sdt = sim_time - et;
        set_ptrs(is, fs, os, dd, sdt);
        return NUM_VARS * (d_mw.nx + 2*hs);
    }
};

// Subsequent sub-step selectors (no clamp)
struct SelHaloX { int is, fs, os, dd;
    __device__ uint32_t operator()(real& et, real& sdt, int& dir) {
        set_ptrs(is, fs, os, dd, sdt);
        return NUM_VARS * d_mw.nz;
    }
};
struct SelHaloZ { int is, fs, os, dd;
    __device__ uint32_t operator()(real& et, real& sdt, int& dir) {
        set_ptrs(is, fs, os, dd, sdt);
        return NUM_VARS * (d_mw.nx + 2*hs);
    }
};

struct SelFluxX {
    __device__ uint32_t operator()(real&, real&, int&) { return d_mw.nz * (d_mw.nx + 1); }
};
struct SelFluxZ {
    __device__ uint32_t operator()(real&, real&, int&) { return (d_mw.nz + 1) * d_mw.nx; }
};
struct SelTend {
    __device__ uint32_t operator()(real&, real&, int&) { return NUM_VARS * d_mw.nz * d_mw.nx; }
};
struct SelApply {
    __device__ uint32_t operator()(real&, real&, int&) { return NUM_VARS * d_mw.nz * d_mw.nx; }
};
// Terminal: returns 0 to end the wave chain
struct SelDone {
    __device__ uint32_t operator()(real&, real&, int&) { return 0; }
};

// ============================================================================
// Host init (same as original)
// ============================================================================
void cpu_init(real* h_state, real* h_hdc, real* h_hdtc, real* h_hdi, real* h_hdti, real* h_hpi, int nx, int nz) {
    int nx_tot=nx+2*hs, nz_tot=nz+2*hs;
    const int nq=3;
    real qp[3]={0.112701665379258311482073460022,0.5,0.887298334620741688517926539980};
    real qw[3]={0.277777777777777777777777777779,0.444444444444444444444444444444,0.277777777777777777777777777779};
    for(int k=0;k<nz_tot;k++) for(int i=0;i<nx_tot;i++){
        for(int ll=0;ll<NUM_VARS;ll++) h_state[IDX3(ll,k,i,nz_tot,nx_tot)]=0.;
        for(int kk=0;kk<nq;kk++) for(int ii=0;ii<nq;ii++){
            real x=(i-hs+0.5)*dx+(qp[ii]-0.5)*dx, z=(k-hs+0.5)*dz+(qp[kk]-0.5)*dz;
            real r,u,w,t,hr,ht; thermal(x,z,r,u,w,t,hr,ht);
            h_state[IDX3(ID_DENS,k,i,nz_tot,nx_tot)]+=r*qw[ii]*qw[kk];
            h_state[IDX3(ID_UMOM,k,i,nz_tot,nx_tot)]+=(r+hr)*u*qw[ii]*qw[kk];
            h_state[IDX3(ID_WMOM,k,i,nz_tot,nx_tot)]+=(r+hr)*w*qw[ii]*qw[kk];
            h_state[IDX3(ID_RHOT,k,i,nz_tot,nx_tot)]+=((r+hr)*(t+ht)-hr*ht)*qw[ii]*qw[kk];
        }
    }
    for(int k=0;k<nz+2*hs;k++){h_hdc[k]=0.;h_hdtc[k]=0.;
        for(int kk=0;kk<nq;kk++){real z=(k-hs+0.5)*dz;real r,u,w,t,hr,ht;thermal(0.,z,r,u,w,t,hr,ht);
            h_hdc[k]+=hr*qw[kk];h_hdtc[k]+=hr*ht*qw[kk];}
    }
    for(int k=0;k<nz+1;k++){real z=k*dz;real r,u,w,t,hr,ht;thermal(0.,z,r,u,w,t,hr,ht);
        h_hdi[k]=hr;h_hdti[k]=hr*ht;h_hpi[k]=C0*pow(hr*ht,gamm);}
}

// Dummy functor for phases that just pass through (used as placeholder)
struct WaveNoop {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, real, real, int) { ctx.kill_task(); return wrap(); }
};

int main() {
    int nx=nx_glob, nz=nz_glob, nx_tot=nx+2*hs, nz_tot=nz+2*hs;
    size_t state_sz=(size_t)NUM_VARS*nz_tot*nx_tot;
    size_t tend_sz=(size_t)NUM_VARS*nz*nx;
    size_t fx_sz=(size_t)NUM_VARS*nz*(nx+1), fz_sz=(size_t)NUM_VARS*(nz+1)*nx;
    size_t flux_sz = fx_sz>fz_sz ? fx_sz : fz_sz;

    printf("miniWeather multi_wave: nx=%d nz=%d sim_time=%.0f\n", nx, nz, sim_time);

    real* h_state=new real[state_sz]();
    real *h_hdc=new real[nz+2*hs], *h_hdtc=new real[nz+2*hs];
    real *h_hdi=new real[nz+1], *h_hdti=new real[nz+1], *h_hpi=new real[nz+1];
    cpu_init(h_state, h_hdc, h_hdtc, h_hdi, h_hdti, h_hpi, nx, nz);
    real dt = fmin(dx,dz)/max_speed*cfl;
    printf("dt: %lf\n", dt);

    real *d_state,*d_state_tmp,*d_tend,*d_flux;
    real *d_hdc,*d_hdtc,*d_hdi,*d_hdti,*d_hpi;
    cudaMalloc(&d_state,state_sz*sizeof(real)); cudaMalloc(&d_state_tmp,state_sz*sizeof(real));
    cudaMalloc(&d_tend,tend_sz*sizeof(real)); cudaMalloc(&d_flux,flux_sz*sizeof(real));
    cudaMalloc(&d_hdc,(nz+2*hs)*sizeof(real)); cudaMalloc(&d_hdtc,(nz+2*hs)*sizeof(real));
    cudaMalloc(&d_hdi,(nz+1)*sizeof(real)); cudaMalloc(&d_hdti,(nz+1)*sizeof(real)); cudaMalloc(&d_hpi,(nz+1)*sizeof(real));
    cudaMemcpy(d_state,h_state,state_sz*sizeof(real),cudaMemcpyHostToDevice);
    cudaMemcpy(d_hdc,h_hdc,(nz+2*hs)*sizeof(real),cudaMemcpyHostToDevice);
    cudaMemcpy(d_hdtc,h_hdtc,(nz+2*hs)*sizeof(real),cudaMemcpyHostToDevice);
    cudaMemcpy(d_hdi,h_hdi,(nz+1)*sizeof(real),cudaMemcpyHostToDevice);
    cudaMemcpy(d_hdti,h_hdti,(nz+1)*sizeof(real),cudaMemcpyHostToDevice);
    cudaMemcpy(d_hpi,h_hpi,(nz+1)*sizeof(real),cudaMemcpyHostToDevice);

    MWPtrs mw{}; mw.buf_A=d_state; mw.buf_B=d_state_tmp;
    mw.d_flux=d_flux; mw.d_tend=d_tend;
    mw.d_hdc=d_hdc; mw.d_hdtc=d_hdtc; mw.d_hdi=d_hdi; mw.d_hdti=d_hdti; mw.d_hpi=d_hpi;
    mw.nx=nx; mw.nz=nz; mw.nx_tot=nx_tot; mw.nz_tot=nz_tot;
    cudaMemcpyToSymbol(d_mw, &mw, sizeof(MWPtrs));

    andes::init_global_allocator(30ULL*1024*1024*1024, 42);
    using Exec = Executor<GpuTaskBase*, TestContext>;
    auto* executor = Exec::generate_on_device(32, 100'000'000, 25'000ULL, 16384, 128);
    cudaDeviceSynchronize();

    // XZ timestep: 24 phases
    // Sub-step pattern: Halo→Flux→Tend→Apply, 3× X then 3× Z
    // First sub-step selector also clamps dt
    auto flow_xz = flow(executor).multi_wave(
        wave_phase(WaveHaloX{}, wave_sync(SelHaloX_S1{0,0,1,3})),
        wave_phase(WaveFluxX{}, SelFluxX{}),
        wave_phase(WaveTendX{}, SelTend{}),
        wave_phase(WaveApply{}, wave_sync(SelApply{})),
        wave_phase(WaveHaloX{}, wave_sync(SelHaloX{0,1,1,2})),
        wave_phase(WaveFluxX{}, SelFluxX{}),
        wave_phase(WaveTendX{}, SelTend{}),
        wave_phase(WaveApply{}, wave_sync(SelApply{})),
        wave_phase(WaveHaloX{}, wave_sync(SelHaloX{0,1,0,1})),
        wave_phase(WaveFluxX{}, SelFluxX{}),
        wave_phase(WaveTendX{}, SelTend{}),
        wave_phase(WaveApply{}, wave_sync(SelApply{})),
        wave_phase(WaveHaloZ{}, wave_sync(SelHaloZ{0,0,1,3})),
        wave_phase(WaveFluxZ{}, SelFluxZ{}),
        wave_phase(WaveTendZ{}, SelTend{}),
        wave_phase(WaveApply{}, wave_sync(SelApply{})),
        wave_phase(WaveHaloZ{}, wave_sync(SelHaloZ{0,1,1,2})),
        wave_phase(WaveFluxZ{}, SelFluxZ{}),
        wave_phase(WaveTendZ{}, SelTend{}),
        wave_phase(WaveApply{}, wave_sync(SelApply{})),
        wave_phase(WaveHaloZ{}, wave_sync(SelHaloZ{0,1,0,1})),
        wave_phase(WaveFluxZ{}, SelFluxZ{}),
        wave_phase(WaveTendZ{}, SelTend{}),
        wave_phase(WaveApply{}, wave_sync(SelApply{})),
        wave_phase(WaveNoop{}, wave_sync(SelDone{}))
    ).finalize();

    // ZX timestep: same but Z first, then X
    auto flow_zx = flow(executor).multi_wave(
        wave_phase(WaveHaloZ{}, wave_sync(SelHaloZ_S1{0,0,1,3})),
        wave_phase(WaveFluxZ{}, SelFluxZ{}),
        wave_phase(WaveTendZ{}, SelTend{}),
        wave_phase(WaveApply{}, wave_sync(SelApply{})),
        wave_phase(WaveHaloZ{}, wave_sync(SelHaloZ{0,1,1,2})),
        wave_phase(WaveFluxZ{}, SelFluxZ{}),
        wave_phase(WaveTendZ{}, SelTend{}),
        wave_phase(WaveApply{}, wave_sync(SelApply{})),
        wave_phase(WaveHaloZ{}, wave_sync(SelHaloZ{0,1,0,1})),
        wave_phase(WaveFluxZ{}, SelFluxZ{}),
        wave_phase(WaveTendZ{}, SelTend{}),
        wave_phase(WaveApply{}, wave_sync(SelApply{})),
        wave_phase(WaveHaloX{}, wave_sync(SelHaloX{0,0,1,3})),
        wave_phase(WaveFluxX{}, SelFluxX{}),
        wave_phase(WaveTendX{}, SelTend{}),
        wave_phase(WaveApply{}, wave_sync(SelApply{})),
        wave_phase(WaveHaloX{}, wave_sync(SelHaloX{0,1,1,2})),
        wave_phase(WaveFluxX{}, SelFluxX{}),
        wave_phase(WaveTendX{}, SelTend{}),
        wave_phase(WaveApply{}, wave_sync(SelApply{})),
        wave_phase(WaveHaloX{}, wave_sync(SelHaloX{0,1,0,1})),
        wave_phase(WaveFluxX{}, SelFluxX{}),
        wave_phase(WaveTendX{}, SelTend{}),
        wave_phase(WaveApply{}, wave_sync(SelApply{})),
        wave_phase(WaveNoop{}, wave_sync(SelDone{}))
    ).finalize();

    cudaDeviceSynchronize();
    auto t1 = std::chrono::steady_clock::now();

    real etime = 0;
    int dir = 1;
    while (etime < sim_time) {
        real sdt = dt;
        if (etime + sdt > sim_time) sdt = sim_time - etime;
        if (dir) flow_xz.submit(etime, sdt, dir);
        else     flow_zx.submit(etime, sdt, dir);
        executor->launch_tasks();
        etime += sdt;
        dir = !dir;
    }

    cudaDeviceSynchronize();
    auto t2 = std::chrono::steady_clock::now();
    printf("GPU Time: %.3f sec\n", std::chrono::duration<double>(t2-t1).count());

    // Verification
    cudaMemcpy(h_state, d_state, state_sz*sizeof(real), cudaMemcpyDeviceToHost);
    double mass=0, te=0;
    for(int k=0;k<nz;k++) for(int i=0;i<nx;i++){
        double r=h_state[IDX3(ID_DENS,hs+k,hs+i,nz_tot,nx_tot)]+h_hdc[hs+k];
        double u=h_state[IDX3(ID_UMOM,hs+k,hs+i,nz_tot,nx_tot)]/r;
        double w=h_state[IDX3(ID_WMOM,hs+k,hs+i,nz_tot,nx_tot)]/r;
        double th=(h_state[IDX3(ID_RHOT,hs+k,hs+i,nz_tot,nx_tot)]+h_hdtc[hs+k])/r;
        double p=C0*pow(r*th,gamm); double t=th/pow(p0/p,rd/cp);
        mass+=r*dx*dz; te+=(r*(u*u+w*w)+r*cv*t)*dx*dz;
    }
    printf("mass: %.15e  te: %.15e\n", mass, te);

    delete[] h_state; delete[] h_hdc; delete[] h_hdtc;
    delete[] h_hdi; delete[] h_hdti; delete[] h_hpi;
    cudaFree(d_state); cudaFree(d_state_tmp); cudaFree(d_tend); cudaFree(d_flux);
    cudaFree(d_hdc); cudaFree(d_hdtc); cudaFree(d_hdi); cudaFree(d_hdti); cudaFree(d_hpi);
    Exec::free_on_device(executor); andes::free_global_allocator();
    return 0;
}
