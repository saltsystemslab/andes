// miniweather_const.h — standalone constants for miniWeather (no YAKL/MPI)
#pragma once
#include <cmath>
#include <cstdint>

#ifdef SINGLE_PREC
  typedef float real;
#else
  typedef double real;
#endif

constexpr real pi        = 3.14159265358979323846264338327;
constexpr real grav      = 9.8;
constexpr real cp        = 1004.;
constexpr real cv        = 717.;
constexpr real rd        = 287.;
constexpr real p0        = 1.e5;
constexpr real C0        = 27.5629410929725921310572974482;
constexpr real gamm      = 1.40027894002789400278940027894;
constexpr real xlen      = 2.e4;
constexpr real zlen      = 1.e4;
constexpr real hv_beta   = 0.05;
constexpr real cfl       = 1.50;
constexpr real max_speed = 450;
constexpr int  hs        = 2;
constexpr int  sten_size = 4;

constexpr int NUM_VARS = 4;
constexpr int ID_DENS  = 0;
constexpr int ID_UMOM  = 1;
constexpr int ID_WMOM  = 2;
constexpr int ID_RHOT  = 3;
constexpr int DIR_X = 1;
constexpr int DIR_Z = 2;
constexpr int DATA_SPEC_THERMAL = 2;

#ifndef MW_NX
#define MW_NX 2000
#endif
#ifndef MW_NZ
#define MW_NZ 2000
#endif
#ifndef MW_SIM_TIME
#define MW_SIM_TIME 10
#endif

constexpr int  nx_glob    = MW_NX;
constexpr int  nz_glob    = MW_NZ;
constexpr real sim_time   = MW_SIM_TIME;
constexpr real dx         = xlen / nx_glob;
constexpr real dz         = zlen / nz_glob;

// 3D array indexing: state[ll][k][i], dims (NUM_VARS, nz+2*hs, nx+2*hs)
#define IDX3(ll, k, i, nz_tot, nx_tot) ((ll) * (nz_tot) * (nx_tot) + (k) * (nx_tot) + (i))
// 3D tend/flux indexing
#define IDX3F(ll, k, i, d1, d2) ((ll) * (d1) * (d2) + (k) * (d2) + (i))

__host__ __device__ inline void hydro_const_theta(real z, real &r, real &t) {
    const real theta0 = 300.;
    const real exner0 = 1.;
    t = theta0;
    real exner = exner0 - grav * z / (cp * theta0);
    real p = p0 * pow(exner, cp / rd);
    real rt = pow(p / C0, 1. / gamm);
    r = rt / t;
}

__host__ __device__ inline real sample_ellipse_cosine(real x, real z, real amp, real x0, real z0, real xrad, real zrad) {
    real dist = sqrt(((x - x0) / xrad) * ((x - x0) / xrad) + ((z - z0) / zrad) * ((z - z0) / zrad)) * pi / 2.;
    return (dist <= pi / 2.) ? amp * cos(dist) * cos(dist) : 0.;
}

__host__ __device__ inline void thermal(real x, real z, real &r, real &u, real &w, real &t, real &hr, real &ht) {
    hydro_const_theta(z, hr, ht);
    r = 0.; t = 0.; u = 0.; w = 0.;
    t += sample_ellipse_cosine(x, z, 3., xlen / 2, 2000., 2000., 2000.);
}
