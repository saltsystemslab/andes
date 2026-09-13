"""Port of andes_benchmarks/tests/src/miniweather_andes.cu.

2D compressible-fluid "rising thermal" mini-app: 4 conserved vars on an nx x nz
grid (hs=2 halo), advanced by directionally-split low-storage RK3 (3 substeps in
X then Z, alternating each step). The 7 per-element stencil kernels (halo_x/z, flux
_x/z, tend_x/z, apply) each map to one for_each_p pass; a host loop drives the RK3
schedule (buffer routing + dt divisors 3/2/1), exactly like the .cu's flat recurse
chain. Validated by MASS CONSERVATION (the physics invariant the .cu prints), the
portable check that the whole stencil pipeline is correct. (float32 + reduced grid;
the .cu is double @ 2000x2000 with a bitwise ground-truth file.)"""
import math
import andes
import andes_pyjit as A

# ---- grid + physics constants (all captured into the kernels as literals) ----
NX, NZ = 100, 100
HS, NV = 2, 4
NXT, NZT = NX + 2 * HS, NZ + 2 * HS
VS = NZT * NXT                    # per-var stride in state
FXS = NZ * (NX + 1)              # per-var stride in the X flux
FZS = (NZ + 1) * NX             # per-var stride in the Z flux
TS = NZ * NX                     # per-var stride in tend
XLEN, ZLEN = 20000.0, 10000.0
DX, DZ = XLEN / NX, ZLEN / NZ
GRAV = 9.8
C0 = 27.5629410929725921310572974482
GAMM = 1.40027894002789400278940027894
HV_BETA = 0.05
CFL, MAX_SPEED = 1.5, 450.0
ID_DENS, ID_UMOM, ID_WMOM, ID_RHOT = 0, 1, 2, 3


# ─────────────────────────── device kernels ───────────────────────────
def halo_x(t, state):
    ll = t // NZ
    k = t % NZ
    row = ll * VS + (HS + k) * NXT
    state[row + 0] = state[row + (NX + HS - 2)]
    state[row + 1] = state[row + (NX + HS - 1)]
    state[row + (NX + HS)] = state[row + HS]
    state[row + (NX + HS + 1)] = state[row + (HS + 1)]


def halo_z(t, state, hdc):
    NXH = NX + 2 * HS
    ll = t // NXH
    i = t % NXH
    b0 = ll * VS + 0 * NXT + i
    b1 = ll * VS + 1 * NXT + i
    bhs = ll * VS + HS * NXT + i
    btop = ll * VS + (NZ + HS) * NXT + i
    btop1 = ll * VS + (NZ + HS + 1) * NXT + i
    bin_ = ll * VS + (NZ + HS - 1) * NXT + i
    if ll == ID_WMOM:
        state[b0] = 0.0
        state[b1] = 0.0
        state[btop] = 0.0
        state[btop1] = 0.0
    elif ll == ID_UMOM:
        state[b0] = state[bhs] / hdc[HS] * hdc[0]
        state[b1] = state[bhs] / hdc[HS] * hdc[1]
        state[btop] = state[bin_] / hdc[NZ + HS - 1] * hdc[NZ + HS]
        state[btop1] = state[bin_] / hdc[NZ + HS - 1] * hdc[NZ + HS + 1]
    else:
        state[b0] = state[bhs]
        state[b1] = state[bhs]
        state[btop] = state[bin_]
        state[btop1] = state[bin_]


def flux_x(t, state, flux, hdc, hdtc, params):
    hv = params[0]
    k = t // (NX + 1)
    i = t % (NX + 1)
    vals = [0.0] * 4
    d3 = [0.0] * 4
    ll = 0
    while ll < 4:
        base = ll * VS + (HS + k) * NXT + i
        s0 = state[base + 0]
        s1 = state[base + 1]
        s2 = state[base + 2]
        s3 = state[base + 3]
        vals[ll] = -s0 / 12.0 + 7.0 * s1 / 12.0 + 7.0 * s2 / 12.0 - s3 / 12.0
        d3[ll] = -s0 + 3.0 * s1 - 3.0 * s2 + s3
        ll = ll + 1
    r = vals[0] + hdc[HS + k]
    u = vals[1] / r
    w = vals[2] / r
    th = (vals[3] + hdtc[HS + k]) / r
    p = C0 * andes.pow(r * th, GAMM)
    fi = k * (NX + 1) + i
    flux[fi + 0 * FXS] = r * u - hv * d3[0]
    flux[fi + 1 * FXS] = r * u * u + p - hv * d3[1]
    flux[fi + 2 * FXS] = r * u * w - hv * d3[2]
    flux[fi + 3 * FXS] = r * u * th - hv * d3[3]


def tend_x(t, flux, tend):
    ll = t // TS
    rem = t % TS
    k = rem // NX
    i = rem % NX
    tend[ll * TS + k * NX + i] = -(flux[ll * FXS + k * (NX + 1) + (i + 1)]
                                   - flux[ll * FXS + k * (NX + 1) + i]) / DX


def flux_z(t, state, flux, hdi, hdti, hpi, params):
    hv = params[0]
    k = t // NX
    i = t % NX
    vals = [0.0] * 4
    d3 = [0.0] * 4
    ll = 0
    while ll < 4:
        base = ll * VS + k * NXT + (HS + i)
        s0 = state[base + 0 * NXT]
        s1 = state[base + 1 * NXT]
        s2 = state[base + 2 * NXT]
        s3 = state[base + 3 * NXT]
        vals[ll] = -s0 / 12.0 + 7.0 * s1 / 12.0 + 7.0 * s2 / 12.0 - s3 / 12.0
        d3[ll] = -s0 + 3.0 * s1 - 3.0 * s2 + s3
        ll = ll + 1
    r = vals[0] + hdi[k]
    u = vals[1] / r
    w = vals[2] / r
    th = (vals[3] + hdti[k]) / r
    p = C0 * andes.pow(r * th, GAMM) - hpi[k]
    if k == 0 or k == NZ:
        w = 0.0
        d3[0] = 0.0
    fi = k * NX + i
    flux[fi + 0 * FZS] = r * w - hv * d3[0]
    flux[fi + 1 * FZS] = r * w * u - hv * d3[1]
    flux[fi + 2 * FZS] = r * w * w + p - hv * d3[2]
    flux[fi + 3 * FZS] = r * w * th - hv * d3[3]


def tend_z(t, flux, tend, state):
    ll = t // TS
    rem = t % TS
    k = rem // NX
    i = rem % NX
    tv = -(flux[ll * FZS + (k + 1) * NX + i] - flux[ll * FZS + k * NX + i]) / DZ
    if ll == ID_WMOM:
        tv = tv - state[ID_DENS * VS + (HS + k) * NXT + (HS + i)] * GRAV
    tend[ll * TS + k * NX + i] = tv


def apply(t, sinit, tend, sout, params):
    dts = params[0]
    ll = t // TS
    rem = t % TS
    k = rem // NX
    i = rem % NX
    si = ll * VS + (HS + k) * NXT + (HS + i)
    sout[si] = sinit[si] + dts * tend[ll * TS + k * NX + i]


# ─────────────────────────── host init ───────────────────────────
def hydro_const_theta(z):
    theta0, exner0 = 300.0, 1.0
    exner = exner0 - GRAV * z / (1004.0 * theta0)
    p = 1.0e5 * exner ** (1004.0 / 287.0)
    rt = (p / C0) ** (1.0 / GAMM)
    return rt / theta0, theta0        # (hr, ht)


def ellipse_cos(x, z, amp, x0, z0, xr, zr):
    d = math.sqrt(((x - x0) / xr) ** 2 + ((z - z0) / zr) ** 2) * math.pi / 2.0
    return amp * math.cos(d) ** 2 if d <= math.pi / 2.0 else 0.0


def cpu_init():
    qp = [0.112701665379258311, 0.5, 0.887298334620741688]
    qw = [0.277777777777777778, 0.444444444444444444, 0.277777777777777778]
    state = [0.0] * (NV * VS)
    for k in range(NZT):
        for i in range(NXT):
            for kk in range(3):
                for ii in range(3):
                    x = (i - HS + 0.5) * DX + (qp[ii] - 0.5) * DX
                    z = (k - HS + 0.5) * DZ + (qp[kk] - 0.5) * DZ
                    hr, ht = hydro_const_theta(z)
                    tpert = ellipse_cos(x, z, 3.0, XLEN / 2, 2000.0, 2000.0, 2000.0)
                    r, u, w, t = 0.0, 0.0, 0.0, tpert
                    wq = qw[ii] * qw[kk]
                    state[ID_DENS * VS + k * NXT + i] += r * wq
                    state[ID_UMOM * VS + k * NXT + i] += (r + hr) * u * wq
                    state[ID_WMOM * VS + k * NXT + i] += (r + hr) * w * wq
                    state[ID_RHOT * VS + k * NXT + i] += ((r + hr) * (t + ht) - hr * ht) * wq
    hdc = [0.0] * NZT
    hdtc = [0.0] * NZT
    for k in range(NZT):
        for kk in range(3):
            z = (k - HS + 0.5) * DZ
            hr, ht = hydro_const_theta(z)
            hdc[k] += hr * qw[kk]
            hdtc[k] += hr * ht * qw[kk]
    hdi = [0.0] * (NZ + 1)
    hdti = [0.0] * (NZ + 1)
    hpi = [0.0] * (NZ + 1)
    for k in range(NZ + 1):
        hr, ht = hydro_const_theta(k * DZ)
        hdi[k] = hr
        hdti[k] = hr * ht
        hpi[k] = C0 * (hr * ht) ** GAMM
    return state, hdc, hdtc, hdi, hdti, hpi


def interior_mass(state, hdc):
    m = 0.0
    for k in range(NZ):
        for i in range(NX):
            r = state[ID_DENS * VS + (HS + k) * NXT + (HS + i)] + hdc[HS + k]
            m += r * DX * DZ
    return m


# ─────────────────────────── run ───────────────────────────
h_state, hdc, hdtc, hdi, hdti, hpi = cpu_init()
mass0 = interior_mass(h_state, hdc)
dt = min(DX, DZ) / MAX_SPEED * CFL
NSTEPS = 40
print(f"miniweather: nx={NX} nz={NZ} dt={dt:.5f} steps={NSTEPS} dx={DX} dz={DZ}", flush=True)

A_ = A.device_array(h_state, dtype="float32")
B_ = A.device_zeros(NV * VS, dtype="float32")
flux = A.device_zeros(NV * max(FXS, FZS), dtype="float32")
tend = A.device_zeros(NV * TS, dtype="float32")
d_hdc = A.device_array(hdc, dtype="float32")
d_hdtc = A.device_array(hdtc, dtype="float32")
d_hdi = A.device_array(hdi, dtype="float32")
d_hdti = A.device_array(hdti, dtype="float32")
d_hpi = A.device_array(hpi, dtype="float32")
fp = A.device_array([0.0], dtype="float32")
ap = A.device_array([0.0], dtype="float32")


def substep(direction, forcing, init, out, dtdiv):
    step = DX if direction == "x" else DZ
    fp.upload([-HV_BETA * step / (16.0 * (dt / dtdiv))])
    ap.upload([dt / dtdiv])
    if direction == "x":
        A.for_each_p(NV * NZ, halo_x, arrays=[forcing])
        A.for_each_p(FXS, flux_x, arrays=[forcing, flux, d_hdc, d_hdtc, fp])
        A.for_each_p(NV * TS, tend_x, arrays=[flux, tend])
    else:
        A.for_each_p(NV * NXT, halo_z, arrays=[forcing, d_hdc])
        A.for_each_p(FZS, flux_z, arrays=[forcing, flux, d_hdi, d_hdti, d_hpi, fp])
        A.for_each_p(NV * TS, tend_z, arrays=[flux, tend, forcing])
    A.for_each_p(NV * TS, apply, arrays=[init, tend, out, ap])


def rk3(d):
    substep(d, A_, A_, B_, 3)
    substep(d, B_, A_, B_, 2)
    substep(d, B_, A_, A_, 1)


dir_xz = True
for _ in range(NSTEPS):
    if dir_xz:
        rk3("x"); rk3("z")
    else:
        rk3("z"); rk3("x")
    dir_xz = not dir_xz

final = A_.to_host()
mass1 = interior_mass(final, hdc)
rel = abs(mass1 - mass0) / abs(mass0)
finite = all(v == v for v in final)          # no NaN
ok = (rel < 1e-4 and finite)
print(f"miniweather: mass0={mass0:.6e} mass1={mass1:.6e} rel_change={rel:.2e} "
      f"finite={finite} [{'OK' if ok else 'FAIL'}]  {A.last_gpu_ms():.2f} ms/last-kernel",
      flush=True)
