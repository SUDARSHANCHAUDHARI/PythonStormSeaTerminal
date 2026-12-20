#!/usr/bin/env python3
"""A sailing ship in a storm on an FFT ocean, for the terminal (truecolor half blocks, no dependencies).

Run:       python3 stormsea.py [--weather calm|rough|storm] [--shot auto|chase|side|bow|orbit|high]
Snapshot:  python3 stormsea.py --at 12 [same options]   (one plain-text frame)
Checks:    python3 stormsea.py --selftest | --dump 600 | --dump-ocean

Keys:  W weather · C camera · L lightning ahead · Space pause · R restart · Q/Esc quit
Mouse: click the sea and lightning strikes there.

The scene logic (SIM section below) is a line-for-line port of the SIM-START ... SIM-END block in the
three.js page (ThreeJSWebGPUStormSea/index.html). Keep the two in step; checks/js-twin.mjs compares them.
"""
import argparse
import json
import math
import os
import re
import select
import shutil
import signal
import sys
import time
from types import SimpleNamespace as NS

try:
    import termios
    import tty
except ImportError:  # non-POSIX: run without keyboard or mouse controls
    termios = tty = None

M32 = 0xFFFFFFFF
TWIDDLE_SIGN = 1     # the FFT twiddle sign; --selftest-control flips it to prove the self-check can fail


def imul(a, b):
    """Math.imul on uint32 inputs, returned as uint32 (the same low 32 bits)."""
    return (a * b) & M32


# ================================ SIM (port of the page's SIM block) ================================

G = 9.81
WIND_ANGLE = 0.35
WIND_DIR = [math.cos(WIND_ANGLE), math.sin(WIND_ANGLE)]
SEED = 20261220

# Two cascades: a 512 m tile for the swell, a 40 m tile for the chop. Each keeps its own band of k.
CASCADES = [
    NS(L=512, k_lo=0, k_hi=1.0, boost=1),
    NS(L=40, k_lo=1.0, k_hi=1e9, boost=2.5),
]
SMALL_WAVE = 0.04

WEATHERS = {
    "calm": {"wind": 8, "hs": 0.9, "chop": 0.8, "rain": 0, "lightning": False, "fog": 0.00016, "sky": 1.0, "sun": 1.0, "spray": 0.12},
    "rough": {"wind": 15, "hs": 2.4, "chop": 1.0, "rain": 0.35, "lightning": False, "fog": 0.00042, "sky": 0.62, "sun": 0.45, "spray": 0.55},
    "storm": {"wind": 25, "hs": 6.0, "chop": 1.3, "rain": 1.0, "lightning": True, "fog": 0.0010, "sky": 0.34, "sun": 0.12, "spray": 1.0},
}
WEATHER_ORDER = ["calm", "rough", "storm"]
BLEND_TIME = 4

SHIP = NS(speed=3.2, heading=WIND_ANGLE + math.pi - 0.55, half_len=9, half_beam=2.4, draft=1.3, hull_x=10.2, hull_z=2.4, deck=0.4)
SPRING = NS(w=2.1, zeta=0.62)
K_BUOY = 2 * math.pi / 9

SHOTS = {
    "chase": NS(pos=[-34, 8.5, 13], look=[4, 4, 0], drift=[1.2, 0.6, 2.0]),
    "side": NS(pos=[6, 4.5, 30], look=[0, 3.0, 0], drift=[3.0, 0.8, 1.0]),
    "bow": NS(pos=[25, 6.5, -10], look=[-6, 6, 0], drift=[1.0, 0.5, 1.5]),
    "orbit": NS(pos=[0, 11, 0], look=[0, 5, 0], drift=[0, 1.0, 0], radius=46, rate=0.06),
    "high": NS(pos=[-58, 40, -44], look=[0, 2, 0], drift=[4.0, 2.0, 3.0]),
}
SHOT_ORDER = ["chase", "side", "bow", "orbit", "high"]
SHOT_TIME = 11
SHOT_BLEND = 2.6
CAM_CLEAR = 1.4

BOLT = NS(top=420, steps=30, min_dist=350, span_dist=1100, min_gap=2.5, span_gap=5.0, life=1.2)


def mulberry32(seed):
    a = seed & M32

    def rng():
        nonlocal a
        a = (a + 0x6D2B79F5) & M32
        t = a
        t = imul(t ^ (t >> 15), t | 1)
        t = (t ^ (t + imul(t ^ (t >> 7), t | 61))) & M32
        return ((t ^ (t >> 14)) & M32) / 4294967296
    return rng


def smoothstep01(e0, e1, x):
    t = min(1, max(0, (x - e0) / (e1 - e0)))
    return t * t * (3 - 2 * t)


def neg_index(N, i):
    x = i % N
    y = (i - x) // N
    return ((N - y) % N) * N + ((N - x) % N)


# Complex gaussian noise per grid cell, unit mean power (each part has variance 1/2).
def make_xi(N, seed):
    rng = mulberry32(seed)
    xi = [0.0] * (N * N * 2)
    for i in range(N * N):
        u1 = max(rng(), 1e-12)
        u2 = rng()
        r = math.sqrt(-2 * math.log(u1))
        xi[2 * i] = r * math.cos(2 * math.pi * u2) / math.sqrt(2)
        xi[2 * i + 1] = r * math.sin(2 * math.pi * u2) / math.sqrt(2)
    return xi


def phillips(kx, kz, wind):
    k2 = kx * kx + kz * kz
    if k2 < 1e-12:
        return 0
    Lw = wind * wind / G
    k = math.sqrt(k2)
    c = (kx * WIND_DIR[0] + kz * WIND_DIR[1]) / k
    p = math.exp(-1 / (k2 * Lw * Lw)) / (k2 * k2) * c * c
    if c < 0:
        p *= 0.25
    return p * math.exp(-k2 * SMALL_WAVE * SMALL_WAVE)


# Mode amplitudes for one weather, both cascades, scaled so this seeded sea's time-averaged Hs = 4 sigma is
# exactly weather.hs: the mean power of each mode is |xi_k|^2 a_k^2 + |xi_-k|^2 a_-k^2.
def weather_amps(N, weather, xis):
    amps = []
    total = 0
    for ci, c in enumerate(CASCADES):
        dk = 2 * math.pi / c.L
        a = [0.0] * (N * N)
        for y in range(1, N):
            for x in range(1, N):
                kx = (x - N / 2) * dk
                kz = (y - N / 2) * dk
                k = math.sqrt(kx * kx + kz * kz)
                if k < c.k_lo or k >= c.k_hi:
                    continue
                v = math.sqrt(phillips(kx, kz, weather["wind"]) / 2) * dk * c.boost
                a[y * N + x] = v
                xr, xm = xis[ci][2 * (y * N + x)], xis[ci][2 * (y * N + x) + 1]
                total += (xr * xr + xm * xm) * v * v
        amps.append(a)
    scale = (weather["hs"] / 4) / math.sqrt(2 * total) if total > 0 else 0
    for a in amps:
        for i in range(len(a)):
            a[i] *= scale
    return amps


# h~(k, t) for one cell: xi_k a_k e^{iwt} + conj(xi_-k a_-k) e^{-iwt}. Returns [re, im].
def mode_at(xi, i, j, ak, amk, w, t):
    ar, ai = xi[2 * i] * ak, xi[2 * i + 1] * ak
    br, bi = xi[2 * j] * amk, -xi[2 * j + 1] * amk
    c, s = math.cos(w * t), math.sin(w * t)
    return [ar * c - ai * s + br * c + bi * s, ar * s + ai * c - br * s + bi * c]


# One radix-2 Stockham stage (inverse, sign +), the same indexing the GPU kernel uses.
def ifft_stage(sr, si, dr, di, N, p, vertical):
    half = N // 2
    for g in range(N * half):
        if not vertical:
            line = g // half
            j = g % half
            s0 = line * N + j
            s1 = s0 + half
        else:
            line = g % N
            j = g // N
            s0 = j * N + line
            s1 = (j + half) * N + line
        k = j % p
        jj = 2 * j - k
        if not vertical:
            d0 = line * N + jj
            d1 = d0 + p
        else:
            d0 = jj * N + line
            d1 = d0 + p * N
        a = TWIDDLE_SIGN * math.pi * k / p
        c, s = math.cos(a), math.sin(a)
        ur = sr[s1] * c - si[s1] * s
        ui = sr[s1] * s + si[s1] * c
        dr[d0] = sr[s0] + ur
        di[d0] = si[s0] + ui
        dr[d1] = sr[s0] - ur
        di[d1] = si[s0] - ui


# In-place 2D inverse FFT without 1/N: out[x] = sum_n in[n] e^{+2 pi i n x / N}.
def ifft2(re, im, N):
    a = [re, im]
    b = [[0.0] * (N * N), [0.0] * (N * N)]
    for vertical in (False, True):
        p = 1
        while p < N:
            ifft_stage(a[0], a[1], b[0], b[1], N, p, vertical)
            a, b = b, a
            p *= 2
    if a[0] is not re:
        re[:] = a[0]
        im[:] = a[1]


# The four packed complex spectra the GPU builds per cell: (h + i Dx), (Dz + i Sx), (Sz + i Dxx), (Dzz + i Dxz).
def packed_spectra(N, L, xi, amp_a, amp_b, blend, t):
    F = [[[0.0] * (N * N), [0.0] * (N * N)] for _ in range(4)]
    dk = 2 * math.pi / L
    for i in range(N * N):
        x = i % N
        y = (i - x) // N
        kx, kz = (x - N / 2) * dk, (y - N / 2) * dk
        kl = max(math.sqrt(kx * kx + kz * kz), 1e-6)
        w = math.sqrt(G * kl)
        j = neg_index(N, i)
        ak = amp_a[i] + (amp_b[i] - amp_a[i]) * blend
        amk = amp_a[j] + (amp_b[j] - amp_a[j]) * blend
        hr, hi = mode_at(xi, i, j, ak, amk, w, t)
        dxr, dxi = (kx / kl) * hi, -(kx / kl) * hr
        dzr, dzi = (kz / kl) * hi, -(kz / kl) * hr
        sxr, sxi = -kx * hi, kx * hr
        szr, szi = -kz * hi, kz * hr
        fxx, fzz, fxz = kx * kx / kl, kz * kz / kl, kx * kz / kl
        F[0][0][i] = hr - dxi
        F[0][1][i] = hi + dxr
        F[1][0][i] = dzr - sxi
        F[1][1][i] = dzi + sxr
        F[2][0][i] = szr - fxx * hi
        F[2][1][i] = szi + fxx * hr
        F[3][0][i] = fzz * hr - fxz * hi
        F[3][1][i] = fzz * hi + fxz * hr
    return F


# CPU ocean for one cascade: h, displacement, slopes and Jacobian terms on the N x N grid.
def ocean_fields(N, L, xi, amp_a, amp_b, blend, t):
    F = packed_spectra(N, L, xi, amp_a, amp_b, blend, t)
    for f in F:
        ifft2(f[0], f[1], N)
    out = NS(h=[0.0] * (N * N), dx=[0.0] * (N * N), dz=[0.0] * (N * N), sx=[0.0] * (N * N), sz=[0.0] * (N * N),
             dxx=[0.0] * (N * N), dzz=[0.0] * (N * N), dxz=[0.0] * (N * N))
    for i in range(N * N):
        x = i % N
        y = (i - x) // N
        sg = -1 if ((x + y) & 1) else 1
        out.h[i] = sg * F[0][0][i]
        out.dx[i] = sg * F[0][1][i]
        out.dz[i] = sg * F[1][0][i]
        out.sx[i] = sg * F[1][1][i]
        out.sz[i] = sg * F[2][0][i]
        out.dxx[i] = sg * F[2][1][i]
        out.dzz[i] = sg * F[3][0][i]
        out.dxz[i] = sg * F[3][1][i]
    return out


def jacobian(dxx, dzz, dxz, chop):
    return (1 + chop * dxx) * (1 + chop * dzz) - chop * chop * dxz * dxz


# The long waves (cascade 0, |k| < K_BUOY) summed directly at any point: the ship floats on these.
# kx/kz/w/j are the same per-mode values the page computes inside the loops, kept so the loops run faster.
def make_buoy(N, xi):
    c = CASCADES[0]
    dk = 2 * math.pi / c.L
    idx = []
    for i in range(N * N):
        x = i % N
        y = (i - x) // N
        kx, kz = (x - N / 2) * dk, (y - N / 2) * dk
        k = math.sqrt(kx * kx + kz * kz)
        if k > 0 and k < K_BUOY and x > 0 and y > 0:
            idx.append(i)
    kxs = [((i % N) - N / 2) * dk for i in idx]
    kzs = [((i - i % N) // N - N / 2) * dk for i in idx]
    ws = [math.sqrt(G * math.sqrt(kx * kx + kz * kz)) for kx, kz in zip(kxs, kzs)]
    js = [neg_index(N, i) for i in idx]
    return NS(N=N, xi=xi, idx=idx, dk=dk, cr=[0.0] * len(idx), ci=[0.0] * len(idx), kx=kxs, kz=kzs, w=ws, j=js)


def buoy_update(b, amp_a, amp_b, blend, t):
    xi, cr, ci = b.xi, b.cr, b.ci
    for m, (i, w, j) in enumerate(zip(b.idx, b.w, b.j)):
        ak = amp_a[i] + (amp_b[i] - amp_a[i]) * blend
        amk = amp_a[j] + (amp_b[j] - amp_a[j]) * blend
        hr, hi = mode_at(xi, i, j, ak, amk, w, t)
        cr[m] = hr
        ci[m] = hi


def buoy_height(b, px, pz):
    h = 0
    cos, sin = math.cos, math.sin
    for kx, kz, cr, ci in zip(b.kx, b.kz, b.cr, b.ci):
        ph = kx * px + kz * pz
        h += cr * cos(ph) - ci * sin(ph)
    return h


def ship_yaw(t):
    return SHIP.heading + 0.07 * math.sin(0.09 * t) + 0.03 * math.sin(0.23 * t + 1.3)


def make_ship():
    return NS(x=0, z=0, yaw=SHIP.heading, heave=0, v_heave=0, pitch=0, v_pitch=0, roll=0, v_roll=0, bow_y=0, bow_v=0, spray=0)


def ship_local_to_world(s, lx, lz):
    c, sn = math.cos(s.yaw), math.sin(s.yaw)
    return [s.x + lx * c + lz * sn, s.z - lx * sn + lz * c]


def spring_to(x, v, target, dt):
    a = SPRING.w * SPRING.w * (target - x) - 2 * SPRING.zeta * SPRING.w * v
    v += a * dt
    return [x + v * dt, v]


def ship_step(s, dt, t, height_at, weather):
    s.yaw = ship_yaw(t)
    s.x += math.cos(s.yaw) * SHIP.speed * dt
    s.z -= math.sin(s.yaw) * SHIP.speed * dt
    hb = height_at(*ship_local_to_world(s, SHIP.half_len, 0))
    hs = height_at(*ship_local_to_world(s, -SHIP.half_len, 0))
    hp = height_at(*ship_local_to_world(s, 0, SHIP.half_beam))
    hst = height_at(*ship_local_to_world(s, 0, -SHIP.half_beam))
    hc = height_at(s.x, s.z)
    t_heave = (hb + hs + hp + hst + 2 * hc) / 6
    t_pitch = math.atan2(hb - hs, 2 * SHIP.half_len)
    t_roll = -math.atan2(hp - hst, 2 * SHIP.half_beam)
    s.heave, s.v_heave = spring_to(s.heave, s.v_heave, t_heave, dt)
    s.pitch, s.v_pitch = spring_to(s.pitch, s.v_pitch, t_pitch, dt)
    s.roll, s.v_roll = spring_to(s.roll, s.v_roll, t_roll, dt)
    bow_y = s.heave + math.sin(s.pitch) * SHIP.half_len
    s.bow_v = (bow_y - s.bow_y) / dt
    s.bow_y = bow_y
    target = weather["spray"] * (0.35 + min(1, max(0, -s.bow_v * 0.45)))
    s.spray += (target - s.spray) * min(1, dt * 3)


def lerp3(a, b, w):
    return [a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w, a[2] + (b[2] - a[2]) * w]


def shot_pose(name, t, s):
    sh = SHOTS[name]
    d = sh.drift
    lp = [sh.pos[0] + d[0] * math.sin(0.13 * t), sh.pos[1] + d[1] * math.sin(0.21 * t + 0.7), sh.pos[2] + d[2] * math.sin(0.11 * t + 1.9)]
    if name == "orbit":
        a = sh.rate * t
        lp = [math.cos(a) * sh.radius, lp[1], math.sin(a) * sh.radius]
    px, pz = ship_local_to_world(s, lp[0], lp[2])
    lx, lz = ship_local_to_world(s, sh.look[0], sh.look[2])
    return NS(pos=[px, lp[1] + s.heave * 0.5, pz], look=[lx, sh.look[1] + s.heave, lz])


def auto_shot(t):
    n = math.floor(t / SHOT_TIME)
    cur = SHOT_ORDER[n % len(SHOT_ORDER)]
    prev = SHOT_ORDER[(n + len(SHOT_ORDER) - 1) % len(SHOT_ORDER)]
    w = 1 if n == 0 else smoothstep01(0, SHOT_BLEND, t - n * SHOT_TIME)
    return NS(cur=cur, prev=prev, w=w)


def camera_pose(mode, t, s, height_at):
    if mode == "auto":
        a = auto_shot(t)
        p0, p1 = shot_pose(a.prev, t, s), shot_pose(a.cur, t, s)
        pose = NS(pos=lerp3(p0.pos, p1.pos, a.w), look=lerp3(p0.look, p1.look, a.w), shot=a.cur)
    else:
        sp = shot_pose(mode, t, s)
        pose = NS(pos=sp.pos, look=sp.look, shot=mode)
    floor = height_at(pose.pos[0], pose.pos[2]) + CAM_CLEAR
    if pose.pos[1] < floor:
        pose.pos[1] = floor
    return pose


def flash_level(age):
    if age < 0 or age > BOLT.life:
        return 0

    def p(a0, w):
        return math.exp(-(age - a0) / w) if age >= a0 else 0
    return min(1, p(0, 0.06) + 0.7 * p(0.11, 0.05) + 0.85 * p(0.24, 0.14))


# A crooked walk from the cloud base down to (x0, 0, z0), with forks. The main channel ends exactly on the target.
def bolt_path(rng, x0, z0):
    top, steps = BOLT.top, BOLT.steps
    sx, sz = x0 + (rng() - 0.5) * 120, z0 + (rng() - 0.5) * 120
    main = []
    jx = jz = 0
    for i in range(steps + 1):
        t = i / steps
        jx += (rng() - 0.5) * 26
        jz += (rng() - 0.5) * 26
        jy = (rng() - 0.5) * 6 if (i > 0 and i < steps) else 0
        main.append([sx + (x0 - sx) * t + jx * (1 - t), top * (1 - t) + jy, sz + (z0 - sz) * t + jz * (1 - t)])
    main[steps] = [x0, 0, z0]
    forks = []
    for i in range(3, steps - 3):
        if rng() >= 0.18:
            continue
        length = 4 + math.floor(rng() * 6)
        ang = rng() * 2 * math.pi
        fx, fz = math.cos(ang), math.sin(ang)
        p = main[i][:]
        fork = [p[:]]
        for _ in range(length):
            p = [p[0] + fx * 9 + (rng() - 0.5) * 22, p[1] - (top / steps) * (0.8 + rng() * 0.6), p[2] + fz * 9 + (rng() - 0.5) * 22]
            if p[1] < 0:
                p[1] = 0
            fork.append(p[:])
        forks.append(fork)
    return NS(main=main, forks=forks)


def make_sky(seed):
    return NS(rng=mulberry32(seed), next=1.5, strikes=[], count=0)


def strike(sky, t, x, z):
    path = bolt_path(sky.rng, x, z)
    st = NS(t0=t, x=x, z=z, path=path, id=sky.count)
    sky.count += 1
    sky.strikes.append(st)
    return st


# Storm-only random strikes, placed in a cone around the direction the camera faces.
def sky_step(sky, t, weather, cx, cz, cam_yaw):
    sky.strikes = [s for s in sky.strikes if t - s.t0 <= BOLT.life]
    made = None
    if weather["lightning"] and t >= sky.next:
        bearing = cam_yaw + (sky.rng() - 0.5) * 1.6
        dist = BOLT.min_dist + sky.rng() * BOLT.span_dist
        made = strike(sky, t, cx + math.cos(bearing) * dist, cz - math.sin(bearing) * dist)
        sky.next = t + BOLT.min_gap + sky.rng() * BOLT.span_gap
    elif not weather["lightning"] and t >= sky.next:
        sky.next = t + BOLT.min_gap
    flash = 0
    for s in sky.strikes:
        flash = max(flash, flash_level(t - s.t0))
    return NS(made=made, flash=flash)

# ============================================ END SIM ============================================


# ---------- fast ocean for the renderer ----------
# The same fields as ocean_fields() (checked to 1e-9 by --selftest), in a form Python runs fast enough per frame:
# h~(k, t) = P cos(wt) + Q sin(wt) with P = A + B and Q = i (A - B) (A = xi_k a_k, B = conj(xi_-k a_-k)), three
# packed transforms (h + i Sx, Sz + i Dxx, Dzz + i Dxz) instead of four (the plane-ray renderer does not use Dx, Dz),
# complex lists, and each Stockham stage turned into one gather list. The (-1)^(x+y) sign of ocean_fields is a
# shift of the input by N/2, folded into the first stage's indices.
N_OCEAN = 64


def _fft_stages(N, fields):
    NN, half = N * N, N // 2
    perm = [((y + half) % N) * N + ((x + half) % N) for y in range(N) for x in range(N)]
    stages, first = [], True
    for vertical in (False, True):
        p = 1
        while p < N:
            A, B, W = [0] * NN, [0] * NN, [0j] * NN
            for g in range(N * half):
                if not vertical:
                    line, j = g // half, g % half
                    s0 = line * N + j
                    s1 = s0 + half
                else:
                    line, j = g % N, g // N
                    s0 = j * N + line
                    s1 = (j + half) * N + line
                k = j % p
                jj = 2 * j - k
                if not vertical:
                    d0 = line * N + jj
                    d1 = d0 + p
                else:
                    d0 = jj * N + line
                    d1 = d0 + p * N
                a = math.pi * k / p
                w = complex(math.cos(a), math.sin(a))
                A[d0], B[d0], W[d0] = s0, s1, w
                A[d1], B[d1], W[d1] = s0, s1, -w
            if first:
                A = [perm[a] for a in A]
                B = [perm[b] for b in B]
                first = False
            stages.append([(A[d] + f * NN, B[d] + f * NN, W[d]) for f in range(fields) for d in range(NN)])
            p *= 2
    return stages


class FastOcean:
    def __init__(self, N, xi_list):
        self.N = N
        NN = N * N
        self.stages = _fft_stages(N, 3)
        self.cas = []
        for ci, c in enumerate(CASCADES):
            dk = 2 * math.pi / c.L
            W, C = [], [[], [], []]
            for i in range(NN):
                x = i % N
                y = (i - x) // N
                kx, kz = (x - N / 2) * dk, (y - N / 2) * dk
                kl = max(math.sqrt(kx * kx + kz * kz), 1e-6)
                W.append(math.sqrt(G * kl))
                C[0].append(complex(1, 0) + 1j * (1j * kx))                     # h + i Sx       (Sx~ = i kx h~)
                C[1].append(1j * kz + 1j * (kx * kx / kl))                      # Sz + i Dxx     (Dxx~ = kx^2/k h~)
                C[2].append(complex(kz * kz / kl, kx * kz / kl))                # Dzz + i Dxz
            self.cas.append(NS(xi=xi_list[ci], W=W, C3=C[0] + C[1] + C[2], foam=[0.0] * NN,
                               S=[0j] * NN, Q=[0j] * NN, P0=None, Q0=None, PD=None, QD=None))
        self.blend = None

    def set_amps(self, amp_from, amp_to):
        N = self.N
        for ci, cc in enumerate(self.cas):
            xi = cc.xi

            def pq(amp):
                P, Q = [], []
                for i in range(N * N):
                    j = neg_index(N, i)
                    A = complex(xi[2 * i], xi[2 * i + 1]) * amp[i]
                    B = complex(xi[2 * j], -xi[2 * j + 1]) * amp[j]
                    P.append(A + B)
                    Q.append(1j * (A - B))
                return P, Q
            P0, Q0 = pq(amp_from[ci])
            P1, Q1 = pq(amp_to[ci])
            cc.P0, cc.Q0 = P0, Q0
            cc.PD = [b - a for a, b in zip(P0, P1)]
            cc.QD = [b - a for a, b in zip(Q0, Q1)]
        self.blend = None

    def update(self, t, blend, chop, decay):
        NN = self.N * self.N
        cos, sin = math.cos, math.sin
        for cc in self.cas:
            if blend != self.blend:
                cc.P = [a + d * blend for a, d in zip(cc.P0, cc.PD)]
                cc.Qm = [a + d * blend for a, d in zip(cc.Q0, cc.QD)]
            H = [p * cos(w * t) + q * sin(w * t) for p, q, w in zip(cc.P, cc.Qm, cc.W)]
            buf = [c * h for c, h in zip(cc.C3, H * 3)]
            for st in self.stages:
                buf = [buf[a] + w * buf[b] for a, b, w in st]
            g0, g1, g2 = buf[:NN], buf[NN:2 * NN], buf[2 * NN:]
            foam, S, Q = cc.foam, cc.S, cc.Q
            for i in range(NN):
                a, b, c = g0[i], g1[i], g2[i]
                jx = 1 + chop * b.imag
                jz = 1 + chop * c.real
                dxz = chop * c.imag
                jac = jx * jz - dxz * dxz
                wc = (0.5 - jac) * 1.6
                f = foam[i] * decay
                if wc > f:
                    f = wc if wc < 1 else 1
                foam[i] = f
                S[i] = complex(a.imag / (jx if jx > 0.25 else 0.25), b.real / (jz if jz > 0.25 else 0.25))
                Q[i] = complex(a.real, f)
        self.blend = blend

    def raw_fields(self, ci, t, blend):
        """h, Sx, Sz, Dxx, Dzz, Dxz for one cascade (for the self-check against ocean_fields)."""
        cc, NN = self.cas[ci], self.N * self.N
        P = [a + d * blend for a, d in zip(cc.P0, cc.PD)]
        Qm = [a + d * blend for a, d in zip(cc.Q0, cc.QD)]
        H = [p * math.cos(w * t) + q * math.sin(w * t) for p, q, w in zip(P, Qm, cc.W)]
        buf = [c * h for c, h in zip(cc.C3, H * 3)]
        for st in self.stages:
            buf = [buf[a] + w * buf[b] for a, b, w in st]
        g0, g1, g2 = buf[:NN], buf[NN:2 * NN], buf[2 * NN:]
        return ([v.real for v in g0], [v.imag for v in g0], [v.real for v in g1], [v.imag for v in g1],
                [v.real for v in g2], [v.imag for v in g2])


# ---------- scene state (the page's step(), applyLevels() and setWeather()) ----------
class Scene:
    def __init__(self, weather, shot):
        N = N_OCEAN
        self.weather, self.shot = weather, shot
        self.t = 0.0
        self.xi_list = [make_xi(N, SEED + ci * 7919) for ci in range(len(CASCADES))]
        self.amp_from = weather_amps(N, WEATHERS[weather], self.xi_list)
        self.amp_to = self.amp_from
        self.blend, self.blend_t = 1, BLEND_TIME
        self.mix = dict(WEATHERS[weather])
        self.mix_from = dict(WEATHERS[weather])
        self.ocean = FastOcean(N, self.xi_list)
        self.ocean.set_amps(self.amp_from, self.amp_to)
        self.buoy = make_buoy(N, self.xi_list[0])
        self.ship = make_ship()
        self.sky = make_sky(SEED + 1)
        self.flash = 0
        self.pose = None
        self.height_at = lambda x, z: buoy_height(self.buoy, x, z)

    def set_weather(self, name):
        if name not in WEATHERS or name == self.weather:
            return
        # Freeze the current mix as the new start, then blend towards the new weather.
        self.amp_from = [[v + (b - v) * self.blend for v, b in zip(a, a2)] for a, a2 in zip(self.amp_from, self.amp_to)]
        self.mix_from = dict(self.mix)
        self.amp_to = weather_amps(N_OCEAN, WEATHERS[name], self.xi_list)
        self.blend, self.blend_t = 0, 0
        self.ocean.set_amps(self.amp_from, self.amp_to)
        self.weather = name

    def apply_levels(self, dt):
        if self.blend_t < BLEND_TIME:
            self.blend_t = min(BLEND_TIME, self.blend_t + dt)
            self.blend = smoothstep01(0, BLEND_TIME, self.blend_t)
        W = WEATHERS[self.weather]
        for key in ("hs", "chop", "rain", "fog", "sky", "sun", "spray", "wind"):
            self.mix[key] = self.mix_from[key] + (W[key] - self.mix_from[key]) * self.blend
        self.mix["lightning"] = W["lightning"]

    def cam_yaw(self):
        p = self.pose
        return math.atan2(-(p.look[2] - p.pos[2]), p.look[0] - p.pos[0])

    def step(self, dt, ocean=True):
        self.t += dt
        t = self.t
        self.apply_levels(dt)
        buoy_update(self.buoy, self.amp_from[0], self.amp_to[0], self.blend, t)
        ship_step(self.ship, dt, t, self.height_at, self.mix)
        self.pose = camera_pose(self.shot, t, self.ship, self.height_at)
        r = sky_step(self.sky, t, self.mix, self.pose.pos[0], self.pose.pos[2], self.cam_yaw())
        self.flash = r.flash
        if ocean:
            self.ocean.update(t, self.blend, self.mix["chop"], math.exp(-dt / 1.6))

    def refresh_pose(self):
        self.pose = camera_pose(self.shot, self.t, self.ship, self.height_at)

    def strike_ahead(self):
        a, p = self.cam_yaw(), self.pose.pos
        strike(self.sky, self.t, p[0] + math.cos(a) * 600, p[2] - math.sin(a) * 600)


# ---------- look: colours and light (from the page's scene setup) ----------
FOV = 42
SUN_DIR = (0.48944427701670257, 0.7342709878174282, 0.47041515297151687)   # findSun() on the page's 2k HDR
SUN_COL = (0.905, 0.962, 1.0)
HORIZON = (0.213, 0.244, 0.303)        # horizonColor(): the sky photo one degree above the horizon (linear)
STORM_TINT = (0.78, 0.84, 0.92)
STORM_GREY = (0.2, 0.23, 0.27)
FLASH_TINT = (0.75, 0.82, 1.0)
DEEP = (0.004, 0.022, 0.03)
SSS = (0.0, 0.045, 0.042)
FOAM = (0.7, 0.74, 0.76)
ENV_GAIN = 2.6                         # the page lights the sea with the HDR, about 2.6x the sky photo's level
EXPOSURE = 0.95
# Mean sky photo colour (linear) by elevation in degrees, sampled from the page's 8k sky JPG.
SKY_GRADIENT = [(0, (0.205, 0.236, 0.294)), (2.1, (0.213, 0.244, 0.303)), (7.7, (0.246, 0.276, 0.346)),
                (19, (0.26, 0.283, 0.359)), (33, (0.291, 0.309, 0.37)), (47, (0.351, 0.367, 0.426)),
                (61, (0.326, 0.339, 0.388)), (75, (0.374, 0.385, 0.421)), (90, (0.397, 0.405, 0.426))]
SKY_W, SKY_H = 512, 128               # sky table: azimuth x elevation (0..90 degrees)
RAIN_COUNT, RAIN_BOX, RAIN_H = 1000, 70, 38
SPRAY_COUNT = 240
RAIN_COL = (0.75, 0.8, 0.86)
BOLT_COL = (0.8, 0.88, 1.0)
FAR = 60000                            # the page's ocean mesh radius


def hash2(x, y):
    h = (imul(x & M32, 374761393) + imul(y & M32, 668265263)) & M32
    h = imul(h ^ (h >> 13), 1274126177)
    return ((h ^ (h >> 16)) & M32) / 4294967296


def ihash(x):
    x &= M32
    x ^= x >> 16
    x = (x * 0x7FEB352D) & M32
    x ^= x >> 15
    x = (x * 0x846CA68B) & M32
    x ^= x >> 16
    return x / 4294967296


def value_noise(x, y):
    xi, yi = math.floor(x), math.floor(y)
    xf, yf = x - xi, y - yi
    u, v = xf * xf * (3 - 2 * xf), yf * yf * (3 - 2 * yf)
    a, b, c, d = hash2(xi, yi), hash2(xi + 1, yi), hash2(xi, yi + 1), hash2(xi + 1, yi + 1)
    return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v


def smooth(e0, e1, x):
    t = (x - e0) / (e1 - e0)
    t = 0.0 if t < 0 else 1.0 if t > 1 else t
    return t * t * (3 - 2 * t)


def build_sky():
    """Overcast sky by azimuth and elevation: the photo's gradient, soft value-noise clouds and a sun glow."""
    R, Gc, B, Lm = [], [], [], []
    sx, sy, sz = SUN_DIR
    for row in range(SKY_H):
        el = (row + 0.5) / SKY_H * (math.pi / 2)
        deg = math.degrees(el)
        for k in range(len(SKY_GRADIENT) - 1):
            if SKY_GRADIENT[k + 1][0] >= deg:
                break
        (d0, c0), (d1, c1) = SKY_GRADIENT[k], SKY_GRADIENT[k + 1]
        w = (deg - d0) / (d1 - d0)
        base = [c0[i] + (c1[i] - c0[i]) * w for i in range(3)]
        ce, se = math.cos(el), math.sin(el)
        for col in range(SKY_W):
            az = (col + 0.5) / SKY_W * math.tau - math.pi
            dx, dz = ce * math.cos(az), ce * math.sin(az)
            k = 1 / (se + 0.06)                                   # a cloud deck: far clouds bunch up at the horizon
            cx, cz = dx * k * 1.6, dz * k * 1.6
            n = 0.5 * value_noise(cx, cz) + 0.3 * value_noise(cx * 2.1 + 7.3, cz * 2.1) + 0.2 * value_noise(cx * 4.3, cz * 4.3 + 3.1)
            fade = smooth(0.0, 0.12, se)
            shade = 1 + (0.5 * n - 0.25) * fade - 0.18 * smooth(0.55, 0.85, n) * fade
            cd = dx * sx + se * sy + dz * sz
            glow = 0.45 * math.exp((cd - 1) * 14) + 1.6 * math.exp((cd - 1) * 300)
            r, g, b = base[0] * shade + SUN_COL[0] * glow * 0.3, base[1] * shade + SUN_COL[1] * glow * 0.3, base[2] * shade + SUN_COL[2] * glow * 0.3
            R.append(r)
            Gc.append(g)
            B.append(b)
            Lm.append(0.2126 * r + 0.7152 * g + 0.0722 * b)
    return R, Gc, B, Lm


def build_lut(scale, size):
    """Linear light to sRGB bytes through three.js's ACES filmic curve (exact along grey)."""
    out = []
    for i in range(size):
        v = (i + 0.5) / scale * EXPOSURE / 0.6
        v = (v * (v + 0.0245786) - 0.000090537) / (v * (0.983729 * v + 0.4329510) + 0.238081)
        v = min(1.0, max(0.0, v))
        v = v * 12.92 if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055
        out.append(int(v * 255 + 0.5))
    return out


LUT_SCALE, LUT_SIZE = 256, 256 * 24
LUT = build_lut(LUT_SCALE, LUT_SIZE)
LUT_MAX = LUT_SIZE - 1


# ---------- the ship: a procedural stand-in for the page's model, in its metres ----------
# Hull stations along the keel (model x, keel y, gunwale y, half beam), read off the page's dutch_ship_medium hull.
HULL_STATIONS = [(-10.3, 3.8, 5.9, 0.7), (-9.0, -1.9, 4.5, 1.56), (-7.0, -1.9, 4.07, 1.97), (-5.0, -1.75, 3.57, 2.23),
                 (-3.0, -1.75, 2.88, 2.4), (0.0, -1.78, 2.64, 2.6), (3.0, -1.8, 2.74, 2.37), (5.0, -1.6, 3.56, 2.27),
                 (6.5, -1.5, 3.7, 2.0), (7.5, -0.6, 2.9, 1.3), (9.0, 1.66, 2.86, 0.63), (11.6, 2.6, 4.0, 0.29)]
HULL_PROFILE = [(0.0, 0.0), (0.7, 0.22), (1.0, 0.55), (0.98, 0.72), (0.88, 1.0)]   # (beam share, height share)
TAR, WOOD, DECK, SPAR, CANVAS, ROPE = (0.03, 0.025, 0.02), (0.11, 0.06, 0.03), (0.2, 0.15, 0.09), (0.09, 0.06, 0.035), (0.55, 0.5, 0.4), (0.03, 0.03, 0.03)
MASTS = [(-8.6, 4.5, 12.6), (-1.0, 2.6, 22.6), (7.0, 3.6, 20.2)]    # x, foot, top
SAILS = [(-1.0, 4.8, 8.5, 3.2, 3.0, 0.7), (-1.0, 9.0, 16.6, 2.9, 1.8, 0.6),   # mast x, bottom, top, half width bottom, top, billow
         (7.0, 5.3, 7.5, 2.6, 2.8, 0.5), (7.0, 7.9, 15.7, 2.8, 1.8, 0.6)]
BRACE = 0.4                                                                   # yards braced round this far (radians)
SPARS = [((8.0, 3.2, 0), (14.0, 6.0, 0)),                                     # bowsprit
         ((-6.5, 6.0, 0), (-10.5, 12.0, 0))]                                  # mizzen lateen yard
STAYS = [((7.0, 20.2, 0), (14.0, 6.0, 0)), ((-1.0, 22.6, 0), (7.0, 10.0, 0)), ((-8.6, 12.6, 0), (-1.0, 12.0, 0)),
         ((-1.0, 21.0, 0), (-3.0, 2.8, 2.5)), ((-1.0, 21.0, 0), (-3.0, 2.8, -2.5)),
         ((7.0, 19.0, 0), (5.0, 3.6, 2.3)), ((7.0, 19.0, 0), (5.0, 3.6, -2.3))]


def build_ship():
    """Triangles (3 points, albedo, wet) and lines (2 points, colour) in the ship pivot's frame (model y - draft)."""
    dr = SHIP.draft
    tris, lines = [], []

    def ring(st, side):
        x, yb, yt, hb = st
        return [(x, yb + (yt - yb) * fy - dr, side * hb * fz) for fz, fy in HULL_PROFILE]

    for a, b in zip(HULL_STATIONS, HULL_STATIONS[1:]):
        for side in (1, -1):
            ra, rb = ring(a, side), ring(b, side)
            for k in range(len(HULL_PROFILE) - 1):
                col = WOOD if k == len(HULL_PROFILE) - 2 else TAR
                tris.append((ra[k], rb[k], rb[k + 1], col, True))
                tris.append((ra[k], rb[k + 1], ra[k + 1], col, True))
        da = (a[0], a[2] - 0.35 - dr, a[3] * 0.84)
        db = (b[0], b[2] - 0.35 - dr, b[3] * 0.84)
        tris.append(((da[0], da[1], da[2]), (db[0], db[1], db[2]), (db[0], db[1], -db[2]), DECK, False))
        tris.append(((da[0], da[1], da[2]), (db[0], db[1], -db[2]), (da[0], da[1], -da[2]), DECK, False))
    for st in (HULL_STATIONS[0], HULL_STATIONS[-1]):                     # transom and bow faces
        rp, rs = ring(st, 1), ring(st, -1)
        centre = (st[0], (st[1] + st[2]) / 2 - dr, 0)
        loop = rp[::-1] + rs[1:]
        for p, q in zip(loop, loop[1:]):
            tris.append((centre, p, q, WOOD, True))
    cb, sb = math.cos(BRACE), math.sin(BRACE)

    def braced(xm, ox, y, z):                       # turn about the mast: forward offset ox, across z
        return (xm + ox * cb - z * sb, y, ox * sb + z * cb)

    for x, y0, y1, w0, w1, bil in SAILS:
        grid = []
        for v in (0, 0.5, 1):
            row = []
            for u in (-1, 0, 1):
                hw = w0 + (w1 - w0) * v
                row.append(braced(x, 0.3 + bil * (1 - u * u) * (1 - 0.7 * v), y0 + (y1 - y0) * v - dr, u * hw))
            grid.append(row)
        for i in range(2):
            for j in range(2):
                tris.append((grid[i][j], grid[i][j + 1], grid[i + 1][j + 1], CANVAS, False))
                tris.append((grid[i][j], grid[i + 1][j + 1], grid[i + 1][j], CANVAS, False))
        lines.append((braced(x, 0.3, y1 + 0.1 - dr, -(w1 + 0.4)), braced(x, 0.3, y1 + 0.1 - dr, w1 + 0.4), SPAR))
    for x, y0, y1 in MASTS:
        lines.append(((x, y0 - dr, 0), (x, y1 - dr, 0), SPAR))
    for p, q in SPARS:
        lines.append(((p[0], p[1] - dr, p[2]), (q[0], q[1] - dr, q[2]), SPAR))
    for p, q in STAYS:
        lines.append(((p[0], p[1] - dr, p[2]), (q[0], q[1] - dr, q[2]), ROPE))
    return tris, lines


SHIP_TRIS, SHIP_LINES = build_ship()
SKY_R, SKY_G, SKY_B, SKY_L = build_sky()
RAIN_SEEDS = [(ihash(3 * i + 1), ihash(3 * i + 2), ihash(3 * i + 3)) for i in range(RAIN_COUNT)]


# ---------- per-size tables ----------
class View:
    def __init__(self, cols, rows):
        self.cols, self.rows = cols, rows
        PW, PH = cols, rows * 2
        self.PW, self.PH = PW, PH
        self.aspect = PW / PH
        self.tv = math.tan(math.radians(FOV) / 2)
        self.AX = [((px + 0.5) / PW * 2 - 1) * self.tv * self.aspect for px in range(PW)]
        self.AY = [(1 - (py + 0.5) / PH * 2) * self.tv for py in range(PH)]
        vig = []
        for py in range(PH):
            for px in range(PW):
                u, v = (px + 0.5) / PW - 0.5, ((py + 0.5) / PH - 0.5) * 0.8
                vig.append((smooth(1.25, 0.35, math.sqrt(u * u + v * v) * 1.6) * 0.35 + 0.65) * LUT_SCALE)
        self.VIG = vig
        self.NRM = [math.sqrt(1 + ax * ax + ay * ay) for ay in self.AY for ax in self.AX]


def sample_h(cas, x, z):
    """Sea height at (x, z): both cascades, bilinear, wrapping by each tile."""
    h = 0.0
    for cc, L in ((cas[0], CASCADES[0].L), (cas[1], CASCADES[1].L)):
        u = x * (N_OCEAN / L) + 67108864.0
        v = z * (N_OCEAN / L) + 67108864.0
        iu, iv = int(u), int(v)
        fu, fv = u - iu, v - iv
        j0, j1 = iu & 63, (iu + 1) & 63
        r0, r1 = (iv & 63) << 6, ((iv + 1) & 63) << 6
        Q = cc.Q
        h += ((Q[r0 + j0].real * (1 - fu) + Q[r0 + j1].real * fu) * (1 - fv) + (Q[r1 + j0].real * (1 - fu) + Q[r1 + j1].real * fu) * fv)
    return h


class Frame:
    """One rendered picture: linear RGB per pixel plus the ship's depth (1/z, 0 = no ship)."""

    def __init__(self, view):
        n = view.PW * view.PH
        self.R, self.G, self.B = [0.0] * n, [0.0] * n, [0.0] * n
        self.D = [0.0] * n


def camera_basis(pose):
    px, py, pz = pose.pos
    fx, fy, fz = pose.look[0] - px, pose.look[1] - py, pose.look[2] - pz
    n = 1 / math.sqrt(fx * fx + fy * fy + fz * fz)
    fx, fy, fz = fx * n, fy * n, fz * n
    rx, rz = -fz, fx
    n = 1 / math.sqrt(rx * rx + rz * rz)
    rx, rz = rx * n, rz * n
    ux, uy, uz = -rz * fy, rz * fx - rx * fz, rx * fy          # up = right x forward (right.y = 0)
    return NS(p=(px, py, pz), f=(fx, fy, fz), r=(rx, 0.0, rz), u=(ux, uy, uz))


def render(sc, view, stride=1):
    """Paint sky, sea, ship, spray, lightning and rain into a Frame."""
    fr = Frame(view)
    R, Gc, B, D = fr.R, fr.G, fr.B, fr.D
    PW, PH, AX, AY, NRM = view.PW, view.PH, view.AX, view.AY, view.NRM
    cam = camera_basis(sc.pose)
    cx, cy, cz = cam.p
    fx, fy, fz = cam.f
    rx, _, rz = cam.r
    ux, uy, uz = cam.u
    mix, flash = sc.mix, sc.flash
    skyl = mix["sky"]
    grey = 1 - skyl
    k1, k2 = skyl * (1 - grey), skyl * grey
    fl = flash * 0.35
    tr, tg, tb = STORM_TINT[0] * k2, STORM_TINT[1] * k2, STORM_TINT[2] * k2
    far, fag, fab = FLASH_TINT[0] * fl, FLASH_TINT[1] * fl, FLASH_TINT[2] * fl
    fog_r = HORIZON[0] * skyl + (STORM_GREY[0] * skyl - HORIZON[0] * skyl) * grey + far
    fog_g = HORIZON[1] * skyl + (STORM_GREY[1] * skyl - HORIZON[1] * skyl) * grey + fag
    fog_b = HORIZON[2] * skyl + (STORM_GREY[2] * skyl - HORIZON[2] * skyl) * grey + fab
    dens = mix["fog"]
    env = (0.25 + 0.75 * skyl + flash * 0.8) * ENV_GAIN
    sun_i = 2.2 * mix["sun"]
    sgx, sgy, sgz = SUN_DIR
    glint = sun_i * 6.0
    hs = max(mix["hs"], 0.5)
    sss_k = skyl * 0.9 / hs
    amb = (0.25 + 0.75 * skyl + flash * 0.8) * 0.33
    lam = sun_i * 0.35
    foam_lr = FOAM[0] * amb
    foam_lg = FOAM[1] * amb
    foam_lb = FOAM[2] * amb
    S0, Q0 = sc.ocean.cas[0].S, sc.ocean.cas[0].Q
    S1, Q1 = sc.ocean.cas[1].S, sc.ocean.cas[1].Q
    K0, K1 = N_OCEAN / CASCADES[0].L, N_OCEAN / CASCADES[1].L
    OFF = 67108864.0
    atan2, asin, sqrt, exp = math.atan2, math.asin, math.sqrt, math.exp
    AZK, ELK, PI = SKY_W / math.tau, SKY_H / (math.pi / 2), math.pi
    SR, SG, SB, SL = SKY_R, SKY_G, SKY_B, SKY_L
    HMAX = SKY_H - 1
    pix = 2 * view.tv / PH                                  # radians per pixel
    tex0, tex1 = CASCADES[0].L / N_OCEAN, CASCADES[1].L / N_OCEAN
    for py in range(PH):
        ay = AY[py]
        bx, by, bz = fx + ux * ay, fy + uy * ay, fz + uz * ay
        row = py * PW
        if by >= 0:
            for px in range(0, PW, stride):
                ax = AX[px]
                dx, dz = bx + rx * ax, bz + rz * ax
                inv = 1 / sqrt(dx * dx + by * by + dz * dz)
                k = int(asin(by * inv) * ELK)
                k = (k if k < HMAX else HMAX) * SKY_W + int((atan2(dz, dx) + PI) * AZK) % SKY_W
                lm = SL[k]
                i = row + px
                R[i] = SR[k] * k1 + tr * lm + far
                Gc[i] = SG[k] * k1 + tg * lm + fag
                B[i] = SB[k] * k1 + tb * lm + fab
                if stride == 2 and px + 1 < PW:
                    R[i + 1], Gc[i + 1], B[i + 1] = R[i], Gc[i], B[i]
            continue
        t0 = -cy / by
        dmid = t0 * sqrt(1 + ay * ay)
        if t0 > FAR:
            for i in range(row, row + PW):
                R[i], Gc[i], B[i] = fog_r, fog_g, fog_b
            continue
        fogf = 1 - exp(-(dens * dmid) ** 2)
        keep = 1 - fogf
        fogr, fogg, fogb = fog_r * fogf, fog_g * fogf, fog_b * fogf
        # Sea a pixel covers along the view (m). Past a few of a cascade's texels its detail would only alias
        # into noise, so it fades: a cheap stand-in for mipmaps.
        foot = dmid * pix / max(-by / sqrt(bx * bx + by * by + bz * bz), 0.01)
        aa0 = smooth(2.5 * tex0, 0.5 * tex0, foot)
        det = smooth(2500, 150, dmid) * 0.7 * smooth(2.4 * tex1, 0.64 * tex1, foot)
        slope_k = (smooth(6000, 400, dmid) * 0.45 + 0.55) * 1.3 * (0.35 + 0.65 * aa0)
        foam_k = smooth(6000, 400, dmid) * (0.4 + 0.6 * aa0)
        near = t0 < 400
        X0, XS, Z0, ZS = cx + t0 * bx, t0 * rx, cz + t0 * bz, t0 * rz
        inv_by = 1 / by
        for px in range(0, PW, stride):
            ax = AX[px]
            dx, dz = bx + rx * ax, bz + rz * ax
            X, Z = X0 + XS * ax, Z0 + ZS * ax
            u, v = X * K0 + OFF, Z * K0 + OFF
            iu, iv = int(u), int(v)
            fu, fv = u - iu, v - iv
            gu, gv = 1 - fu, 1 - fv
            j0, j1, r0, r1 = iu & 63, (iu + 1) & 63, (iv & 63) << 6, ((iv + 1) & 63) << 6
            if near:                         # one parallax step: move the hit to the height found at the plane
                q = (Q0[r0 + j0] * gu + Q0[r0 + j1] * fu) * gv + (Q0[r1 + j0] * gu + Q0[r1 + j1] * fu) * fv
                sh = q.real * inv_by
                X, Z = X + sh * dx, Z + sh * dz
                u, v = X * K0 + OFF, Z * K0 + OFF
                iu, iv = int(u), int(v)
                fu, fv = u - iu, v - iv
                gu, gv = 1 - fu, 1 - fv
                j0, j1, r0, r1 = iu & 63, (iu + 1) & 63, (iv & 63) << 6, ((iv + 1) & 63) << 6
            a, b, c, d = r0 + j0, r0 + j1, r1 + j0, r1 + j1
            s = (S0[a] * gu + S0[b] * fu) * gv + (S0[c] * gu + S0[d] * fu) * fv
            q = (Q0[a] * gu + Q0[b] * fu) * gv + (Q0[c] * gu + Q0[d] * fu) * fv
            h, fo = q.real, q.imag
            if det > 0.001:
                u, v = X * K1 + OFF, Z * K1 + OFF
                iu, iv = int(u), int(v)
                fu, fv = u - iu, v - iv
                gu, gv = 1 - fu, 1 - fv
                a, b = ((iv & 63) << 6) + (iu & 63), ((iv & 63) << 6) + ((iu + 1) & 63)
                c, d = (((iv + 1) & 63) << 6) + (iu & 63), (((iv + 1) & 63) << 6) + ((iu + 1) & 63)
                s += ((S1[a] * gu + S1[b] * fu) * gv + (S1[c] * gu + S1[d] * fu) * fv) * det
                q = (Q1[a] * gu + Q1[b] * fu) * gv + (Q1[c] * gu + Q1[d] * fu) * fv
                h += q.real
                fo += q.imag * det
            sx, sz = s.real * slope_k, s.imag * slope_k
            ni = 1 / sqrt(sx * sx + 1 + sz * sz)
            nx, ny, nz = -sx * ni, ni, -sz * ni
            inv = 1 / sqrt(dx * dx + by * by + dz * dz)
            vx, vy, vz = dx * inv, by * inv, dz * inv
            dn = vx * nx + vy * ny + vz * nz
            cv = 1 + dn if dn < 0 else 1.0
            c2 = cv * cv
            F = 0.02 + 0.98 * c2 * c2 * cv
            ex, ey, ez = vx - 2 * dn * nx, vy - 2 * dn * ny, vz - 2 * dn * nz
            if ey < 0.004:
                ey = 0.004
            k = int(asin(ey if ey < 1 else 1) * ELK)
            k = (k if k < HMAX else HMAX) * SKY_W + int((atan2(ez, ex) + PI) * AZK) % SKY_W
            fe = F * env
            sss = h * sss_k + 0.2 * skyl
            if sss < 0:
                sss = 0.0
            elif sss > skyl:
                sss = skyl
            fw = 1 - F
            r_ = DEEP[0] * fw + SR[k] * fe
            g_ = (DEEP[1] + SSS[1] * sss) * fw + SG[k] * fe
            b_ = (DEEP[2] + SSS[2] * sss) * fw + SB[k] * fe
            rl = ex * sgx + ey * sgy + ez * sgz
            if rl > 0.96:
                gl = glint * F * rl ** 300
                r_ += gl * SUN_COL[0]
                g_ += gl * SUN_COL[1]
                b_ += gl * SUN_COL[2]
            if fo > 0.01:
                fo *= foam_k
                if fo > 1:
                    fo = 1.0
                nl = nx * sgx + ny * sgy + nz * sgz
                li = (lam * nl if nl > 0 else 0) + 1
                ff = 1 - fo
                r_ = r_ * ff + foam_lr * li * fo
                g_ = g_ * ff + foam_lg * li * fo
                b_ = b_ * ff + foam_lb * li * fo
            i = row + px
            fk = keep
            if NRM[i] > 1.06:                 # fog by the true distance at the picture's edges
                dd = dens * t0 * NRM[i]
                fk = exp(-dd * dd)
                R[i] = r_ * fk + fog_r * (1 - fk)
                Gc[i] = g_ * fk + fog_g * (1 - fk)
                B[i] = b_ * fk + fog_b * (1 - fk)
            else:
                R[i] = r_ * fk + fogr
                Gc[i] = g_ * fk + fogg
                B[i] = b_ * fk + fogb
            if stride == 2 and px + 1 < PW:
                R[i + 1], Gc[i + 1], B[i + 1] = R[i], Gc[i], B[i]
    draw_ship(sc, view, fr, cam, amb, sun_i)
    draw_spray(sc, view, fr, cam)
    draw_bolts(sc, view, fr, cam)
    draw_rain(sc, view, fr, cam)
    if flash > 0:
        lift = flash * 0.05
        lr, lg, lb = FLASH_TINT[0] * lift, FLASH_TINT[1] * lift, FLASH_TINT[2] * lift
        fr.R = [v + lr for v in R]
        fr.G = [v + lg for v in Gc]
        fr.B = [v + lb for v in B]
    return fr


def project(cam, view, p):
    """World point to (screen x, screen y, 1/z) in pixels, or None behind the camera."""
    dx, dy, dz = p[0] - cam.p[0], p[1] - cam.p[1], p[2] - cam.p[2]
    vz = dx * cam.f[0] + dy * cam.f[1] + dz * cam.f[2]
    if vz < 0.5:
        return None
    vx = dx * cam.r[0] + dz * cam.r[2]
    vy = dx * cam.u[0] + dy * cam.u[1] + dz * cam.u[2]
    iz = 1 / vz
    return ((vx * iz / (view.tv * view.aspect) + 1) * 0.5 * view.PW, (1 - vy * iz / view.tv) * 0.5 * view.PH, iz)


def ship_matrix(s):
    """Rotation yaw (Y) * pitch (Z) * roll (X), as in the page's shipPivot quaternion, plus the pivot position."""
    cy, sy = math.cos(s.yaw), math.sin(s.yaw)
    cp, sp = math.cos(s.pitch), math.sin(s.pitch)
    cr, sr = math.cos(s.roll), math.sin(s.roll)
    # Rz(pitch) * Rx(roll)
    m = [[cp, -sp * cr, sp * sr], [sp, cp * cr, -cp * sr], [0, sr, cr]]
    # Ry(yaw) * m
    ry = [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]
    rm = [[sum(ry[i][k] * m[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    return rm, (s.x, s.heave, s.z)


def to_world(rm, pos, p):
    return (pos[0] + rm[0][0] * p[0] + rm[0][1] * p[1] + rm[0][2] * p[2],
            pos[1] + rm[1][0] * p[0] + rm[1][1] * p[1] + rm[1][2] * p[2],
            pos[2] + rm[2][0] * p[0] + rm[2][1] * p[1] + rm[2][2] * p[2])


def draw_ship(sc, view, fr, cam, amb, sun_i):
    rm, pos = ship_matrix(sc.ship)
    R, Gc, B, D = fr.R, fr.G, fr.B, fr.D
    PW, PH, AX, AY = view.PW, view.PH, view.AX, view.AY
    cx, cy, cz = cam.p
    fx, fy, fz = cam.f
    rx, rz = cam.r[0], cam.r[2]
    ux, uy, uz = cam.u
    cas = sc.ocean.cas
    sgx, sgy, sgz = SUN_DIR
    cache = {}

    def wp(p):
        w = cache.get(p)
        if w is None:
            w = to_world(rm, pos, p)
            cache[p] = (w, project(cam, view, w))
            return cache[p]
        return w

    for p0, p1, p2, col, wet in SHIP_TRIS:
        (w0, s0), (w1, s1), (w2, s2) = wp(p0), wp(p1), wp(p2)
        if s0 is None or s1 is None or s2 is None:
            continue
        ex, ey, ez = w1[0] - w0[0], w1[1] - w0[1], w1[2] - w0[2]
        gx, gy, gz = w2[0] - w0[0], w2[1] - w0[1], w2[2] - w0[2]
        nx, ny, nz = ey * gz - ez * gy, ez * gx - ex * gz, ex * gy - ey * gx
        nl = math.sqrt(nx * nx + ny * ny + nz * nz)
        if nl < 1e-12:
            continue
        nx, ny, nz = nx / nl, ny / nl, nz / nl
        if nx * (cx - w0[0]) + ny * (cy - w0[1]) + nz * (cz - w0[2]) < 0:
            nx, ny, nz = -nx, -ny, -nz
        ndl = nx * sgx + ny * sgy + nz * sgz
        light = amb * 1.6 + sun_i * (ndl if ndl > 0 else 0) * 0.6
        cr_, cg_, cb_ = col[0] * light, col[1] * light, col[2] * light
        x0, y0, z0 = s0
        x1, y1, z1 = s1
        x2, y2, z2 = s2
        den = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(den) < 1e-9:
            continue
        pa = ((z1 - z0) * (y2 - y0) - (z2 - z0) * (y1 - y0)) / den
        pb = ((x1 - x0) * (z2 - z0) - (x2 - x0) * (z1 - z0)) / den
        pc = z0 - pa * x0 - pb * y0
        ymin, ymax = min(y0, y1, y2), max(y0, y1, y2)
        ra, rb = max(0, int(math.ceil(ymin - 0.5))), min(PH - 1, int(math.floor(ymax - 0.5)))
        edges = ((x0, y0, x1, y1), (x1, y1, x2, y2), (x2, y2, x0, y0))
        for py in range(ra, rb + 1):
            yc = py + 0.5
            xs = []
            for xa, ya, xb, yb in edges:
                if (ya <= yc < yb) or (yb <= yc < ya):
                    xs.append(xa + (yc - ya) * (xb - xa) / (yb - ya))
            if len(xs) < 2:
                continue
            xl, xr = min(xs), max(xs)
            ca, cb = max(0, int(math.ceil(xl - 0.5))), min(PW - 1, int(math.floor(xr - 0.5)))
            if cb < ca:
                continue
            ay = AY[py]
            row = py * PW
            byw = fy + uy * ay
            bxw, bzw = fx + ux * ay, fz + uz * ay
            for px in range(ca, cb + 1):
                iz = pa * (px + 0.5) + pb * yc + pc
                i = row + px
                if iz <= D[i]:
                    continue
                if wet:
                    vz = 1 / iz
                    ax = AX[px]
                    if cy + vz * byw < sample_h(cas, cx + vz * (bxw + rx * ax), cz + vz * (bzw + rz * ax)):
                        continue
                D[i] = iz
                R[i], Gc[i], B[i] = cr_, cg_, cb_
    light = amb * 1.6 + sun_i * 0.3
    for p0, p1, col in SHIP_LINES:
        (_, s0), (_, s1) = wp(p0), wp(p1)
        if s0 is None or s1 is None:
            continue
        draw_line(fr, view, s0, s1, (col[0] * light, col[1] * light, col[2] * light), mode=0)


def draw_line(fr, view, s0, s1, col, mode, alpha=1.0, glow=0.0):
    """mode 0: solid, depth-tested and written; mode 1: added light behind the ship; mode 2: blended over."""
    R, Gc, B, D = fr.R, fr.G, fr.B, fr.D
    PW, PH = view.PW, view.PH
    x0, y0, z0 = s0
    x1, y1, z1 = s1
    n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
    if n > 4 * (PW + PH):
        return
    cr_, cg_, cb_ = col
    for k in range(n + 1):
        w = k / n
        x, y = x0 + (x1 - x0) * w, y0 + (y1 - y0) * w
        px, py = int(x), int(y)
        if px < 0 or py < 0 or px >= PW or py >= PH or x < 0 or y < 0:
            continue
        i = py * PW + px
        iz = z0 + (z1 - z0) * w
        if mode == 0:
            if iz <= D[i]:
                continue
            D[i] = iz
            R[i], Gc[i], B[i] = cr_, cg_, cb_
        elif mode == 1:
            if D[i] > iz:
                continue
            R[i] += cr_
            Gc[i] += cg_
            B[i] += cb_
            if glow > 0:
                for j in (i - 1, i + 1):
                    if 0 <= j < len(R) and j // PW == py and D[j] <= iz:
                        R[j] += cr_ * glow
                        Gc[j] += cg_ * glow
                        B[j] += cb_ * glow
        else:
            if D[i] > iz:
                continue
            a = alpha
            R[i] += (cr_ - R[i]) * a
            Gc[i] += (cg_ - Gc[i]) * a
            B[i] += (cb_ - B[i]) * a


def draw_bolts(sc, view, fr, cam):
    t = sc.t
    for st in sc.sky.strikes:
        lv = flash_level(t - st.t0)
        if lv <= 0.02:
            continue
        for path, k in [(st.path.main, 1.0)] + [(f, 0.45) for f in st.path.forks]:
            pts = [project(cam, view, p) for p in path]
            c = (BOLT_COL[0] * lv * 6 * k, BOLT_COL[1] * lv * 6 * k, BOLT_COL[2] * lv * 6 * k)
            for a, b in zip(pts, pts[1:]):
                if a is not None and b is not None:
                    draw_line(fr, view, a, b, c, mode=1, glow=0.25 if k == 1.0 else 0.0)


def draw_rain(sc, view, fr, cam):
    count = int(RAIN_COUNT * sc.mix["rain"])
    if count <= 0:
        return
    t = sc.t
    cx, cy, cz = cam.p
    wind = sc.mix["wind"] * 0.35
    wx, wz = WIND_DIR[0] * wind, WIND_DIR[1] * wind
    lvl = sc.mix["sky"] + sc.flash * 2
    col = (RAIN_COL[0] * lvl, RAIN_COL[1] * lvl, RAIN_COL[2] * lvl)
    for i in range(count):
        h1, h2, h3 = RAIN_SEEDS[i]
        speed = h3 * 3 + 10
        x = (h1 * RAIN_BOX + wx * t - cx + RAIN_BOX * 50) % RAIN_BOX - RAIN_BOX / 2 + cx
        z = (h2 * RAIN_BOX + wz * t - cz + RAIN_BOX * 50) % RAIN_BOX - RAIN_BOX / 2 + cz
        y = (h3 * RAIN_H - t * speed - cy + RAIN_H * 400) % RAIN_H - RAIN_H / 2 + cy
        dx, dz = x - cx, z - cz
        d2 = dx * dx + (y - cy) ** 2 + dz * dz
        if d2 < 9:
            continue
        a = project(cam, view, (x, y, z))
        if a is None:
            continue
        b = project(cam, view, (x, y + 0.9, z))                  # the page's streaks are upright billboards
        if b is None:
            continue
        near = smooth(3.0, 9.0, math.sqrt(d2))
        draw_line(fr, view, a, b, col, mode=2, alpha=0.11 * near)


def draw_spray(sc, view, fr, cam):
    s = sc.ship
    if s.spray <= 0.01:
        return
    rm, pos = ship_matrix(s)
    R, Gc, B, D = fr.R, fr.G, fr.B, fr.D
    PW, PH = view.PW, view.PH
    lvl = 0.5 + 0.5 * sc.mix["sky"] + sc.flash
    cr_, cg_, cb_ = 0.9 * lvl, 0.93 * lvl, 0.95 * lvl
    life = 1.6
    for i in range(SPRAY_COUNT):
        tt = sc.t + ihash(i * 7 + 5) * life
        cyc = math.floor(tt / life)
        age = tt - cyc * life
        r1, r2 = ihash(i * 131 + cyc * 9173), ihash(i * 177 + cyc * 3191 + 11)
        r3, r4 = ihash(i * 239 + cyc * 7411 + 23), ihash(i * 313 + cyc * 5003 + 41)
        side = 1 if r1 > 0.5 else -1
        p = (r2 * 8 + 2 + (r4 * 5 - 2) * age, r4 * 0.8 + (r1 * r3 * 8 + 1) * age - 4.9 * age * age,
             side * (r3 + 1.4) + side * (r2 * r4 * 6 + 0.5) * age)
        a = age / life
        alpha = (1 - a) * min(1, a * 6) * s.spray * 0.55
        sp = project(cam, view, to_world(rm, pos, p))
        if sp is None:
            continue
        px, py = int(sp[0]), int(sp[1])
        if px < 0 or py < 0 or px >= PW or py >= PH:
            continue
        i2 = py * PW + px
        if D[i2] > sp[2]:
            continue
        R[i2] += (cr_ - R[i2]) * alpha
        Gc[i2] += (cg_ - Gc[i2]) * alpha
        B[i2] += (cb_ - B[i2]) * alpha


# ---------- terminal output ----------
RAMP = " .,:-~=+*vxo%#&W@"
HUD_BG, HUD_FG = (8, 11, 15), (147, 161, 173)
STATUS_ROWS = 2
MIN_W, MIN_H = 40, 16
FPS_CAP = 30
MOUSE_ON, MOUSE_OFF = "\x1b[?1000h\x1b[?1006h", "\x1b[?1000l\x1b[?1006l"   # SGR click reports
MOUSE_RE = re.compile(r"\x1b\[<(\d+);(\d+);(\d+)([Mm])")
ESC_PREFIX_RE = re.compile(r"\x1b(\[[0-?]*[ -/]*|O)")      # a sequence cut off mid-way
CSI_RE = re.compile(r"\x1b(\[[0-?]*[ -/]*[@-~]|O.)")          # any complete CSI or SS3 key sequence


def to_bytes(fr, view):
    lut, mx = LUT, LUT_MAX
    r8 = [lut[min(int(v * s), mx)] for v, s in zip(fr.R, view.VIG)]
    g8 = [lut[min(int(v * s), mx)] for v, s in zip(fr.G, view.VIG)]
    b8 = [lut[min(int(v * s), mx)] for v, s in zip(fr.B, view.VIG)]
    return r8, g8, b8


def to_ansi(fr, view, lines):
    r8, g8, b8 = to_bytes(fr, view)
    PW = view.PW
    out = ["\x1b[H\x1b[48;2;%d;%d;%dm\x1b[38;2;%d;%d;%dm" % (HUD_BG + HUD_FG)]
    for s in lines:
        out.append(s + "\r\n")
    for k in range(view.rows):
        a, b = 2 * k * PW, (2 * k + 1) * PW
        last = None
        for x in range(PW):
            cell = (r8[a + x], g8[a + x], b8[a + x], r8[b + x], g8[b + x], b8[b + x])
            if cell == last:
                out.append("\u2580")
            else:
                out.append("\x1b[38;2;%d;%d;%d;48;2;%d;%d;%dm\u2580" % cell)
                last = cell
        if k < view.rows - 1:
            out.append("\r\n")
    return "".join(out)


def to_text(fr, view):
    r8, g8, b8 = to_bytes(fr, view)
    PW, n = view.PW, len(RAMP) - 1
    rows = []
    for k in range(view.rows):
        a, b = 2 * k * PW, (2 * k + 1) * PW
        s = []
        for x in range(PW):
            m = (max(r8[a + x], g8[a + x], b8[a + x]) + max(r8[b + x], g8[b + x], b8[b + x])) / 510
            s.append(RAMP[min(n, int(m * n + 0.5))])
        rows.append("".join(s).rstrip())
    return rows


def status_lines(sc, W, paused, fps, stride):
    s = sc.ship
    parts = ["storm sea", sc.weather, "Hs %.1f m" % sc.mix["hs"], "heave %+.1f m" % (round(s.heave, 1) + 0.0),
             "pitch %+d\u00b0" % round(math.degrees(s.pitch)), "roll %+d\u00b0" % round(math.degrees(s.roll)),
             "strikes %d" % sc.sky.count, "shot %s%s" % (sc.pose.shot, "" if sc.shot != "auto" else " (auto)")]
    extra = "t %.1fs%s%s%s · W weather · C camera · L lightning · click · Space R Q" % (
        sc.t, " · %.0f fps" % fps if fps else "", " · half width" if stride == 2 else "", " · paused" if paused else "")
    full = " · ".join(parts)
    if len(full) <= W:
        lines = [full, extra]
    else:
        lines = [" · ".join(parts[:4]), " · ".join(parts[4:]) + " · " + extra]
    return [(" " + x)[:W].ljust(W) for x in lines]


_pending = ""   # unfinished escape sequence carried over to the next read


def read_keys(fd):
    """Return keys pressed since the last frame: names, plus ("mouse", b, x, y, down) for SGR mouse events."""
    global _pending
    fresh = ""
    while select.select([fd], [], [], 0)[0]:
        chunk = os.read(fd, 64)
        if not chunk:
            break
        fresh += chunk.decode(errors="ignore")
    data, _pending = _pending + fresh, ""
    keys, i = [], 0
    while i < len(data):
        if data[i] == "\x1b":
            if data[i + 1:i + 2] in ("[", "O") and data[i + 2:i + 3] in ("A", "B", "C", "D"):
                i += 3                                   # arrow keys do nothing here
                continue
            m = MOUSE_RE.match(data, i)
            if m:
                keys.append(("mouse", int(m[1]), int(m[2]), int(m[3]), m[4] == "M"))
                i = m.end()
                continue
            if fresh and ESC_PREFIX_RE.fullmatch(data, i):   # split mid-sequence: finish it next frame
                _pending = data[i:]
                break
            if data.startswith("\x1b[<", i):   # malformed mouse report: skip it, never treat it as Esc
                i += 3
                continue
            m = CSI_RE.match(data, i)          # Home, End, PageUp, F-keys, Shift+arrows...: ignore, don't quit
            if m:
                i = m.end()
                continue
            keys.append("esc")
        else:
            keys.append(data[i].lower())
        i += 1
    return keys


def click_strike(sc, view, col, row):
    """Lightning at the sea point under terminal cell (col, row), both 0-based in the picture."""
    if sc.pose is None:
        return False
    cam = camera_basis(sc.pose)
    ax = view.AX[min(view.PW - 1, max(0, col))]
    ay = view.AY[min(view.PH - 1, max(0, row * 2 + 1))]
    dx = cam.f[0] + cam.r[0] * ax + cam.u[0] * ay
    dy = cam.f[1] + cam.u[1] * ay
    dz = cam.f[2] + cam.r[2] * ax + cam.u[2] * ay
    if dy >= -1e-6:
        return False
    t = -cam.p[1] / dy
    strike(sc.sky, sc.t, cam.p[0] + dx * t, cam.p[2] + dz * t)
    return True


# ---------- checks ----------
def dump(steps):
    """JSON lines of the sim for the twin comparison (checks/js-twin.mjs runs the same steps in the page's code)."""
    W = WEATHERS["storm"]
    xis = [make_xi(64, SEED + ci * 7919) for ci in range(len(CASCADES))]
    amps = weather_amps(64, W, xis)
    buoy = make_buoy(64, xis[0])
    ship = make_ship()
    sky = make_sky(SEED + 1)

    def height_at(x, z):
        return buoy_height(buoy, x, z)
    t, dt = 0, 1 / 30
    out = []
    for _ in range(steps):
        t += dt
        buoy_update(buoy, amps[0], amps[0], 1, t)
        ship_step(ship, dt, t, height_at, W)
        pose = camera_pose("auto", t, ship, height_at)
        cam_yaw = math.atan2(-(pose.look[2] - pose.pos[2]), pose.look[0] - pose.pos[0])
        r = sky_step(sky, t, W, pose.pos[0], pose.pos[2], cam_yaw)
        last = sky.strikes[-1] if sky.strikes else None
        out.append(json.dumps({
            "t": t, "ship": [ship.x, ship.z, ship.yaw, ship.heave, ship.pitch, ship.roll, ship.spray],
            "pos": pose.pos, "look": pose.look, "shot": pose.shot, "flash": r.flash,
            "strikes": len(sky.strikes), "count": sky.count,
            "first": last.path.main[0] if last else None, "last": last.path.main[-1] if last else None,
            "forks": len(last.path.forks) if last else None,
        }))
    return out


def hs_measured(name, t=3.7):
    """4 x the standard deviation of h over both cascades' 64^2 grids (one realisation)."""
    xis = [make_xi(64, SEED + ci * 7919) for ci in range(len(CASCADES))]
    amps = weather_amps(64, WEATHERS[name], xis)
    var = 0.0
    hs = []
    for ci, c in enumerate(CASCADES):
        f = ocean_fields(64, c.L, xis[ci], amps[ci], amps[ci], 1, t)
        mean = 0.0
        for v in f.h:
            mean += v
        mean /= len(f.h)
        acc = 0.0
        for v in f.h:
            acc += (v - mean) * (v - mean)
        var += acc / len(f.h)
        hs.append(4 * math.sqrt(acc / len(f.h)))
    return 4 * math.sqrt(var), hs


OCEAN_PROBES = [0, 1, 777, 2080, 4095]


def dump_ocean():
    W = WEATHERS["storm"]
    xis = [make_xi(64, SEED + ci * 7919) for ci in range(len(CASCADES))]
    amps = weather_amps(64, W, xis)
    f = ocean_fields(64, CASCADES[0].L, xis[0], amps[0], amps[0], 1, 3.7)
    out = [json.dumps({"i": i, "h": f.h[i], "dx": f.dx[i], "sx": f.sx[i], "dxx": f.dxx[i]}) for i in OCEAN_PROBES]
    for name in WEATHER_ORDER:
        total, per = hs_measured(name)
        out.append(json.dumps({"weather": name, "hs": WEATHERS[name]["hs"], "measured": total, "cascades": per}))
    return out


def selftest():
    ok = True

    def report(name, passed, detail):
        nonlocal ok
        ok = ok and passed
        print("%s  %s: %s" % ("PASS" if passed else "FAIL", name, detail))

    # 1. ifft2 against a direct O(N^4) inverse DFT.
    N = 8
    rng = mulberry32(7)
    re_ = [rng() - 0.5 for _ in range(N * N)]
    im_ = [rng() - 0.5 for _ in range(N * N)]
    ref = []
    for y in range(N):
        for x in range(N):
            s = 0j
            for m in range(N):
                for n in range(N):
                    s += complex(re_[m * N + n], im_[m * N + n]) * complex(math.cos(2 * math.pi * (n * x + m * y) / N), math.sin(2 * math.pi * (n * x + m * y) / N))
            ref.append(s)
    a, b = re_[:], im_[:]
    ifft2(a, b, N)
    err = max(abs(complex(a[i], b[i]) - ref[i]) for i in range(N * N))
    report("ifft2 vs direct inverse DFT (N=8)", err < 1e-9, "max error %.3e" % err)

    # 2. A single cosine comes back as one mode (its +k / -k pair), each N^2/2.
    N, kx, ky = 16, 3, 5
    a = [math.cos(2 * math.pi * (kx * (i % N) + ky * (i // N)) / N) for i in range(N * N)]
    b = [0.0] * (N * N)
    ifft2(a, b, N)
    peaks = [i for i in range(N * N) if math.hypot(a[i], b[i]) > 1e-6]
    want = sorted([ky * N + kx, ((N - ky) % N) * N + (N - kx) % N])
    good = sorted(peaks) == want and all(abs(a[i] - N * N / 2) < 1e-9 and abs(b[i]) < 1e-9 for i in peaks)
    report("single cosine mode", good, "peaks at %s (want %s), value %s" % (sorted(peaks), want, [round(a[i], 9) for i in peaks]))

    # 3. Measured Hs over the 64^2 grids within 25% of each weather's hs.
    for name in WEATHER_ORDER:
        total, per = hs_measured(name)
        want = WEATHERS[name]["hs"]
        report("Hs %s" % name, abs(total - want) <= 0.25 * want, "measured %.3f m, weather hs %.1f m (%+.1f%%)" % (total, want, (total / want - 1) * 100))

    # 4. The bolt's main channel ends exactly on the target.
    rng = mulberry32(99)
    bad = 0
    for k in range(50):
        x0, z0 = (rng() - 0.5) * 3000, (rng() - 0.5) * 3000
        p = bolt_path(rng, x0, z0)
        if p.main[-1] != [x0, 0, z0] or len(p.main) != BOLT.steps + 1:
            bad += 1
    report("bolt_path ends on target", bad == 0, "%d of 50 paths off target" % bad)

    # 5. mulberry32(1): the page's rng gives 0.6270739405881613, 0.002735721180215478, 0.5274470399599522.
    r = mulberry32(1)
    vals = [r(), r(), r()]
    report("mulberry32(1)", vals == [0.6270739405881613, 0.002735721180215478, 0.5274470399599522], " ".join(repr(v) for v in vals))

    # 6. The renderer's fast ocean equals the ported ocean_fields.
    W = WEATHERS["storm"]
    xi_list = [make_xi(64, SEED + ci * 7919) for ci in range(len(CASCADES))]
    amps = weather_amps(64, W, xi_list)
    fo = FastOcean(64, xi_list)
    fo.set_amps(amps, amps)
    worst = 0.0
    for ci, c in enumerate(CASCADES):
        ref = ocean_fields(64, c.L, xi_list[ci], amps[ci], amps[ci], 1, 3.7)
        got = fo.raw_fields(ci, 3.7, 1)
        for name, g in zip(("h", "sx", "sz", "dxx", "dzz", "dxz"), got):
            rv = getattr(ref, name)
            scale = max(abs(v) for v in rv) or 1
            worst = max(worst, max(abs(p - q) for p, q in zip(g, rv)) / scale)
    report("fast ocean vs ocean_fields", worst < 1e-9, "max error %.3e of each field's peak" % worst)
    return 0 if ok else 1


# ---------- main ----------
def parse_args(argv):
    ap = argparse.ArgumentParser(description="A sailing ship in a storm on an FFT ocean, in the terminal.")
    ap.add_argument("--at", type=float, metavar="T", help="print one plain-text frame at T seconds and exit")
    ap.add_argument("--weather", choices=WEATHER_ORDER, default="storm")
    ap.add_argument("--shot", choices=["auto"] + SHOT_ORDER, default="auto")
    ap.add_argument("--dump", type=int, metavar="STEPS", help="print the sim state as JSON lines for STEPS steps")
    ap.add_argument("--dump-ocean", action="store_true", help="print ocean probe values and measured Hs as JSON lines")
    ap.add_argument("--selftest", action="store_true", help="run the self-checks (exit 0 pass, 1 fail)")
    ap.add_argument("--selftest-control", action="store_true", help="self-checks with a broken FFT: must exit 1")
    ap.add_argument("--bench", type=int, metavar="FRAMES", help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def scene_size():
    W, H = shutil.get_terminal_size((100, 40))
    return W, H - STATUS_ROWS


def write_safely(text):
    try:
        sys.stdout.write(text)
        sys.stdout.flush()
    except BrokenPipeError:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())


def bench(frames, weather, shot):
    W, rows = scene_size()
    sc = Scene(weather, shot)
    view = View(W, rows)
    for _ in range(int(8 / (1 / 30))):
        sc.step(1 / 30, ocean=False)
    for stride in (1, 2):
        tim = {"sim": 0.0, "ocean": 0.0, "render": 0.0, "encode": 0.0}
        t0 = time.perf_counter()
        for _ in range(frames):
            a = time.perf_counter()
            sc.step(1 / 30, ocean=False)
            b = time.perf_counter()
            sc.ocean.update(sc.t, sc.blend, sc.mix["chop"], math.exp(-1 / 30 / 1.6))
            c = time.perf_counter()
            fr = render(sc, view, stride)
            d = time.perf_counter()
            to_ansi(fr, view, status_lines(sc, W, False, 0, stride))
            e = time.perf_counter()
            tim["sim"] += b - a
            tim["ocean"] += c - b
            tim["render"] += d - c
            tim["encode"] += e - d
        total = time.perf_counter() - t0
        print("%dx%d stride %d: %.1f fps (%s ms per frame)" % (W, rows + STATUS_ROWS, stride, frames / total,
              ", ".join("%s %.1f" % (k, v / frames * 1000) for k, v in tim.items())))


def main():
    args = parse_args(sys.argv[1:])
    global TWIDDLE_SIGN
    if args.selftest or args.selftest_control:
        if args.selftest_control:
            TWIDDLE_SIGN = -1
            print("control run: FFT twiddle sign flipped, the checks must fail")
        sys.exit(selftest())
    if args.dump is not None:
        write_safely("\n".join(dump(args.dump)) + "\n")
        return
    if args.dump_ocean:
        write_safely("\n".join(dump_ocean()) + "\n")
        return
    if args.bench:
        bench(args.bench, args.weather, args.shot)
        return

    if args.at is not None:
        W, rows = scene_size()
        if W < MIN_W or rows < MIN_H - STATUS_ROWS:
            print("Make the terminal at least %dx%d." % (MIN_W, MIN_H))
            return
        sc = Scene(args.weather, args.shot)
        sc.refresh_pose()
        while sc.t + 1e-9 < args.at:
            sc.step(min(1 / 30, args.at - sc.t), ocean=sc.t > args.at - 2.6)
        if sc.t < 1e-9:
            sc.ocean.update(0.0, sc.blend, sc.mix["chop"], 1.0)
        view = View(W, rows)
        fr = render(sc, view, 1)
        text = [s.rstrip() for s in status_lines(sc, W, False, 0, 1)] + to_text(fr, view)
        write_safely("\n".join(text) + "\n")
        return

    sc = Scene(args.weather, args.shot)       # built before the terminal changes, so nothing here can strand it
    sc.step(1 / 60)
    out = sys.stdout
    fd = sys.stdin.fileno()
    old = None
    if termios and sys.stdin.isatty():
        old = termios.tcgetattr(fd)

    def enter():
        if old:
            tty.setcbreak(fd)
        out.write("\x1b[?1049h\x1b[?25l\x1b[48;2;%d;%d;%dm\x1b[2J" % HUD_BG + (MOUSE_ON if old else ""))
        out.flush()

    def leave():
        if old:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
        out.write((MOUSE_OFF if old else "") + "\x1b[0m\x1b[2J\x1b[?25h\x1b[?1049l")
        out.flush()

    redraw, suspend = [False], [False]

    def on_suspend(signum, frame):            # Ctrl+Z: only note it; the loop suspends between frames
        suspend[0] = True

    def do_suspend():                         # give the shell a clean terminal, take it back on fg
        suspend[0] = False
        leave()
        signal.signal(signal.SIGTSTP, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGTSTP)  # stops here until the shell resumes us
        signal.signal(signal.SIGTSTP, on_suspend)
        enter()
        redraw[0] = True

    if old and hasattr(signal, "SIGTSTP"):
        signal.signal(signal.SIGTSTP, on_suspend)
    enter()
    view, size, paused, stride = None, None, False, 1
    fps, slow, quick, frames, acc = 0.0, 0, 0, 0, 0.0
    last = time.monotonic()
    try:
        while True:
            if suspend[0]:
                do_suspend()
            now = time.monotonic()
            dt, last = min(0.1, now - last), now
            W, rows = scene_size()
            if (W, rows) != size or redraw[0]:
                size, redraw[0] = (W, rows), False
                out.write("\x1b[0m\x1b[48;2;%d;%d;%dm\x1b[2J" % HUD_BG)
                view = View(W, rows) if W >= MIN_W and rows >= MIN_H - STATUS_ROWS else None
                last = time.monotonic()            # building the tables is not scene time
            for k in read_keys(fd) if old else []:
                if isinstance(k, tuple):
                    _, b, x, y, down = k
                    r = y - 1 - STATUS_ROWS
                    if down and not b & 64 and not b & 3 and view and r >= 0:   # left button press; wheel ignored
                        click_strike(sc, view, x - 1, r)
                    continue
                if k in ("q", "esc"):
                    return
                if k == " ":
                    paused = not paused
                elif k == "r":
                    sc = Scene(sc.weather, sc.shot)
                    sc.step(1 / 60)
                elif k == "w":
                    sc.set_weather(WEATHER_ORDER[(WEATHER_ORDER.index(sc.weather) + 1) % len(WEATHER_ORDER)])
                elif k == "c":
                    shots = ["auto"] + SHOT_ORDER
                    sc.shot = shots[(shots.index(sc.shot) + 1) % len(shots)]
                    sc.refresh_pose()
                elif k == "l":
                    sc.strike_ahead()
            if not view:
                out.write("\x1b[H\x1b[38;2;255;255;255mMake the terminal at least %dx%d." % (MIN_W, MIN_H))
                out.flush()
                time.sleep(0.3)
                continue
            if not paused:
                sc.step(dt)
            else:
                sc.flash = max([0] + [flash_level(sc.t - s.t0) for s in sc.sky.strikes])
            fr = render(sc, view, stride)
            out.write(to_ansi(fr, view, status_lines(sc, W, paused, fps, stride)))
            out.flush()
            spent = time.monotonic() - now
            frames += 1
            acc += max(spent, 1 / FPS_CAP)
            if acc >= 0.5:
                fps, frames, acc = frames / acc, 0, 0.0
                # Like the page's auto render scale: drop to half-width sea pixels below 12 fps, go back above 22.
                slow = slow + 1 if fps < 12 else 0
                quick = quick + 1 if fps > 22 else 0
                if stride == 1 and slow >= 2:
                    stride, slow = 2, 0
                elif stride == 2 and quick >= 4:
                    stride, quick = 1, 0
            time.sleep(max(0.0, 1 / FPS_CAP - spent))
    except KeyboardInterrupt:
        pass
    finally:
        if old and hasattr(signal, "SIGTSTP"):
            signal.signal(signal.SIGTSTP, signal.SIG_DFL)
        leave()


if __name__ == "__main__":
    main()
