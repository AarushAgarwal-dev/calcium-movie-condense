"""
Accuracy validation against synthetic ground truth.

Generates movies with KNOWN wave parameters, runs the full pipeline, and reports
recovered versus injected values. This is the evidence behind the accuracy claim
in the README; anyone who clones the repo can reproduce it.

    python examples/validate.py

Four batteries:
  1. planar speed sweep     recover known speed across a range
  2. direction sweep        recover known propagation angle
  3. noise robustness       recover a fixed speed as SNR degrades
  4. curved wavefront       recover local speed of an expanding circular wave
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import moviecondense as mc


def synth_planar(speed_px, angle_deg=0.0, T=120, H=160, W=200, seed=0,
                 n_cells=5, bleach_tau=180.0, noise=12.0, amp=900.0):
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    bl = np.exp(-t / bleach_tau)
    mov = np.ones((T, H, W), np.float32) * 300.0 * bl[:, None, None]
    yy, xx = np.mgrid[0:H, 0:W]
    th = np.deg2rad(angle_deg)
    ux, uy = np.cos(th), np.sin(th)
    proj = xx * ux + yy * uy
    start = proj.min() + 10
    for ti in range(T):
        front = start + speed_px * ti
        mov[ti] += amp * np.exp(-((proj - front) ** 2) / (2 * 12.0 ** 2)) * bl[ti]
    for _ in range(n_cells):
        cy, cx = rng.uniform([0, 0], [H, W])
        blob = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 7.0 ** 2))
        f, ph = rng.uniform(0.06, 0.14), rng.uniform(0, 6)
        osc = np.clip(np.sin(2 * np.pi * f * t + ph), 0, None) ** 2
        mov += (700 * osc)[:, None, None] * blob[None] * bl[:, None, None]
    mov += rng.normal(0, noise, mov.shape).astype(np.float32)
    return np.clip(mov, 0, None).astype(np.float32)


def synth_circular(speed_px, T=120, H=180, W=180, seed=0, noise=12.0, amp=900.0):
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    bl = np.exp(-t / 200.0)
    mov = np.ones((T, H, W), np.float32) * 300.0 * bl[:, None, None]
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.hypot(xx - W / 2, yy - H / 2)
    for ti in range(T):
        front = 5 + speed_px * ti
        mov[ti] += amp * np.exp(-((r - front) ** 2) / (2 * 12.0 ** 2)) * bl[ti]
    mov += rng.normal(0, noise, mov.shape).astype(np.float32)
    return np.clip(mov, 0, None).astype(np.float32)


def battery_speed():
    print("\n[1] Planar speed sweep (mean of 3 seeds)")
    print(f"{'injected':>10} | {'recovered':>10} | {'error %':>8} | mode")
    print("-" * 46)
    errs = []
    for s in [0.8, 1.0, 1.5, 2.2, 3.0, 4.0, 5.0]:
        rec, modes = [], []
        for seed in range(3):
            res = mc.condense(synth_planar(s, seed=seed), bleach_correct=True)
            if res.wave_speed_px_per_frame:
                rec.append(abs(res.wave_speed_px_per_frame))
                modes.append(res.meta.get("wave_mode"))
        r = float(np.mean(rec))
        e = abs(r - s) / s * 100
        errs.append(e)
        print(f"{s:>10.2f} | {r:>10.3f} | {e:>7.1f}% | {modes[0]}")
    print(f"mean absolute error: {np.mean(errs):.2f}%")
    return np.mean(errs)


def battery_direction():
    print("\n[2] Direction sweep (injected angle vs recovered, speed 2.2)")
    print(f"{'angle':>8} | {'recovered':>10} | {'error deg':>10}")
    print("-" * 34)
    errs = []
    for ang in [0, 30, 60, 90, 135]:
        res = mc.condense(synth_planar(2.2, angle_deg=ang, seed=0), bleach_correct=True)
        d = res.meta.get("wave_direction")
        rec = np.rad2deg(np.arctan2(d[1], d[0])) % 180
        inj = ang % 180
        err = min(abs(rec - inj), 180 - abs(rec - inj))
        errs.append(err)
        print(f"{ang:>8} | {rec:>10.1f} | {err:>10.1f}")
    print(f"mean absolute angular error: {np.mean(errs):.2f} deg")
    return np.mean(errs)


def battery_noise():
    print("\n[3] Noise robustness (speed 2.2, rising noise)")
    print(f"{'noise sd':>9} | {'recovered':>10} | {'error %':>8}")
    print("-" * 33)
    errs = []
    for nz in [6, 12, 25, 50, 100]:
        rec = []
        for seed in range(3):
            res = mc.condense(synth_planar(2.2, noise=nz, seed=seed), bleach_correct=True)
            if res.wave_speed_px_per_frame:
                rec.append(abs(res.wave_speed_px_per_frame))
        r = float(np.mean(rec))
        e = abs(r - 2.2) / 2.2 * 100
        errs.append(e)
        print(f"{nz:>9} | {r:>10.3f} | {e:>7.1f}%")
    print(f"mean absolute error: {np.mean(errs):.2f}%")
    return np.mean(errs)


def battery_curved():
    print("\n[4] Curved (expanding circular) wavefront, local estimator")
    print(f"{'injected':>10} | {'recovered':>10} | {'error %':>8} | mode")
    print("-" * 46)
    errs = []
    for s in [1.0, 1.5, 2.0, 3.0]:
        rec, modes = [], []
        for seed in range(3):
            res = mc.condense(synth_circular(s, seed=seed), bleach_correct=True)
            if res.wave_speed_px_per_frame:
                rec.append(abs(res.wave_speed_px_per_frame))
                modes.append(res.meta.get("wave_mode"))
        r = float(np.mean(rec))
        e = abs(r - s) / s * 100
        errs.append(e)
        print(f"{s:>10.2f} | {r:>10.3f} | {e:>7.1f}% | {modes[0] if modes else '-'}")
    print(f"mean absolute error: {np.mean(errs):.2f}%")
    return np.mean(errs)


if __name__ == "__main__":
    e1 = battery_speed()
    e2 = battery_direction()
    e3 = battery_noise()
    e4 = battery_curved()
    print("\n" + "=" * 46)
    print(f"planar speed   mean error: {e1:.2f}%")
    print(f"direction      mean error: {e2:.2f} deg")
    print(f"noise sweep    mean error: {e3:.2f}%")
    print(f"curved wave    mean error: {e4:.2f}%")
