#!/usr/bin/env python3
"""Does the finite span of the wind-tunnel wing explain why our 2D downforce is 14-19% too high
(docs/04-wind-tunnel.md)? The wing's tips turn the flow at its centre and so lower the incidence that
the centre feels. Here this lower incidence is calculated from the wing's dimensions, before any new
simulation; the 2D wing is then simulated at it (finite_wing.sh) and compared with the tunnel again.

Usage, on Windows, from the project folder:
    .venv\\Scripts\\python.exe ground_effect\\finite_wing.py --estimate   (before the runs, about 30 s)
    .venv\\Scripts\\python.exe ground_effect\\finite_wing.py              (after them)

The estimate. A vortex lattice (inviscid, steady) of the whole wing of Zerihan (2001): the mean line of
the Tyrrell 026 section at the true incidence of 3.45 deg, span 1100 mm, chord 223.4 mm, endplates of
250 x 100 mm (front edge at the wing's, bottom edge at its lowest point, Fig. 1a), the moving ground, and
the roof and side walls of the 2.1 x 1.7 m tunnel, all by mirror images. The same section is also solved
in 2D above the ground alone, as in our simulations. dalpha is how much the 2D section has to be turned
back, about the quarter chord with the ground where it is, to carry the load of the wing's centre (at the
pressure tappings). It grows with the load, so it is given per unit of downforce: k = dalpha / Cl.

Its limit: the real wing keeps its angle to the ground and the air is turned, while the 2D section is
turned itself, which also changes the gap under its rear part. Far from the ground this makes no
difference; close to it, where the flow separates, the correction is only approximate. There the
simulated section hardly answers to the incidence (about 5 per rad at h/c 0.090, the lattice's 18), so
a second correction, added after the runs, gives the other end: our 2D downforce times the lattice's
centre / 2D, the whole loss that a flow without separation would have.

The tunnel's downforce is that of Table 15 (validation_zerihan.py). The thesis doesn't say whether it was
measured with free or with tripped transition, but it fits the tripped wing: 1.39 at most, like the
tripped wing on the balance (Fig. 21a), while with free transition the centre reaches 1.76 (Fig. 9b, read
off the plot, about +-0.01).

Nothing is fitted. The check is the wing's lift slope, which Zerihan measured with the balance at
eight heights (his Fig. 18a, read off the plot, about +-0.05 per rad).

--estimate writes results/finite_wing_estimate.csv, from which finite_wing.sh takes the incidence of
each run: 3.45 deg - k x (our 2D downforce at 3.45 deg x centre / 2D of the lattice). The final
comparison solves alpha = 3.45 deg - k x Cl(alpha), with Cl(alpha) the line through our two simulations,
and writes results/finite_wing.csv.
"""
import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import groundGen  # noqa: E402

ESTIMATE = os.path.join(HERE, "..", "results", "finite_wing_estimate.csv")
RESULT = os.path.join(HERE, "..", "results", "finite_wing.csv")
RUNS = os.path.join(HERE, "data", "finite_wing")
ALPHA, H_ALPHA = 3.45, 2.45          # true incidence of the tests, and that at which the height is set
CHORD = 223.4                        # mm
SPAN, PLATE_L, PLATE_H = 1100 / CHORD, 250 / CHORD, 100 / CHORD
TUNNEL_W, TUNNEL_H = 2100 / CHORD, 1700 / CHORD
TAPPINGS = 0.864                     # the central tappings: 2z/b from the tip, mean of 0.909 and 0.818
HEIGHTS = [3.36, 0.671, 0.448, 0.313, 0.224, 0.179, 0.134, 0.112, 0.090, 0.067]
SLOPE = {3.36: 4.57, 0.671: 5.55, 0.448: 6.35, 0.313: 7.22, 0.224: 8.53, 0.179: 9.5, 0.134: 10.95, 0.112: 11.5}
FREE = {0.671: 0.90, 0.448: 1.02, 0.313: 1.18, 0.224: 1.39, 0.179: 1.54, 0.134: 1.69, 0.112: 1.73, 0.090: 1.76, 0.067: 1.76}
FAR = 200.0                          # length of the straight wake, chords


# ---------------------------------------------------------------- the vortex lattice (lengths in chords, z up)

def mean_line(alpha, h, n):
    """The wing's mean line, upside down and turned to alpha: n + 1 points (cosine spacing) x, z, with
    the ground at z = 0, and the z of the wing's lowest point."""
    ar = groundGen.load_airfoil(os.path.join(HERE, "..", "data", "airfoils", "tyrrell026.dat"))
    pts, ground = groundGen.place_airfoil(ar, alpha, h, H_ALPHA)
    le = int(np.argmin(ar[:, 0]))
    q = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n + 1)))
    y = -0.5 * sum(np.interp(q, *s[np.argsort(s[:, 0], kind="stable")].T) for s in (ar[:le + 1], ar[le:]))
    a = np.radians(alpha)
    return (0.25 + (q - 0.25) * np.cos(a) - y * np.sin(a), (q - 0.25) * np.sin(a) + y * np.cos(a) - ground,
            pts[:, 1].min() - ground)


def segment(P, A, B):
    """Velocity at the points P of straight vortices of unit strength from A to B (Biot-Savart)."""
    r1, r2, r0 = P[:, None] - A[None], P[:, None] - B[None], (B - A)[None]
    cross = np.cross(r1, r2)
    d2 = (cross ** 2).sum(-1)
    unit = lambda r: r / np.maximum(np.sqrt((r ** 2).sum(-1)), 1e-6)[..., None]
    k = (r0 * (unit(r1) - unit(r2))).sum(-1)
    ok = d2 > 1e-12 * (r0 ** 2).sum(-1)
    return np.where(ok, k / (4 * np.pi * np.where(ok, d2, 1)), 0)[..., None] * cross


def lattice_velocity(P, rings, last, images):
    """Velocity at P of every ring (corners A, B, C, D; the last ones of a row shed a straight wake
    from C and D) with all its mirror images: that of an image at P is the real ring's at P's image."""
    A, B, C, D = (rings[:, k] for k in range(4))
    wake = np.array([FAR, 0, 0])
    v = np.zeros((len(P), len(A), 3))
    for sy, oy, sz, oz in images:
        Q = np.column_stack([P[:, 0], sy * (P[:, 1] - oy), sz * (P[:, 2] - oz)])
        w = segment(Q, A, B) + segment(Q, B, C) + segment(Q, D, A)
        w[:, ~last] += segment(Q, C[~last], D[~last])
        w[:, last] += segment(Q, C[last], C[last] + wake) + segment(Q, D[last] + wake, D[last])
        v += w * [1, sy, sz]
    return v


def wing_3d(alpha, h, nc=8, ns=12, plates=True, tunnel=True, ground=True, span=SPAN, rows=(2, 5)):
    """The right half of the wing (the left is a mirror image): sectional downforce at the middle of
    each strip y, and the downforce coefficient of the whole wing."""
    X, Z, _ = mean_line(alpha, h, nc)
    y = 0.5 * span * np.sin(np.linspace(0, 0.5 * np.pi, ns + 1))
    x = np.append(X[:-1] + 0.25 * np.diff(X), X[-1] + 0.25 * (X[-1] - X[-2]))
    z = np.append(Z[:-1] + 0.25 * np.diff(Z), Z[-1] + 0.25 * (Z[-1] - Z[-2]))
    rings, points, normals, last = [], [], [], []
    for i in range(nc):
        t = np.array([X[i + 1] - X[i], 0, Z[i + 1] - Z[i]])
        t /= np.linalg.norm(t)
        for j in range(ns):
            rings.append([[x[i], y[j], z[i]], [x[i], y[j + 1], z[i]], [x[i + 1], y[j + 1], z[i + 1]], [x[i + 1], y[j], z[i + 1]]])
            points.append([X[i] + 0.75 * (X[i + 1] - X[i]), 0.5 * (y[j] + y[j + 1]), Z[i] + 0.75 * (Z[i + 1] - Z[i])])
            normals.append([-t[2], 0, t[0]])
            last.append(i == nc - 1)
    if plates:  # their grid follows the wing's edge and its wake, so that the vortices meet node to node
        low = mean_line(ALPHA, h, nc)[2]
        xs, zw = np.append(x, X[0] + PLATE_L), np.append(z, z[-1])
        line = lambda k: (low + (zw - low) * k / rows[0] if k <= rows[0]
                          else zw + (low + PLATE_H - zw) * (k - rows[0]) / rows[1])
        for i in range(len(xs) - 1):
            for k in range(sum(rows)):
                a, b = line(k), line(k + 1)
                r = [[xs[i], y[-1], a[i]], [xs[i], y[-1], b[i]], [xs[i + 1], y[-1], b[i + 1]], [xs[i + 1], y[-1], a[i + 1]]]
                rings.append(r)
                points.append(np.mean(r, axis=0))
                normals.append([0, 1, 0])
                last.append(i == len(xs) - 2)
    rings, points, normals, last = np.array(rings), np.array(points), np.array(normals, float), np.array(last)
    side = [(s, i * TUNNEL_W) for s in (1, -1) for i in (range(-2, 3) if tunnel else (0,))]
    vert = [(s, 2 * j * TUNNEL_H) for s in ((1, -1) if ground else (1,)) for j in (range(-1, 2) if tunnel else (0,))]
    images = [(sy, oy, sz, oz) for sy, oy in side for sz, oz in vert]
    strength = np.linalg.solve(np.einsum("ijk,ik->ij", lattice_velocity(points, rings, last, images), normals), -normals[:, 0])
    # the force on each piece of the wing's bound vortices: strength x local velocity (Kutta-Joukowski)
    n = nc * ns
    net = strength[:n].reshape(nc, ns).copy()
    net[1:] -= strength[:n].reshape(nc, ns)[:-1]
    v = np.einsum("ijk,j->ik", lattice_velocity(0.5 * (rings[:n, 0] + rings[:n, 1]), rings, last, images), strength) + [1, 0, 0]
    force = np.cross(v, rings[:n, 1] - rings[:n, 0]) * net.reshape(-1)[:, None]
    cl = -2 * force[:, 2].reshape(nc, ns).sum(0) / np.diff(y)
    return 0.5 * (y[1:] + y[:-1]), cl, float((cl * np.diff(y)).sum() / (0.5 * span))


def section_2d(alpha, h, nc=8):
    """Downforce of the same mean line in 2D above the ground (one point vortex per piece)."""
    X, Z, _ = mean_line(alpha, h, nc)
    dx, dz = np.diff(X), np.diff(Z)
    xb, zb, xc, zc = X[:-1] + 0.25 * dx, Z[:-1] + 0.25 * dz, X[:-1] + 0.75 * dx, Z[:-1] + 0.75 * dz
    normal = np.column_stack([-dz, dx]) / np.hypot(dx, dz)[:, None]

    def velocity(x, z):
        out = 0
        for s in (1, -1):
            rx, rz = x[:, None] - xb[None], z[:, None] - s * zb[None]
            r2 = rx ** 2 + rz ** 2
            inv = np.where(r2 > 1e-14, 1 / np.where(r2 > 1e-14, r2, 1), 0) / (2 * np.pi)
            out = out + s * np.stack([rz * inv, -rx * inv], -1)
        return out
    g = np.linalg.solve(np.einsum("ijk,ik->ij", velocity(xc, zc), normal), -normal[:, 0])
    return float(-2 * ((np.einsum("ijk,j->ik", velocity(xb, zb), g)[:, 0] + 1) * g).sum())


def one_height(job):
    h, kw = job
    y, cl, CL = wing_3d(ALPHA, h, **kw)
    centre = float(np.interp(TAPPINGS, (1 - y / (0.5 * SPAN))[::-1], cl[::-1]))
    slope = (CL - wing_3d(ALPHA - 1, h, **kw)[2]) / np.radians(1)
    lo, hi = ALPHA - 10, ALPHA
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if section_2d(mid, h) < centre else (lo, mid)
    return {"h": h, "share": centre / section_2d(ALPHA, h), "k": (ALPHA - mid) / centre, "slope": slope}


def estimate():
    import validation_zerihan as vz
    start = time.time()
    y, cl, _ = wing_3d(ALPHA, 0.134, plates=False, tunnel=False, span=400.0)
    two = section_2d(ALPHA, 0.134)
    if abs(cl[0] / two - 1) > 1e-3:
        sys.exit(f"the lattice with a span of 400 chords gives {cl[0]:.4f}, the 2D section {two:.4f}: they should agree")
    with Pool(min(6, os.cpu_count() or 1)) as pool:
        best = pool.map(one_height, [(h, {}) for h in HEIGHTS], chunksize=1)
        bare = pool.map(one_height, [(h, {"plates": False}) for h in HEIGHTS], chunksize=1)
    rows = vz.load_runs(vz.RUNS)
    print("Zerihan's wing by a vortex lattice, nothing fitted. 'centre / 2D': the load at the central tappings over")
    print("that of the same section in 2D; k: degrees of incidence lost per unit of downforce (without the endplates")
    print("in brackets: more than the real wing can lose); lift slope of the whole wing per rad, against the balance.")
    print(f"{'h/c':>6s}{'centre / 2D':>12s}{'k':>7s}{'':>8s}{'lift slope':>12s}{'measured':>10s}{'difference':>11s}"
          f"{'our 2D at 3.45':>16s}{'run at alpha':>13s}")
    out = []
    for b, n in zip(best, bare):
        ours = rows[("fine", b["h"])]["force"]
        alpha = round(ALPHA - b["k"] * ours * b["share"], 2)
        m = SLOPE.get(b["h"])
        print(f"{b['h']:6.3f}{b['share']:12.3f}{b['k']:7.2f}  ({n['k']:.2f}){b['slope']:12.2f}"
              + (f"{m:10.2f}{100 * (b['slope'] / m - 1):+10.0f}%" if m else f"{'-':>10s}{'-':>11s}") + f"{ours:16.3f}{alpha:13.2f}")
        out.append({"h_over_c": f"{b['h']:.3f}", "alpha_deg": f"{alpha:.2f}", "k_deg_per_cl": f"{b['k']:.3f}",
                    "k_without_endplates": f"{n['k']:.3f}", "centre_over_2d": f"{b['share']:.4f}",
                    "lift_slope_per_rad": f"{b['slope']:.3f}", "lift_slope_measured": "" if m is None else f"{m:.2f}"})
    with open(ESTIMATE, "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    print(f"written: {os.path.normpath(ESTIMATE)} ({time.time() - start:.0f} s). Next: finite_wing.sh, in the container")


# ---------------------------------------------------------------- after the runs

def solve(k, a1, c1, a2, c2):
    """The incidence alpha = ALPHA - k Cl(alpha) with Cl on the line through (a1, c1) and (a2, c2)."""
    m = (c2 - c1) / (a2 - a1)
    return (ALPHA - k * (c1 - m * a1)) / (1 + k * m)


def compare():
    import validation_zerihan as vz
    taps = {"suction": vz.TAPS_SUCTION, "pressure": vz.TAPS_PRESSURE}
    with open(ESTIMATE, newline="") as f:
        est = {float(r["h_over_c"]): r for r in csv.DictReader(f)}
    old = vz.load_runs(vz.RUNS)
    res = []
    for h, e in est.items():
        z = vz.find(RUNS, f"h{round(h * 1000):04d}")
        if z is None:
            print(f"h/c {h}: no run found in {os.path.normpath(RUNS)}")
            continue
        a2 = float(z["alpha"])
        if abs(a2 - float(e["alpha_deg"])) > 0.006:
            sys.exit(f"h/c {h}: the run is at {a2:.2f} deg, the estimate says {e['alpha_deg']}")
        o = old[("fine", h)]
        cp, cfs = vz.surfaces(z)
        new, force = vz.downforce_from_pressures(cp, taps), -float(z["Cl"])
        a = solve(float(e["k_deg_per_cl"]), ALPHA, o["force"], a2, force)
        res.append({"h": h, "alpha": a, "2d": o["taps"], "corrected": o["taps"] + (new - o["taps"]) * (a - ALPHA) / (a2 - ALPHA),
                    "full loss": o["taps"] * float(e["centre_over_2d"]), "tripped": vz.EXPERIMENT.get(h, np.nan),
                    "free": FREE.get(h, np.nan), "sep": o["sep"], "sep_run": vz.separation(cfs), "converged": bool(z["converged"])})
    if not res:
        sys.exit("run finite_wing.sh in the container first")
    kinds = ("2d", "corrected", "full loss")
    pct = lambda v: f"{100 * (v - 1):+.1f}%" if np.isfinite(v) else "-"
    val = lambda v, d=3: f"{v:.{d}f}" if np.isfinite(v) else "-"
    print("Downforce at the central tappings: ours in 2D at 3.45 deg; corrected: at the incidence that the centre of")
    print("the finite wing feels (calculated beforehand); full loss: the 2D value times the lattice's centre / 2D. The")
    print("tunnel's: Table 15 (tripped transition) and Fig. 9b (free). Separation: start on the suction side, x/c.")
    print(f"{'h/c':>6s}{'incidence':>10s}{'2D':>8s}{'corrected':>11s}{'full loss':>11s}{'tripped':>9s}{'free':>7s}  | off the tripped: "
          f"2D{'corrected':>11s}{'full loss':>11s}  | separation: 2D, corrected run | converged")
    for r in res:
        print(f"{r['h']:6.3f}{r['alpha']:10.2f}{r['2d']:8.3f}{r['corrected']:11.3f}{r['full loss']:11.3f}{val(r['tripped']):>9s}{val(r['free'], 2):>7s}  |"
              + "".join(f"{pct(r[k] / r['tripped']):>{w}s}" for k, w in zip(kinds, (20, 11, 11)))
              + f"  |{val(r['sep'], 2):>16s}{val(r['sep_run'], 2):>15s} | {'yes' if r['converged'] else 'NO'}")
    base = next((r for r in res if r["h"] == 0.671), None)
    if base:
        print("\nDownforce gained since h/c 0.671, against the tunnel's gain:")
        print(f"{'h/c':>6s}" + "".join(f"{'tripped: 2D' if k == '2d' else k:>13s}" for k in kinds) + "".join(f"{'free: 2D' if k == '2d' else k:>13s}" for k in kinds))
        for r in res:
            if r["h"] < base["h"] and np.isfinite(r["tripped"]):
                print(f"{r['h']:6.3f}" + "".join(f"{pct((r[k] / base[k]) / (r[t] / base[t])):>13s}" for t in ("tripped", "free") for k in kinds))
    with open(RESULT, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["h_over_c", "alpha_corrected_deg", "downforce_2d", "downforce_corrected", "downforce_full_loss", "tunnel_tripped",
                    "tunnel_free", "separation_2d", "separation_corrected_run"])
        w.writerows([f"{r['h']:.3f}", f"{r['alpha']:.2f}"] + [f"{r[k]:.3f}" for k in kinds]
                    + [f"{v:.{d}f}" if np.isfinite(v) else "" for v, d in ((r["tripped"], 3), (r["free"], 2), (r["sep"], 3), (r["sep_run"], 3))] for r in res)
    print(f"\nwritten: {os.path.normpath(RESULT)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--estimate", action="store_true", help="calculate the incidences for finite_wing.sh (before the runs)")
    estimate() if p.parse_args().estimate else compare()
