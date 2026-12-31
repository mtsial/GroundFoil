#!/usr/bin/env python3
"""Do the published files give the paper's main numbers? This check computes them again, about a minute.

Usage, from the ground_effect folder (Windows), with the files of the Zenodo record and the smoothed
airfoil files in place (docs/howto.md):
    ..\\.venv\\Scripts\\python.exe check_results.py           (everything)
    ..\\.venv\\Scripts\\python.exe check_results.py --quick   (without the U-Net, a few seconds)

It is written separately from the code that made the results: its own geometry, network inputs, small
networks (in numpy), forces and errors. It takes from the project only the U-Net's layers (unet.py) and
the published files. Each line shows the paper's value and the one computed here; the program ends
with an error if one is outside its tolerance. The tolerances allow for small differences on purpose:
the U-Net's distance to the wing is computed differently here, and the drag of the surface model
depends on where exactly the nose of the wing is put.
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
FINAL = os.path.join(DATA, "unet", "final")
AIRFOILS = [os.path.join(HERE, "..", "data", k) for k in ("airfoil_database_test_smooth", "airfoil_database_smooth")]
FAILED = []
START = time.time()


def report(what, paper, here, tolerance, unit="%"):
    ok = abs(here - paper) <= tolerance
    if not ok:
        FAILED.append(what)
    print(f"[{time.time() - START:4.0f} s] {what:58s} paper {paper:<8g} here {here:<9.4g}{unit:2s}{'ok' if ok else '<-- DIFFERS'}", flush=True)


# ---------------------------------------------------------------- geometry

def airfoil(name):
    """The points of an airfoil file: one title line, then x and y."""
    path = next(p for p in (os.path.join(k, name + ".dat") for k in AIRFOILS) if os.path.isfile(p))
    with open(path, encoding="latin-1") as f:
        a = np.array([line.split() for line in f.read().splitlines()[1:] if line.strip()], float)
    return a[:-1] if np.abs(a[0] - a[-1]).max() < 1e-6 else a


def place(a, alpha, h):
    """The wing upside down, turned by alpha about its quarter chord; the ground h below its lowest point."""
    if np.hypot(*(a[0] - a[-1])) < 1e-4:
        a = a[:-1]
    x, y, c, s = a[:, 0] - 0.25, -a[:, 1], np.cos(np.radians(alpha)), np.sin(np.radians(alpha))
    p = np.column_stack([x * c - y * s + 0.25, x * s + y * c])
    return p, p[:, 1].min() - h


def shape(a):
    """The camber and the thickness at 32 points along the chord."""
    i = a[:, 0].argmin()
    upper, lower = sorted((a[:i + 1], a[i:]), key=lambda q: -q[:, 1].mean())
    x = a[:, 0].min() + np.ptp(a[:, 0]) * 0.5 * (1 - np.cos(np.pi * np.arange(1, 33) / 33))
    u, l = (np.interp(x, *q[q[:, 0].argsort(kind="stable")].T) for q in (upper, lower))
    return np.concatenate([(u + l) / 2, u - l])


def curve(p, k):
    """The Catmull-Rom curve through the points p, k steps between two points, closed by a straight base."""
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    t = (np.arange(k) / k)[:, None]
    parts = [(2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3) / 2
             for a, b, c, d in zip(q, q[1:], q[2:], q[3:])]
    return np.vstack(parts + [p[-1:], np.linspace(p[-1], p[0], 201)[1:]])


# ---------------------------------------------------------------- the samples and the models

def load_test():
    files = sorted(f for f in glob.glob(os.path.join(DATA, "dataset", "test", "**", "*.npz"), recursive=True) if "not_converged" not in f)
    out = []
    for f in files:
        with np.load(f) as d:
            r = {k: d[k] for k in ("a", "surf_xy_p", "surf_p", "surf_tau")}
            r.update({k: float(d[k]) for k in ("alpha", "h", "U", "Cl", "Cd")}, airfoil=str(d["airfoil"]))
        r["outline"], r["ground"] = place(airfoil(r["airfoil"]), r["alpha"], r["h"])
        out.append(r)
    return out


def network(folder, x):
    """A small network of the paper, in plain numpy: four hidden layers with the SiLU function."""
    import torch  # only to read the file of the weights
    w = torch.load(os.path.join(folder, "model.pt"), map_location="cpu", weights_only=True)
    w = {k: v.numpy().astype(float) for k, v in w.items()}
    with open(os.path.join(folder, "summary.json")) as f:
        s = {k: np.array(v, float) for k, v in json.load(f)["scale"].items()}
    z = (x - s["x_mean"]) / s["x_std"]
    for k in (0, 2, 4, 6):
        z = z @ w[f"{k}.weight"].T + w[f"{k}.bias"]
        z = z / (1 + np.exp(-z))
    return (z @ w["8.weight"].T + w["8.bias"]) * s["y_std"] + s["y_mean"]


def relative(pred, true):
    return 100 * np.abs(pred - true).mean() / np.abs(true).mean()


def wall_faces(r):
    """The wing's faces from their stored middles: in order along the wing, each end is twice the middle
    less the start. Returns the ends, and the middles' order in the sample."""
    c = curve(r["outline"], 40)
    order = cKDTree(c).query(r["surf_xy_p"])[1].argsort(kind="stable")
    ends = [r["outline"][0]]
    for m in r["surf_xy_p"][order]:
        ends.append(2 * m - ends[-1])
    ends = np.array(ends)
    step = np.diff(ends, axis=0)
    turn = np.sign(np.sum(ends[:-1, 0] * ends[1:, 1] - ends[1:, 0] * ends[:-1, 1]))
    return ends, order, step, turn * np.column_stack([step[:, 1], -step[:, 0]])  # outward normals, as long as the faces


def model_forces(r, y):
    """Lift and drag of the surface model's 513 outputs, added up over the wing's faces."""
    ends, _, step, normal = wall_faces(r)
    p = r["outline"]
    c = curve(p, 400)
    s = np.concatenate([[0], np.hypot(*np.diff(c, axis=0).T).cumsum()])
    last = s[(len(p) - 1) * 400]  # where the curve ends and the straight base begins
    side = s <= last
    nose = s[side][np.hypot(*(c[side] - 0.5 * (p[0] + p[-1])).T).argmax()]  # farthest from the trailing edge
    at = s[cKDTree(c).query(ends)[1]]
    at[-1] = s[-1]
    mid = 0.5 * (at[1:] + at[:-1])
    u128 = 0.5 * (1 - np.cos(np.pi * np.arange(128) / 127))
    cp, cf, base = y[:256].reshape(2, 128), y[256:512].reshape(2, 128), y[512]  # side facing the ground, side facing up
    ground_first = c[side & (s <= nose), 1].mean() < c[side & (s > nose), 1].mean()
    f = np.zeros_like(step)
    for part, direction, facing in ((mid <= nose, -1, 0 if ground_first else 1), ((mid > nose) & (mid <= last), 1, 1 if ground_first else 0)):
        u = (nose - mid[part]) / nose if direction < 0 else (mid[part] - nose) / (last - nose)
        f[part] = -np.interp(u, u128, cp[facing])[:, None] * normal[part] + direction * np.interp(u, u128, cf[facing])[:, None] * step[part]
    f[mid > last] = -base * normal[mid > last]
    return f.sum(0)[::-1]


def signed_distance(p, ground):
    """The distance of the 128 x 128 grid points to the wing (points 0.0002 chords apart) or the ground, negative inside."""
    g = -1 + np.arange(128) / 64
    x, y = (v.ravel() for v in np.meshgrid(g + 0.5, g, indexing="ij"))
    q = np.vstack([p, p[:1]])
    s = np.concatenate([[0], np.hypot(*np.diff(q, axis=0).T).cumsum()])
    t = np.arange(0, s[-1], 0.0002)
    d = cKDTree(np.column_stack([np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])])).query(np.column_stack([x, y]))[0]
    inside = np.zeros(len(x), bool)
    for a, b in zip(q, q[1:]):  # a point is inside if a line from it crosses the outline an odd number of times
        cross = (a[1] > y) != (b[1] > y)
        if cross.any():
            inside[cross] ^= x[cross] < a[0] + (y[cross] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
    d = np.minimum(d, np.abs(y - ground))
    return np.where(inside | (y < ground), -d, d).reshape(128, 128)


def unet(test):
    """The field errors and the downforce of the U-Net, for its two seeds."""
    import torch
    from unet import TurbNetG  # the layers of Thuerey et al.
    torch.set_num_threads(4)
    x, true = np.zeros((len(test), 3, 128, 128), np.float32), np.zeros((len(test), 3, 128, 128))
    for i, r in enumerate(test):
        a, U = r["a"], r["U"]
        solid = a[2] > 0.5
        x[i] = a[0] / 100, signed_distance(r["outline"], r["ground"]), a[2]
        true[i] = np.where(solid, 0, a[3] - a[3][~solid].mean()) / U ** 2 / 4.65, a[4] / U / 2.04, a[5] / U / 2.37
    solid = x[:, 2] > 0.5
    wing = solid & ~solid.all(1, keepdims=True)
    below, above = np.zeros_like(wing), np.zeros_like(wing)  # air cells directly below and above the wing
    below[:, :, :-1] = wing[:, :, 1:] & ~solid[:, :, :-1]
    above[:, :, 1:] = wing[:, :, :-1] & ~solid[:, :, 1:]
    lift = lambda p: 2 / 64 * (p * below - p * above).sum((1, 2))
    size, errors, forces = np.abs(true), [], []
    for seed in ("s0", "s1"):
        net = TurbNetG(channelExponent=5)
        net.load_state_dict(torch.load(os.path.join(FINAL, "final_unet", "f1_scratch_" + seed, "model.pt"), map_location="cpu", weights_only=True))
        net.eval()
        with torch.no_grad():
            out = np.concatenate([net(torch.from_numpy(x[k:k + 6])).numpy() for k in range(0, len(x), 6)]).astype(float)
        d = np.abs(out - true)
        errors.append([100 * np.mean(d[:, c].sum((1, 2, 3)) / size[:, c].sum((1, 2, 3))) for c in (slice(0, 3), slice(0, 1), slice(1, 3))])
        forces.append(1.034 * lift(out[:, 0] * 4.65) - 0.0005)
    return np.mean(errors, 0), forces


# ---------------------------------------------------------------- the checks

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--quick", action="store_true", help="leave out the U-Net")
    args = ap.parse_args()
    names = lambda sub: {re.match(r"(.+)_h\d+_a", os.path.basename(f)).group(1) for f in
                         glob.glob(os.path.join(DATA, "dataset", sub, "w*", "*.npz"))}
    train, test = names("train"), load_test()
    cl, cd = np.array([r["Cl"] for r in test]), np.array([r["Cd"] for r in test])
    foil = np.array([r["airfoil"] for r in test])
    report("test samples", 102, len(test), 0, "")
    report("test airfoils", 28, len(set(foil)), 0, "")
    report("test airfoils that are also in the training data", 0, len(train & set(foil)), 0, "")

    forces = []
    for r in test:
        _, order, step, normal = wall_faces(r)
        f = -r["surf_p"][order][:, None] * normal - r["surf_tau"][order, :2] * np.hypot(*step.T)[:, None]
        forces.append(f.sum(0) / (0.5 * r["U"] ** 2))
    forces = np.array(forces)
    report("forces from the stored surface data: downforce", 0.005, relative(forces[:, 1], cl), 0.003)
    report("forces from the stored surface data: drag", 0.3, relative(forces[:, 0], cd), 0.05)

    x = np.array([np.concatenate([shape(airfoil(r["airfoil"])), [r["h"], np.log(r["h"]), r["alpha"], r["U"]]]) for r in test])
    run = lambda folder: [network(os.path.join(FINAL, folder, s), x) for s in ("s0", "s1")]
    lift, drag, surface = [y[:, 0] for y in run("baseline_cl_openfoam")], [y[:, 0] for y in run("baseline_cd")], run("surface_model")
    surface = np.array([[model_forces(r, y) for r, y in zip(test, seed)] for seed in surface])
    mean = lambda preds, true: np.mean([relative(p, true) for p in preds])
    report("downforce network", 1.24, mean(lift, cl), 0.01)
    report("drag network", 1.60, mean(drag, cd), 0.01)
    report("surface model: downforce", 1.18, mean(surface[:, :, 0], cl), 0.03)
    report("surface model: drag", 7.5, mean(surface[:, :, 1], cd), 0.3)
    each = lambda preds, true: np.mean([np.abs(p - true) for p in preds], 0)  # per sample, the mean of the two seeds
    e_net, e_drag, e_surface_drag = each(lift, cl), each(drag, cd), each(surface[:, :, 1], cd)
    report("drag network closer than the surface model, of 102", 97, (e_drag < e_surface_drag).sum(), 2, "")
    report("   its Wilcoxon test, log10 of p", np.log10(3e-17), np.log10(wilcoxon(e_drag, e_surface_drag).pvalue), 1, "")
    low = np.array([r["h"] for r in test]) < 0.08
    report("downforce network below h/c 0.08", 1.9, 100 * e_net[low].mean() / np.abs(cl[low]).mean(), 0.06)

    if not args.quick:
        field, preds = unet(test)
        report("U-Net: field error", 0.99, field[0], 0.01)
        report("U-Net: pressure", 6.8, field[1], 0.1)
        report("U-Net: velocity", 0.79, field[2], 0.01)
        report("U-Net: downforce from its pressure", 3.97, mean(preds, cl), 0.05)
        e_unet = each(preds, cl)
        report("downforce network closer than the U-Net, of 102", 90, (e_net < e_unet).sum(), 2, "")
        closer = [e_net[foil == n].mean() < e_unet[foil == n].mean() for n in set(foil)]
        report("   the same by airfoil, of 28", 28, sum(closer), 0, "")
    if FAILED:
        sys.exit(f"\n{len(FAILED)} number(s) differ: " + "; ".join(FAILED))
    print("\nall the numbers agree with the paper")


if __name__ == "__main__":
    main()
