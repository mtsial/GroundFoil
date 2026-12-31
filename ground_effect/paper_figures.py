#!/usr/bin/env python3
"""The figures of the paper: the set-up and the mesh, the dataset, the validation against the
high-resolution LES and the wind tunnel, what each surrogate takes and gives, the surrogates on the
test samples (errors by ride height, incidence and speed; flow fields; pressure and friction along
the wing; learning curves) and on the two ride-height sweeps, and where the downforce peaks.

Usage, from the ground_effect folder (Windows):
    ..\\.venv\\Scripts\\python.exe paper_figures.py                  (all the figures, about a minute)
    ..\\.venv\\Scripts\\python.exe paper_figures.py errors sweeps    (one or more, by name)
Names: setup, dataset, validation, models, errors, fields, surface, learning, sweeps, peaks. Writes
fig_<name>.pdf and fig_<name>.png into --out (default data/paper_figures) and prints the numbers
that the text of the paper quotes.

Needs the smoothed airfoil files and the files of the Zenodo record (docs/howto.md says where they
go), and the tables in results/. Two inputs are not public: the LES data of the NACA 4412, which
belong to their authors (without them, the figure of the validation shows our simulation alone), and
the coordinates of the Tyrrell 026 wing. What the figures show of that wing comes from tables without
its shape: results/validation_zerihan.csv (validation_zerihan.py), results/surface_tyrrell026.csv
(written here when its sample is there) and the sweep tables.
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")  # write to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Arc, Rectangle

GE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(GE)
RESULTS = os.path.join(ROOT, "results")
OUT = os.path.join(GE, "data", "paper_figures")  # --out

# Colours: three hues that colour-blind readers can tell apart, the inks and greys, and the blue ramp
# for a sequential scale. Reference data (LES, experiment) is drawn in ink, the other CFD (CFL3D) in
# grey, our results in the hues.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, SOLID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#f0efec"
BLUE_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6",
             "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
FULL = 396 / 72.27  # inches (13.92 cm): the text width of Physics of Fluids in REVTeX (396 pt), where the
# figures are printed at 100%, so the sizes below are print sizes. AIP: text >= 8 pt, lines >= 0.5 pt.
MIN_PT, MIN_LW = 8, 0.5


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.minor.width": 0.5, "ytick.minor.width": 0.5, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlepad": 4,
        "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-",
        "legend.frameon": False, "legend.handlelength": 1.8, "legend.borderaxespad": 0.3,
        "lines.linewidth": 1.2, "lines.markersize": 4, "lines.markeredgewidth": 0.8,
        "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def title(ax, letter, text=""):
    ax.set_title(rf"$\mathbf{{({letter})}}$ {text}", loc="left")


def check(fig, name):
    """AIP's rules at print size (the figures are drawn at the width they are printed): every text
    drawn at MIN_PT or more, every line at MIN_LW or more (rasterized artists, such as the mesh, are
    images and left out); also any text that leaves the figure or overlaps another text."""
    from matplotlib.collections import Collection
    from matplotlib.colors import to_rgba_array
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.text import Text
    drawn = {Text: [], Line2D: [], Patch: [], Collection: []}
    originals = {cls: cls.draw for cls in drawn}

    def recorder(cls):
        def draw(self, renderer, *args, **kwargs):
            drawn[cls].append(self)
            return originals[cls](self, renderer, *args, **kwargs)
        return draw

    for cls in drawn:
        cls.draw = recorder(cls)
    try:
        fig.canvas.draw()
    finally:
        for cls, f in originals.items():
            cls.draw = f
    renderer = fig.canvas.get_renderer()
    problems = []
    texts = [t for t in dict.fromkeys(drawn[Text]) if t.get_visible() and t.get_text().strip()]
    small = sorted({(t.get_fontsize(), t.get_text()[:30]) for t in texts if t.get_fontsize() < MIN_PT - 1e-6})
    problems += [f"text {s:g} pt: {txt!a}" for s, txt in small]

    def visible_edge(colours):
        c = to_rgba_array(colours) if len(colours) else np.zeros((0, 4))
        return len(c) and c[:, 3].max() > 0

    thin = set()
    for ln in dict.fromkeys(drawn[Line2D]):
        if not ln.get_visible() or ln.get_rasterized():
            continue
        if ln.get_linestyle() not in ("None", "", " ") and 0 < ln.get_linewidth() < MIN_LW - 1e-6:
            thin.add(f"line {ln.get_linewidth():g} pt ({ln.get_label()[:20]})")
        if ln.get_marker() not in (None, "None", "", " ") and 0 < ln.get_markeredgewidth() < MIN_LW - 1e-6 \
                and visible_edge([ln.get_markeredgecolor()]):
            thin.add(f"marker edge {ln.get_markeredgewidth():g} pt ({ln.get_label()[:20]})")
    for p in dict.fromkeys(drawn[Patch]):
        if p.get_visible() and not p.get_rasterized() and 0 < p.get_linewidth() < MIN_LW - 1e-6 \
                and visible_edge([p.get_edgecolor()]):
            thin.add(f"{type(p).__name__} edge {p.get_linewidth():g} pt")
    for c in dict.fromkeys(drawn[Collection]):
        if not c.get_visible() or c.get_rasterized():
            continue
        if not len(c.get_paths()):  # an empty collection (e.g. a colorbar's unused dividers) draws nothing
            continue
        lws = [w for w in np.atleast_1d(c.get_linewidths()) if w > 0]
        if lws and min(lws) < MIN_LW - 1e-6 and visible_edge(c.get_edgecolors()):
            thin.add(f"{type(c).__name__} lines {min(lws):g} pt")
    problems += sorted(thin)

    boxes = [(t, t.get_window_extent(renderer)) for t in texts]
    W, H = fig.bbox.width, fig.bbox.height
    for t, b in boxes:
        if b.x0 < -0.5 or b.y0 < -0.5 or b.x1 > W + 0.5 or b.y1 > H + 0.5:
            problems.append(f"outside the figure: {t.get_text()[:30]!a}")
    pad = 0.5  # pixels: boxes that only touch are fine
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            if a.x0 + pad < b.x1 and b.x0 + pad < a.x1 and a.y0 + pad < b.y1 and b.y0 + pad < a.y1:
                problems.append(f"overlap: {boxes[i][0].get_text()[:25]!a} / {boxes[j][0].get_text()[:25]!a}")
    w, h = fig.get_size_inches()
    sizes = [t.get_fontsize() for t in texts]
    print(f"check fig_{name}: {w:.2f} x {h:.2f} in, {len(texts)} texts at {min(sizes):g}-{max(sizes):g} pt; "
          + (f"{len(problems)} problem(s):" if problems else "OK"))
    for p in problems:
        print("   ", p)


def save(fig, name):
    check(fig, name)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_{name}.{ext}"), dpi=600 if ext == "pdf" else 200)
    plt.close(fig)
    print(f"saved {os.path.join(OUT, 'fig_' + name)}.pdf and .png")


# ---------------------------------------------------------------- figure 1: set-up and mesh

# The mesh of the standard case (NACA 23012, 4 deg, h/c 0.2, 30 m/s): from the Zenodo record, or from
# verification.sh (its run ground_medium)
MESH_CASE = next((p for p in (os.path.join(GE, "data", "mesh_naca23012"), os.path.join(GE, "work", "worker33"))
                  if os.path.isdir(p)), os.path.join(GE, "data", "mesh_naca23012"))


def geo_outline(path):
    """The wing's outline as gmsh drew it: the spline through the airfoil's points of airfoil.geo
    (Point 1000 onwards; the domain's corners are 1900-1903), closed by the straight base."""
    from surface_data import catmull_rom
    with open(path) as f:
        pts = re.findall(r"Point\(1[0-8]\d\d\) = \{\s*([-\d.eE+]+),\s*([-\d.eE+]+),", f.read())
    return catmull_rom(np.array(pts, dtype=float))


def mesh_panel(ax, polys, centres, xl, yl, ground_y, outline):
    near = ((centres[:, 0] > xl[0] - 0.1) & (centres[:, 0] < xl[1] + 0.1)
            & (centres[:, 1] > yl[0] - 0.1) & (centres[:, 1] < yl[1] + 0.1))
    ax.add_collection(PolyCollection([polys[k] for k in np.where(near)[0]], facecolors="none",
                                     edgecolors=INK, linewidths=0.12, rasterized=True))
    ax.fill(outline[:, 0], outline[:, 1], color=MUTED, lw=0)
    if yl[0] < ground_y:
        ax.axhspan(yl[0] - 1, ground_y, color=SOLID, lw=0)
        ax.axhline(ground_y, color=INK, lw=1.0)
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(MUTED)


def fig_setup():
    import groundGen
    from plot_mesh import read_msh2

    fig = plt.figure(figsize=(FULL, 2.6))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.42], wspace=0.12, left=0.095, right=0.995,
                             bottom=0.14, top=0.92)
    right = outer[1].subgridspec(2, 2, height_ratios=[1.45, 1.0], hspace=0.28, wspace=0.08)

    # (a) the set-up, to scale: NACA 23012 at alpha = 8 deg, h/c = 0.2
    ax = fig.add_subplot(outer[0])
    alpha, h = 8.0, 0.2
    ar = groundGen.load_airfoil(os.path.join(ROOT, "data", "airfoil_database_smooth", "naca23012.dat"))
    pts, ground_y = groundGen.place_airfoil(ar, alpha, h)
    ax.axhspan(-1.2, ground_y, xmin=0, xmax=1, color=SOLID, lw=0)
    ax.add_patch(Rectangle((-0.5, -1), 2, 2, fill=False, ec=BLUE, lw=0.9))
    ax.text(-0.45, 0.95, "sampled window,\n" r"$128\times128$ points", color=BLUE, fontsize=8, va="top",
            linespacing=1.15)
    ax.plot([-1.0, 1.7], [ground_y, ground_y], color=INK, lw=1.2)
    for x0 in np.arange(-0.98, 1.7, 0.07):  # hatching under the ground
        ax.plot([x0, x0 - 0.045], [ground_y, ground_y - 0.045], color=INK2, lw=0.5)
    ax.fill(pts[:, 0], pts[:, 1], color=INK2, lw=0)
    # incidence: chord line and horizontal through the quarter chord
    r = 1.08
    ax.plot([0.25, 0.25 + r + 0.1], [0, 0], color=MUTED, lw=0.6)
    ax.plot([0.25, 0.25 + (r + 0.1) * np.cos(np.radians(alpha))], [0, (r + 0.1) * np.sin(np.radians(alpha))],
            color=MUTED, lw=0.6)
    ax.add_patch(Arc((0.25, 0), 2 * r, 2 * r, theta1=0, theta2=alpha, color=INK, lw=0.7))
    ax.text(0.25 + (r + 0.04) * np.cos(np.radians(alpha / 2)), (r + 0.04) * np.sin(np.radians(alpha / 2)),
            r"$\alpha$", fontsize=8, va="center", ha="left")
    ax.plot(0.25, 0, "o", ms=2.6, mfc="white", mec=INK, mew=0.6, zorder=5)
    # ride height
    k = int(np.argmin(pts[:, 1]))
    xl, yl = pts[k]
    ax.annotate("", xy=(xl, ground_y), xytext=(xl, yl),
                arrowprops=dict(arrowstyle="<|-|>", color=INK, lw=0.7, shrinkA=0, shrinkB=0,
                                mutation_scale=6))
    ax.text(xl + 0.05, 0.5 * (yl + ground_y), r"$h$", fontsize=8, va="center")
    # oncoming flow and moving ground
    for y in (0.55, 0.25, -0.05):
        ax.annotate("", xy=(-0.55, y), xytext=(-0.93, y),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, mutation_scale=7))
    ax.text(-0.74, 0.62, r"$U_\infty$", fontsize=8, ha="center", va="bottom")
    ax.annotate("", xy=(1.03, ground_y - 0.17), xytext=(0.53, ground_y - 0.17),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, mutation_scale=7))
    ax.text(0.5, ground_y - 0.22, r"ground moving at $U_\infty$", fontsize=8, ha="center", va="top")
    ax.set_xlim(-1.0, 1.62)
    ax.set_ylim(-1.06, 1.06)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([-0.5, 0, 0.5, 1, 1.5])
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xlabel(r"$x/c$")
    ax.set_ylabel(r"$y/c$", labelpad=1)
    title(ax, "a", "Set-up")

    # (b)-(d) the default mesh of the standard test case
    polys, _ = read_msh2(os.path.join(MESH_CASE, "airfoil.msh"))
    centres = np.array([np.mean(p, axis=0) for p in polys])
    outline = geo_outline(os.path.join(MESH_CASE, "airfoil.geo"))
    ground = float(re.search(r"YMin = ([-\d.]+)", open(os.path.join(MESH_CASE, "airfoil.geo")).read()).group(1)) + 0.01
    le, te = outline[np.argmin(outline[:, 0])], outline[np.argmax(outline[:, 0])]
    ax = fig.add_subplot(right[0, :])
    mesh_panel(ax, polys, centres, (-0.22, 1.22), (ground - 0.015, 0.29), ground, outline)
    title(ax, "b", f"Mesh ({len(polys):,} cells), NACA 23012, $\\alpha=4^\\circ$, $h/c=0.2$")
    ax = fig.add_subplot(right[1, 0])
    mesh_panel(ax, polys, centres, (le[0] - 0.032, le[0] + 0.038), (le[1] - 0.028, le[1] + 0.018), ground, outline)
    title(ax, "c", "Leading edge")
    ax = fig.add_subplot(right[1, 1])
    mesh_panel(ax, polys, centres, (te[0] - 0.042, te[0] + 0.028), (te[1] - 0.026, te[1] + 0.02), ground, outline)
    title(ax, "d", "Trailing edge")
    print(f"set-up: ground at y/c {ground_y:.3f} (alpha {alpha}, h/c {h}); mesh: {len(polys)} cells, "
          f"{sum(len(p) == 4 for p in polys)} quadrilaterals")
    save(fig, "setup")


# ---------------------------------------------------------------- figure 2: the dataset

def read_csvs(pattern):
    rows = []
    for f in sorted(glob.glob(pattern)):
        with open(f, newline="") as fh:
            rows += list(csv.DictReader(fh))
    return rows


def shape_stats(name, dirs):
    """Largest camber (signed) and largest thickness, in percent of the chord."""
    from baseline_cl import airfoil_points, shape_features
    n = 200
    f = shape_features(airfoil_points(name, dirs), n)
    camber, thick = f[:n], f[n:]
    return 100 * camber[np.argmax(np.abs(camber))], 100 * thick.max()


TYRRELL_SHAPE = (2.95, 12.61)  # its largest camber and thickness (% of the chord): its coordinates are not public


def fig_dataset():
    import unet_data
    runs = read_csvs(os.path.join(GE, "data", "dataset", "train", "w*", "samples.csv"))
    tests = read_csvs(os.path.join(GE, "data", "dataset", "test", "w*", "samples.csv"))
    h = np.array([float(r["h_over_c"]) for r in runs])
    a = np.array([float(r["alpha_deg"]) for r in runs])
    ok = np.array([r["converged"] == "1" for r in runs])
    cl = np.array([float(r["Cl"]) for r in runs])
    U = np.array([float(r["U"]) for r in runs])
    print(f"dataset: {len(runs)} training runs, {ok.sum()} converged ({100 * ok.mean():.1f}%), "
          f"{len({r['airfoil'] for r, o in zip(runs, ok) if o})} airfoils; test {len(tests)} runs, "
          f"{sum(r['converged'] == '1' for r in tests)} converged")
    print(f"   ranges of the converged runs: h/c {h[ok].min():.3f}-{h[ok].max():.3f}, alpha {a[ok].min():.2f}-"
          f"{a[ok].max():.2f}, U {U[ok].min():.1f}-{U[ok].max():.1f}, -Cl {(-cl[ok]).min():.3f}-{(-cl[ok]).max():.3f}")

    # (a) and (b) side by side, each with its colour bar; (c) across the second row (three panels in one
    # row were too narrow for 8 pt text)
    fig = plt.figure(figsize=(FULL, 3.75))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.9], left=0.075, right=0.93, bottom=0.095, top=0.95,
                          hspace=0.55, wspace=0.42)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]

    # (a) share of the runs that did not converge, by ride height and incidence
    ax = axes[0]
    he, ae = np.geomspace(0.05, 0.6, 9), np.linspace(0, 10, 11)
    total, _, _ = np.histogram2d(h, a, (he, ae))
    bad, _, _ = np.histogram2d(h[~ok], a[~ok], (he, ae))
    share = 100 * bad / np.maximum(total, 1)
    top = 10 * np.ceil(share.max() / 10)
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    m = ax.pcolormesh(he, ae, share.T, cmap=cmap, vmin=0, vmax=top, edgecolors="white", linewidth=0.6)
    ax.set_xscale("log")
    ax.set_xticks([0.05, 0.1, 0.2, 0.4, 0.6], ["0.05", "0.1", "0.2", "0.4", "0.6"])
    ax.minorticks_off()
    ax.set(xlabel=r"$h/c$", ylabel=r"$\alpha$ (deg)", yticks=[0, 2, 4, 6, 8, 10])
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(m, ax=ax, pad=0.03, fraction=0.07, aspect=18)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=8, labelcolor=INK2)
    cb.set_label("not converged (%)", fontsize=8, color=INK2)
    title(ax, "a", "Runs that did not converge")
    print(f"   not converged by h/c bin (all alpha): "
          + ", ".join(f"{he[i]:.3f}-{he[i + 1]:.3f}: {100 * bad[i].sum() / total[i].sum():.0f}%" for i in range(len(he) - 1)))
    print(f"   not converged, h/c < 0.1 and alpha > 7: {100 * (~ok[(h < 0.1) & (a > 7)]).mean():.0f}%; "
          f"h/c > 0.2: {100 * (~ok[h > 0.2]).mean():.1f}%")

    # (b) downforce of the converged samples against the ride height, coloured by the incidence
    ax = axes[1]
    oranges = LinearSegmentedColormap.from_list("orange", plt.get_cmap("Oranges")(np.linspace(0.3, 1.0, 64)))
    order = np.argsort(a[ok])
    sc = ax.scatter(h[ok][order], -cl[ok][order], c=a[ok][order], cmap=oranges, vmin=0, vmax=10, s=1.5,
                    lw=0, rasterized=True)
    ax.set_xscale("log")
    ax.set_xticks([0.05, 0.1, 0.2, 0.4, 0.6], ["0.05", "0.1", "0.2", "0.4", "0.6"])
    ax.minorticks_off()
    ax.set(xlabel=r"$h/c$", ylabel=r"downforce coefficient $-C_l$")
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    cb = fig.colorbar(sc, ax=ax, pad=0.03, fraction=0.07, aspect=18, ticks=[0, 2, 4, 6, 8, 10])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=8, labelcolor=INK2)
    cb.set_label(r"$\alpha$ (deg)", fontsize=8, color=INK2)
    title(ax, "b", "Converged samples")
    print("   median -Cl of the converged samples by h/c bin: " + ", ".join(
        f"{he[i]:.3f}-{he[i + 1]:.3f}: {np.median(-cl[ok & (h >= he[i]) & (h < he[i + 1])]):.2f}" for i in range(len(he) - 1)))

    # (c) the airfoils: largest camber and thickness, training and test, and the two sweep wings
    ax = axes[2]
    dirs = list(unet_data.AIRFOIL_DIRS)
    train_names = sorted({r["airfoil"] for r, o in zip(runs, ok) if o})
    test_names = sorted({r["airfoil"] for r in tests if r["converged"] == "1"})
    tr = np.array([shape_stats(n, dirs) for n in train_names])
    te = np.array([shape_stats(n, dirs) for n in test_names])
    ax.scatter(tr[:, 0], tr[:, 1], s=3, color=MUTED, lw=0, label=f"training ({len(tr):,})", rasterized=True)
    ax.scatter(te[:, 0], te[:, 1], s=14, color=BLUE, edgecolors="white", linewidths=0.5,
               label=f"test ({len(te)})", zorder=3)
    for name, col, mk, text in [("naca4412", ORANGE, "D", "NACA 4412"), ("tyrrell026", AQUA, "s", "Tyrrell 026")]:
        c, t = TYRRELL_SHAPE if name == "tyrrell026" else shape_stats(name, dirs)
        ax.scatter([c], [t], s=22, marker=mk, color=col, edgecolors="white", linewidths=0.6, zorder=4, label=text)
        print(f"   {text}: camber {c:.2f}%, thickness {t:.2f}%")
    ax.set(xlabel="largest camber (% chord)", ylabel="largest thickness (% chord)", xticks=[-5, 0, 5, 10, 15],
           ylim=(0, 62), yticks=[0, 10, 20, 30, 40, 50, 60])
    ax.grid(True)
    ax.set_axisbelow(True)
    # the legend in two rows above the thickest airfoil (ah93w480b, 47.9% at 3.4% camber), which the
    # "test" marker of a one-column legend hid; short handles, as they are markers only
    ax.legend(loc="upper right", ncol=2, handletextpad=0.15, handlelength=0.8, columnspacing=0.6,
              borderaxespad=0.15, markerscale=1.2)
    title(ax, "c", "Airfoils")
    print(f"   training airfoils: camber {tr[:, 0].min():.1f} to {tr[:, 0].max():.1f}%, thickness "
          f"{tr[:, 1].min():.1f} to {tr[:, 1].max():.1f}%; test: camber {te[:, 0].min():.1f} to {te[:, 0].max():.1f}%,"
          f" thickness {te[:, 1].min():.1f} to {te[:, 1].max():.1f}%")
    save(fig, "dataset")


# ---------------------------------------------------------------- figure 3: validation

LES = os.path.join(ROOT, "data", "wing_les", "WingData", "naca4412.mat")  # not public (see the top)
LES_RUN = os.path.join(GE, "data", "verification", "free_cellLimited", "naca4412_free_a+0500_U0100.npz")


def sorted_side(x, v, sel):
    o = np.argsort(x[sel])
    return x[sel][o], v[sel][o]


def fig_validation():
    from scipy.io import loadmat
    import validate_les as vl
    import validation_zerihan as vz

    fig, axes = plt.subplots(2, 3, figsize=(FULL, 5.0))
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.165, top=0.95, wspace=0.36, hspace=0.5)

    # (a)-(c) free air: NACA 4412, alpha 5 deg, Re 1e6, against the LES
    les = None  # {True: suction side, False: pressure side}: x/c, Cp, Cf
    if os.path.isfile(LES):
        mat = loadmat(LES, simplify_cells=True)
        les = {True: vl.les_side(mat, "top10n"), False: vl.les_side(mat, "bot10n")}
    else:
        print("validation: no LES data (not public): panels (a) to (c) show our simulation alone")
    r = vl.rans(LES_RUN)
    print(f"LES case: our run |Cl| {r['Cl']:.4f}, Cd {r['Cd']:.4f}")
    ax = axes[0, 0]
    for top in (True, False):
        if les:
            ax.plot(les[top][0], -les[top][1], "o", ms=2.8, mfc="none", mec=INK, mew=0.6, label="LES" if top else None)
        x, cp = sorted_side(r["xp"], r["cp"], r["top_p"] == top)
        ax.plot(x, -cp, "-", color=BLUE, lw=1.1, label="RANS, this work" if top else None)
    ax.set(xlim=(0, 1), ylim=(-1.1, 2.0), xlabel=r"$x/c$", ylabel=r"$-C_p$")
    ax.axhline(0, color=GRID, lw=0.6, zorder=0)
    ax.legend(loc="upper right")
    ax.text(0.97, -0.97, "NACA 4412\n" r"$\alpha=5^\circ$, $Re=10^6$", ha="right", va="bottom", color=INK2)
    title(ax, "a", "Surface pressure")
    for k, (top, name) in enumerate([(True, "suction"), (False, "pressure")]):
        ax = axes[0, 1 + k]
        x, cf = sorted_side(r["xt"], r["cf"], r["top_t"] == top)
        end = x <= 0.99  # not drawn: the spike at the corner of the blunt trailing edge
        if les:
            ax.plot(les[top][0], 1e3 * les[top][2], "o", ms=2.8, mfc="none", mec=INK, mew=0.6, label="LES")
        ax.plot(x[end], 1e3 * cf[end], "-", color=BLUE, lw=1.1, label="RANS, this work")
        ax.set(xlim=(0, 1), ylim=(0, 12 if top else 6), xlabel=r"$x/c$", ylabel=r"$C_f\times10^{3}$")
        ax.grid(True, axis="y")
        ax.set_axisbelow(True)
        title(ax, "bc"[k], f"Friction, {name} side")
        if not les:
            continue
        xl, cpl, cfl = les[top]
        xs, cps = sorted_side(r["xp"], r["cp"], r["top_p"] == top)
        dcp = np.mean(np.abs(np.interp(xl, xs, cps) - cpl))
        dcf = np.mean(np.abs(np.interp(xl, x, cf) - cfl))
        print(f"   {name} side, 15-98% chord: mean |dCp| {dcp:.4f}; mean |dCf| {dcf:.6f} = "
              f"{100 * dcf / np.mean(cfl):.1f}% of the mean LES Cf ({np.mean(cfl):.5f})")

    # (d)-(f) ground effect: Tyrrell 026 against Zerihan (2001)
    rows = vz.load_table()
    studies = {h: vz.mesh_study(rows, h) for h in vz.HEIGHTS}
    heights = sorted(h for h in vz.HEIGHTS if h is not None and h < 1)
    fine = [rows[("fine", h)] for h in heights]
    medium = [rows[("medium", h)] for h in heights]
    gci = [studies[h]["gci_fine"] * f["force"] if studies[h] else 0.0 for h, f in zip(heights, fine)]
    eh = sorted(h for h in vz.EXPERIMENT if h < 1)
    ch = sorted(h for h in vz.CFL3D if h is not None)

    ax = axes[1, 0]
    ax.plot(ch, [vz.CFL3D[h] for h in ch], "-o", color=MUTED, lw=1.0, ms=3, mfc="white", mew=0.8,
            label="2D RANS, CFL3D")
    ax.plot(heights, [m["force"] for m in medium], "-", color=BLUE, lw=0.8, alpha=0.55, label="this work, default mesh")
    ax.errorbar(heights, [f["force"] for f in fine], yerr=gci, fmt="-o", color=BLUE, lw=1.1, ms=3,
                elinewidth=0.8, capsize=1.8, label="this work, fine mesh")
    ax.plot(eh, [vz.EXPERIMENT[h] for h in eh], "s", ms=3.6, mfc="none", mec=INK, mew=0.8, label="experiment")
    ax.set(xlim=(0, 0.7), ylim=(0.8, 1.8), xlabel=r"$h/c$", ylabel=r"downforce coefficient $-C_l$",
           xticks=[0, 0.2, 0.4, 0.6])
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    # one legend for the bottom row, under it: (e) and (f) use the same symbols
    handles, labels = ax.get_legend_handles_labels()
    want = ["experiment", "2D RANS, CFL3D", "this work, fine mesh", "this work, default mesh"]
    fig.legend([handles[labels.index(w)] for w in want],
               ["experiment (Zerihan 2001)", "2D RANS, CFL3D (Zerihan 2001)", "this work, fine mesh",
                "this work, default mesh"], loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0),
               handlelength=1.8, columnspacing=2.0)
    ax.text(0.68, 1.77, "Tyrrell 026", ha="right", va="top", color=INK2)
    title(ax, "d", "Downforce")

    ax = axes[1, 1]
    ref = 0.671
    taps = {h: rows[("fine", h)]["taps"] for h in heights}
    ax.plot(ch, [vz.CFL3D[h] / vz.CFL3D[ref] for h in ch], "-o", color=MUTED, lw=1.0, ms=3, mfc="white", mew=0.8,
            label="2D RANS, CFL3D")
    ax.plot(heights, [taps[h] / taps[ref] for h in heights], "-o", color=BLUE, lw=1.1, ms=3,
            label="this work, at the tappings")
    ax.plot(eh, [vz.EXPERIMENT[h] / vz.EXPERIMENT[ref] for h in eh], "s", ms=3.6, mfc="none", mec=INK, mew=0.8,
            label="experiment")
    ax.set(xlim=(0, 0.7), ylim=(0.95, 1.65), xlabel=r"$h/c$", ylabel=r"$C_l(h)\,/\,C_l(h/c=0.671)$",
           xticks=[0, 0.2, 0.4, 0.6])
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    title(ax, "e", "Gain near the ground")

    ax = axes[1, 2]
    sep = [(h, rows[("fine", h)]["sep"]) for h in heights if np.isfinite(rows[("fine", h)]["sep"])]
    sep_m = [(h, rows[("medium", h)]["sep"]) for h in heights if np.isfinite(rows[("medium", h)]["sep"])]
    ax.plot(*zip(*sep_m), "-", color=BLUE, lw=0.8, alpha=0.55, label="this work, default mesh")
    ax.plot(*zip(*sep), "-o", color=BLUE, lw=1.1, ms=3, label="this work, fine mesh")
    ax.plot(*zip(*vz.OIL_FLOW), "s", ms=3.6, mfc="none", mec=INK, mew=0.8, label="experiment, oil flow")
    ax.set(xlim=(0, 0.24), ylim=(0.5, 1.02), xlabel=r"$h/c$", ylabel=r"separation, $x/c$",
           xticks=[0, 0.05, 0.1, 0.15, 0.2])
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    title(ax, "f", "Start of separation")

    print("Tyrrell 026 (fine mesh): h/c, ours, GCI, vs experiment at the tappings, vs CFL3D, gain vs experiment, "
          "default vs fine, separation vs oil flow")
    oil = dict(vz.OIL_FLOW)
    for h, f, m, g in zip(heights, fine, medium, gci):
        e, c = vz.EXPERIMENT.get(h), vz.CFL3D.get(h)
        gain = (taps[h] / taps[ref]) / (e / vz.EXPERIMENT[ref]) - 1 if e else np.nan
        print(f"   {h:.3f} {f['force']:.3f} {100 * g / f['force']:5.2f}%"
              f" {100 * (f['taps'] / e - 1) if e else np.nan:+6.1f}% {100 * (f['force'] / c - 1) if c else np.nan:+6.1f}%"
              f" {100 * gain:+5.1f}% {100 * (m['force'] / f['force'] - 1):+5.2f}%"
              f" {f['sep'] - oil[h] if h in oil else np.nan:+.3f}")
    save(fig, "validation")


# ---------------------------------------------------------------- figures 4-8: the surrogates

UNET_DIR = os.path.join(GE, "data", "unet")
TEST = os.path.join(GE, "data", "dataset", "test")
TYRRELL_SAMPLE = os.path.join(GE, "data", "sweep_tyrrell026", "h0134", "tyrrell026_h0134_a+0345_U0100.npz")
WINGS = (("naca4412", "NACA 4412"), ("tyrrell026", "Tyrrell 026"))
# Each model keeps its colour and marker in every figure: categorical slots 1-4 (slot 4, yellow,
# is below 3:1 contrast on white, so its series always carry a marker and a label).
YELLOW = "#eda100"
COLOURS = {"unet": BLUE, "force": ORANGE, "surface": AQUA, "gp": YELLOW}
MARKERS = {"unet": "s", "force": "^", "surface": "o", "gp": "D"}
NAMES = {"unet": "U-Net (from its pressure)", "force": "downforce network", "surface": "surface model",
         "gp": "Gaussian process"}

# The final models and their tables, from the Zenodo record
FINAL_DIR = os.path.join(UNET_DIR, "final")
MODELS = {
    "unet": [os.path.join(FINAL_DIR, "final_unet", f"f1_scratch_s{s}") for s in (0, 1)],
    "force": os.path.join(FINAL_DIR, "baseline_cl_openfoam"),  # the downforce network
    "drag": os.path.join(FINAL_DIR, "baseline_cd"),
    "surface": os.path.join(FINAL_DIR, "surface_model"),
    "gp": os.path.join(FINAL_DIR, "gp"),
    "unet_sweeps": {w: os.path.join(RESULTS, f"sweep_{w}_final.csv") for w, _ in WINGS},
    "unet_curve": os.path.join(FINAL_DIR, "final_unet", "learning_curve.csv"),
    "cl_curve": os.path.join(FINAL_DIR, "cl_learning_curve.csv"),
}


def read_keyed(path, key="file"):
    with open(path, newline="") as f:
        return {r[key]: r for r in csv.DictReader(f)}


def grid_line(m):
    """The straight line that maps the U-Net's Cl (from the pressure on the grid) to OpenFOAM's,
    fitted over the training samples (baseline_cl.compare)."""
    with open(os.path.join(m["force"], "compare.json")) as f:
        return json.load(f)["grid_to_openfoam_line"]


def test_errors(m):
    """Per test sample: the conditions, OpenFOAM's force coefficients, and each model's absolute
    error, the mean over its two seeds (as baseline_cl.compare); the U-Net's field errors."""
    line = grid_line(m)
    force = [read_keyed(os.path.join(m["force"], f"s{s}", "errors_test.csv")) for s in (0, 1)]
    surf = [read_keyed(os.path.join(m["surface"], f"s{s}", "errors_test.csv")) for s in (0, 1)]
    unet = [read_keyed(os.path.join(r, "errors_test.csv")) for r in m["unet"]]
    files = sorted(force[0])
    if any(sorted(t) != files for t in force + surf + unet):
        sys.exit("the models' errors_test.csv list different samples")

    def col(t, k):
        return np.array([float(t[f][k]) for f in files])

    cl = col(force[0], "cl_openfoam")
    if np.abs(col(surf[0], "cl_openfoam") - cl).max() > 1e-4:
        sys.exit("the downforce network and the surface model were tested against different forces")
    cd, cm = col(surf[0], "cd_openfoam"), col(surf[0], "cm_surface")
    return {"files": files, "h": col(force[0], "h_over_c"), "alpha": col(force[0], "alpha_deg"),
            "U": col(force[0], "U"), "cl": cl, "cd": cd, "cm": cm,
            "unet": np.mean([np.abs(np.polyval(line, col(t, "cl_pred")) - cl) for t in unet], axis=0),
            "force": np.mean([np.abs(col(t, "cl_pred") - cl) for t in force], axis=0),
            "surface": np.mean([np.abs(col(t, "cl_pred") - cl) for t in surf], axis=0),
            "surface_cd": np.mean([np.abs(col(t, "cd_pred") - cd) for t in surf], axis=0),
            "surface_cm": np.mean([np.abs(col(t, "cm_pred") - cm) for t in surf], axis=0),
            "field_p": np.mean([col(t, "error_p") for t in unet], axis=0),
            "field_v": np.mean([col(t, "error_v") for t in unet], axis=0),
            "field_all": np.mean([col(t, "error_all") for t in unet], axis=0)}


def at_percentile(err, q, upper=False):
    """The sample at the q-th percentile of the errors: the one at the nearest rank. The median of an even
    number of samples lies halfway between two: the one with the smaller error, or the larger with upper."""
    rank = q / 100 * (len(err) - 1)
    return int(np.argsort(err, kind="stable")[int(np.floor(rank + 0.5) if upper else np.ceil(rank - 0.5))])


def binned(values, edges, err, ref=None):
    """Per bin of values: the mean error (fields), or the mean absolute error over the mean |ref|
    (forces, as in the text), and the number of samples."""
    out = []
    for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        sel = (values >= lo) & ((values < hi) if k < len(edges) - 2 else (values <= hi))
        out.append((err[sel].mean() / (1 if ref is None else np.abs(ref[sel]).mean()), int(sel.sum())))
    return out


def log_h_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks([0.05, 0.1, 0.2, 0.4, 0.6], ["0.05", "0.1", "0.2", "0.4", "0.6"])
    ax.minorticks_off()


def tidy(ax, grid="y"):
    ax.grid(True, axis=grid)
    ax.set_axisbelow(True)


def fig_errors(m):
    """(a)-(c) the U-Net's field error and (d)-(f) the downforce error of the three models on the
    test samples, by ride height, incidence and speed."""
    from baseline_cl import H_BINS
    t = test_errors(m)
    cl_mean = np.abs(t["cl"]).mean()
    print(f"errors on the {len(t['files'])} test samples: field error {100 * t['field_all'].mean():.2f}% "
          f"(pressure {100 * t['field_p'].mean():.2f}%, velocity {100 * t['field_v'].mean():.2f}%); downforce: "
          + ", ".join(f"{NAMES[k]} {100 * t[k].mean() / cl_mean:.2f}%" for k in ("unet", "force", "surface"))
          + f"; surface model drag {100 * t['surface_cd'].mean() / np.abs(t['cd']).mean():.1f}%, moment "
          f"{100 * t['surface_cm'].mean() / np.abs(t['cm']).mean():.1f}%")
    conds = [("h", H_BINS, r"$h/c$"), ("alpha", (0, 2.5, 5, 7.5, 10), r"$\alpha$ (deg)"),
             ("U", (10, 20, 30, 40, 50), r"$U_\infty$ (m/s)")]
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 4.4), sharex="col")
    fig.subplots_adjust(left=0.08, right=0.975, bottom=0.165, top=0.945, wspace=0.3, hspace=0.32)
    for k, (key, edges, xlabel) in enumerate(conds):
        v = t[key]
        x = [np.sqrt(lo * hi) if key == "h" else 0.5 * (lo + hi) for lo, hi in zip(edges[:-1], edges[1:])]
        ax = axes[0, k]
        for field, ls, mfc, name in (("field_p", "-", BLUE, "pressure"), ("field_v", "--", "white", "velocity")):
            ax.plot(x, [100 * e for e, _ in binned(v, edges, t[field])], ls, color=BLUE, marker="o", ms=3.4,
                    mfc=mfc, mew=0.8, label=name)
        ax.set_yscale("log")
        ax.set_yticks([0.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"])
        ax.minorticks_off()
        ax.set_ylim(0.4, 14)
        if k == 0:
            ax.set_ylabel("U-Net field error (%)")
            ax.legend(loc="center right")
        tidy(ax)
        title(ax, "abc"[k], "Field error by " + xlabel.split(" (")[0])
        ax = axes[1, k]
        for model in ("unet", "force", "surface"):
            ax.plot(x, [100 * e for e, _ in binned(v, edges, t[model], t["cl"])], "-", color=COLOURS[model],
                    marker=MARKERS[model], ms=3.6, mec="white", mew=0.5, label=NAMES[model])
        ax.set_ylim(bottom=0)
        ax.set_xlabel(xlabel)
        if k == 0:
            ax.set_ylabel("downforce error (%)")
            fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0),
                       handlelength=2.0, columnspacing=1.8)
        tidy(ax)
        title(ax, "def"[k], "Downforce error by " + xlabel.split(" (")[0])
        if key == "h":
            log_h_axis(ax)
        else:
            ax.set_xticks(list(edges))
        print(f"   by {key}: " + "; ".join(
            f"{lo:g}-{hi:g} (n={n}): field p {100 * ep:.1f}%, v {100 * ev:.2f}%, -Cl "
            + "/".join(f"{100 * b[0]:.1f}" for b in bs) + "%"
            for (lo, hi), (ep, n), (ev, _), *bs in zip(
                zip(edges[:-1], edges[1:]), binned(v, edges, t["field_p"]), binned(v, edges, t["field_v"]),
                *[binned(v, edges, t[mo], t["cl"]) for mo in ("unet", "force", "surface")])))
    print("   (-Cl errors: U-Net/downforce network/surface model)")
    save(fig, "errors")


def _oklab(rgb):
    lin = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    lms = np.cbrt(lin @ np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                                  [0.2119034982, 0.6806995451, 0.1073969566],
                                  [0.0883024619, 0.2817188376, 0.6299787005]]).T)
    return lms @ np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                           [1.9779984951, -2.4285922050, 0.4505937099],
                           [0.0259040371, 0.7827717662, -0.8086757660]]).T


def _linear_rgb(lab):
    lms = (lab @ np.array([[1, 0.3963377774, 0.2158037573], [1, -0.1055613458, -0.0638541728],
                           [1, -0.0894841775, -1.2914855480]]).T) ** 3
    return lms @ np.array([[4.0767416621, -3.3077115913, 0.2309699292],
                           [-1.2684380046, 2.6097574011, -0.3413193965],
                           [-0.0041960863, -0.7034186147, 1.7076147010]]).T


def diverging_cmap():
    """The palette's diverging pair, blue <-> red, through its grey midpoint: the blue arm is the
    blue ramp, the red arm the same steps of lightness and chroma at the hue of the palette's red
    (chroma reduced where that red is outside sRGB)."""
    def rgb(hexes):
        return np.array([[int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)] for h in hexes])

    a, b = _oklab(rgb(["#e34948"]))[0, 1:]
    hue = np.array([a, b]) / np.hypot(a, b)  # direction of the red in the OKLab colour plane
    red = []
    for L, a, b in _oklab(rgb(BLUE_RAMP)):  # light -> dark, as the ramp
        def fits(c):
            lin = _linear_rgb(np.array([L, *(c * hue)]))
            return bool(np.all((lin >= -1e-9) & (lin <= 1 + 1e-9)))
        c = np.hypot(a, b)
        if not fits(c):  # the largest chroma below the blue's that sRGB can show
            lo, hi = 0.0, c
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if fits(mid) else (lo, mid)
            c = lo
        lin = np.clip(_linear_rgb(np.array([L, *(c * hue)])), 0, 1)
        red.append(np.where(lin > 0.0031308, 1.055 * lin ** (1 / 2.4) - 0.055, 12.92 * lin))
    colours = list(rgb(BLUE_RAMP)[::-1]) + [rgb([SOLID])[0]] + red  # dark blue -> grey -> dark red
    return LinearSegmentedColormap.from_list("blue_red", colours, N=256)


def fig_fields(m):
    """Pressure and streamwise velocity of three test samples, at the 10th, 50th and 90th percentile
    of the first U-Net's field error: the simulation, the U-Net and their difference. Two figures,
    fig_fields_p and fig_fields_ux."""
    import torch
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Polygon
    import field_figure as ff
    import unet_data
    from predict import load_model
    torch.set_num_threads(4)
    net, kind = load_model(os.path.join(m["unet"][0], "model.pt"))
    files = [os.path.relpath(f, TEST).replace(os.sep, "/") for f in unet_data.sample_files(TEST)]
    data, pred, err, cl_pred, cl_cfd = ff.evaluate(net, kind, TEST, files)
    line = grid_line(m)
    picks = [(q, at_percentile(err, q)) for q in (10, 50, 90)]
    cmap = diverging_cmap()
    sim_all, net_all = ff.physical(data["targets"]), ff.physical(pred)
    # Sizes: each field panel shows the 2 chords of the grid by WINDOW chords above the ground, and
    # the figure's height is set so that the panels fill their cells (no stretched gaps).
    window, ratios, wspace, hspace = 1.0, [1, 1, 0.045, 0.3, 1, 0.045], 0.07, 0.42
    left, right, top_in, bottom_in = 0.035, 0.915, 0.36, 0.34
    unit = (right - left) * FULL / (sum(ratios) + wspace * (len(ratios) - 1) * sum(ratios) / len(ratios))
    panel_h = unit * window / 2
    height = 3 * panel_h + 2 * hspace * panel_h + top_in + bottom_in
    for name, c, middle, label in (("p", 0, 0.0, r"$(p-\bar{p})\,/\,\frac{1}{2}\rho U_\infty^2$"),
                                   ("ux", 1, 1.0, r"$u_x/U_\infty$")):
        fig = plt.figure(figsize=(FULL, height))
        gs = fig.add_gridspec(3, 6, width_ratios=ratios, left=left, right=right, bottom=bottom_in / height,
                              top=1 - top_in / height, wspace=wspace, hspace=hspace)
        for r, (q, i) in enumerate(picks):
            with np.load(os.path.join(TEST, *data["file"][i].split("/"))) as d:
                outline, ground_y = unet_data.wing_outline(d)
            mask = data["inputs"][i][2] > 0.5
            sim, out = sim_all[i][c], net_all[i][c]
            lim = float(max(np.abs(sim[~mask] - middle).max(), np.abs(out[~mask] - middle).max()))
            diff = out - sim
            dlim = float(np.percentile(np.abs(diff[~mask]), 99.5))  # a few cells at the wall would hide the rest
            y0 = max(-1.0, ground_y - 0.05)
            panels = ((sim, TwoSlopeNorm(middle, middle - lim, middle + lim), 0, "Simulation (OpenFOAM)"),
                      (out, TwoSlopeNorm(middle, middle - lim, middle + lim), 1, "U-Net"),
                      (diff, TwoSlopeNorm(0.0, -dlim, dlim), 4, "U-Net $-$ simulation"))
            for k, (field, norm, column, head) in enumerate(panels):
                ax = fig.add_subplot(gs[r, column])
                ax.set_facecolor(MUTED)  # the grid's solid cells (the mask), as the network sees them
                # each value belongs to its grid point x = -0.5 + 2i/128 (groundGen.grid_x): the pixel
                # is centred on it, half a cell (1/128 chords) below and to the left of the plain extent
                im = ax.imshow(np.ma.masked_where(mask.T, field.T), origin="lower", cmap=cmap, norm=norm,
                               extent=[-0.5 - 1 / 128, 1.5 - 1 / 128, -1 - 1 / 128, 1 - 1 / 128],
                               interpolation="nearest")
                ax.add_patch(Polygon(outline, closed=True, facecolor="none", edgecolor=INK, lw=0.5))  # exact shape
                ax.axhline(ground_y, color=INK, lw=0.6)
                ax.set_xlim(-0.5, 1.5)
                ax.set_ylim(y0, y0 + window)
                ax.set_aspect("equal")
                if r == 2:
                    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
                else:
                    ax.set_xticks([])
                ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(True)
                    s.set_color(MUTED)
                if r == 2:
                    ax.set_xlabel(r"$x/c$", labelpad=1)
                if r == 0:
                    fig.text(0.5 * (ax.get_position().x0 + ax.get_position().x1), 1 - 0.07 / height, head,
                             ha="center", va="top", fontsize=8)
                if k == 0:
                    ax.set_title(rf"$\mathbf{{({'abc'[r]})}}$ {q}th percentile of the field error: "
                                 rf"{data['airfoil'][i]}, $h/c={data['h'][i]:.3f}$, "
                                 rf"$\alpha={data['alpha'][i]:.1f}^\circ$, $U_\infty={data['U'][i]:.0f}$ m/s; "
                                 rf"field error {100 * err[i]:.2f}%", loc="left", fontsize=8, pad=6)
                else:
                    cb = fig.colorbar(im, cax=fig.add_subplot(gs[r, 2 if k == 1 else 5]),
                                      extend="neither" if k == 1 else "both")
                    cb.outline.set_visible(False)
                    cb.ax.tick_params(length=2, width=0.5, labelsize=8, labelcolor=INK2, pad=1.5)
                    cb.ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
                    if r == 1 and k == 1:
                        cb.set_label(label, fontsize=8, color=INK2, labelpad=2)
            if name == "p":
                print(f"fields: {q}th percentile {data['file'][i]}: field error {100 * err[i]:.2f}%, -Cl from "
                      f"the grid {-cl_cfd[i]:.3f} simulated, {-cl_pred[i]:.3f} U-Net "
                      f"({-np.polyval(line, cl_pred[i]):.3f} mapped to OpenFOAM's)")
        save(fig, f"fields_{name}")


TYRRELL_CURVES = os.path.join(RESULTS, "surface_tyrrell026.csv")


def tyrrell_curves(net, summary):
    """As surface_report.curves for the Tyrrell 026 at h/c 0.134: from its sample if it is there (its wing
    shape is not public), and then written to TYRRELL_CURVES; else read from that table."""
    import surface_report
    import unet_data
    keys = ("xc", "cp", "cf", "cp_pred", "cf_pred")
    if os.path.isfile(TYRRELL_SAMPLE):
        c = surface_report.curves(TYRRELL_SAMPLE, net, summary, unet_data.AIRFOIL_DIRS)
        with open(TYRRELL_CURVES, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["side", "x_over_c", "cp", "cf", "cp_surface_model", "cf_surface_model"])
            for j, side in enumerate(("ground", "up")):
                w.writerows([side, *(f"{v:.7g}" for v in row)] for row in zip(*(c[k][j] for k in keys)))
    with open(TYRRELL_CURVES, newline="") as f:
        rows = list(csv.reader(f))[1:]
    part = {side: np.array([r[1:] for r in rows if r[0] == side], float) for side in ("ground", "up")}
    out = {k: [part[side][:, i] for side in ("ground", "up")] for i, k in enumerate(keys)}
    out["rec"] = {"airfoil": "tyrrell026", "h_file": 0.134, "alpha": 3.45}
    return out


def fig_surface(m):
    """Pressure and friction along the wing, the simulation against the surface model (seed 0):
    test samples at the 10th, 50th and 90th percentile of its Cp error, and the Tyrrell 026."""
    import torch
    import baseline_cl
    import surface_report
    import unet_data
    folder = os.path.join(m["surface"], "s0")
    with open(os.path.join(folder, "summary.json")) as f:
        summary = json.load(f)
    st = summary["settings"]
    net = baseline_cl.make_net(len(summary["scale"]["x_mean"]), st["width"], st["depth"], 4 * st["points"] + 1)
    net.load_state_dict(torch.load(os.path.join(folder, "model.pt"), map_location="cpu", weights_only=True))
    net.eval()
    rows = list(csv.DictReader(open(os.path.join(folder, "errors_test.csv"), newline="")))
    err = np.array([float(r["cp_error"]) for r in rows])
    picks = []
    for q in (10, 50, 90):
        i = at_percentile(err, q, upper=True)  # of the two at the median, kc135d is a near copy of a training airfoil
        picks.append((f"{q}th percentile", os.path.join(TEST, *rows[i]["file"].split("/"))))
    picks.append(("Tyrrell 026", TYRRELL_SAMPLE))
    fig, axes = plt.subplots(2, 4, figsize=(FULL, 3.8), sharex=True)
    fig.subplots_adjust(left=0.075, right=0.965, bottom=0.19, top=0.85, wspace=0.42, hspace=0.18)
    for k, (note, path) in enumerate(picks):
        c = tyrrell_curves(net, summary) if k == 3 else surface_report.curves(path, net, summary, unet_data.AIRFOIL_DIRS)
        r = c["rec"]
        for j, side in enumerate(("ground", "up")):
            axes[0, k].plot(c["xc"][j], -c["cp"][j], "-", color=INK, lw=0.9, label="simulation" if j == 0 else None)
            axes[0, k].plot(c["xc"][j], -c["cp_pred"][j], ls=(0, (3.2, 1.6)), color=AQUA, lw=1.2,
                            label="surface model" if j == 0 else None)
            axes[1, k].plot(c["xc"][j], 1e3 * c["cf"][j], "-", color=INK, lw=0.9)
            axes[1, k].plot(c["xc"][j], 1e3 * c["cf_pred"][j], ls=(0, (3.2, 1.6)), color=AQUA, lw=1.2)
        head = "Tyrrell 026" if k == 3 else f"{r['airfoil']}\n{note}"
        axes[0, k].set_title(rf"$\mathbf{{({'abcd'[k]})}}$ {head}" + "\n"
                             + rf"$h/c={r['h_file']:.3f}$, $\alpha={r['alpha']:.1f}^\circ$", loc="left", fontsize=8)
        # friction: the scale of the curves behind the leading edge (the peaks at the nose are cut off)
        behind = [x >= 0.03 for x in c["xc"]]
        vals = np.concatenate([1e3 * np.concatenate([c[key][j][behind[j]] for j in (0, 1)]) for key in ("cf", "cf_pred")])
        pad = 0.12 * (vals.max() - vals.min())
        axes[1, k].set_ylim(min(vals.min(), 0) - pad, vals.max() + pad)
        axes[1, k].axhline(0, color=MUTED, lw=0.6, zorder=0)
        axes[1, k].set_xlabel(r"$x/c$")
        for ax in axes[:, k]:
            tidy(ax)
            ax.set_xlim(0, 1)
            ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        if k == 0:  # which curve is which side
            at = int(np.argmin(np.abs(c["xc"][0] - 0.3)))
            axes[0, k].annotate("side facing\nthe ground", xy=(c["xc"][0][at], -c["cp"][0][at]), xytext=(0.24, 0.5),
                                textcoords="axes fraction", fontsize=8, color=INK2, va="center",
                                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5, shrinkA=1, shrinkB=1))
            at = int(np.argmin(np.abs(c["xc"][1] - 0.55)))
            axes[0, k].annotate("side facing up", xy=(c["xc"][1][at], -c["cp"][1][at]), xytext=(0.38, 0.07),
                                textcoords="axes fraction", fontsize=8, color=INK2, va="center",
                                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5, shrinkA=1, shrinkB=1))
        e_cp = np.mean(np.abs(np.concatenate(c["cp_pred"]) - np.concatenate(c["cp"])))
        e_cf = np.mean(np.abs(np.concatenate(c["cf_pred"]) - np.concatenate(c["cf"])))
        print(f"surface: {note}: {os.path.basename(path)}, mean |dCp| {e_cp:.4f}, mean |dCf| {e_cf:.2e}")
    axes[0, 0].set_ylabel(r"$-C_p$")
    axes[1, 0].set_ylabel(r"$C_f\times10^{3}$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, ["simulation (OpenFOAM)", "surface model"], loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, 0.0), handlelength=2.4, columnspacing=2.0)
    save(fig, "surface")


def mean_range(rows, key, scale=100):
    """Per number of training samples: the mean and the range over the seeds."""
    ns = sorted({int(float(r["n_train"])) for r in rows})
    vals = [[scale * float(r[key]) for r in rows if int(float(r["n_train"])) == n] for n in ns]
    return np.array(ns), np.array([np.mean(v) for v in vals]), np.array([min(v) for v in vals]), np.array([max(v) for v in vals])


def fig_learning(m):
    """(a) the U-Net's field error and (b) the downforce error of every model against the number of
    training samples, on the test samples: mean and range of two seeds."""
    with open(m["unet_curve"], newline="") as f:
        unet = [r for r in csv.DictReader(f) if r["start"] == "scratch"]
    with open(m["cl_curve"], newline="") as f:
        cl_rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 3.0))
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.275, top=0.915, wspace=0.28)
    ax = axes[0]
    for key, ls, mfc, name in (("test_p", "-", BLUE, "pressure"), ("test_v", "--", "white", "velocity")):
        n, mean, lo, hi = mean_range(unet, key)
        ax.fill_between(n, lo, hi, color=BLUE, alpha=0.16, lw=0)
        ax.plot(n, mean, ls, color=BLUE, marker="o", ms=3.4, mfc=mfc, mew=0.8, label=name)
        slope = np.polyfit(np.log(n), np.log(mean), 1)[0]
        print(f"learning: U-Net {name} error " + ", ".join(f"{a}: {b:.2f}%" for a, b in zip(n, mean))
              + f"; slope {slope:.2f} on log-log axes")
    ax.set(ylabel="U-Net field error (%)", xlabel="training samples")
    ax.legend(loc="upper right")
    title(ax, "a", "Field error")
    ax = axes[1]
    series = [("unet", "unet", "-", COLOURS["unet"]), ("network", "force", "-", COLOURS["force"]),
              ("gp", "gp", "-", COLOURS["gp"])]
    series += [(g, "gp", "--", COLOURS["gp"]) for g in sorted({r["model"] for r in cl_rows}) if g.startswith("gp") and g != "gp"]
    for model, kind, ls, colour in series:
        rs = [r for r in cl_rows if r["model"] == model]
        if not rs:
            continue
        n, mean, lo, hi = mean_range(rs, "test_cl_error")
        ax.fill_between(n, lo, hi, color=colour, alpha=0.16, lw=0)
        label = NAMES[kind] + (f", shape as {model[2:]} components" if ls == "--" else "")
        ax.plot(n, mean, ls, color=colour, marker=MARKERS[kind], ms=3.6, mec="white" if ls == "-" else colour,
                mfc=colour if ls == "-" else "white", mew=0.6, label=label)
        cover = [r for r in rs if r.get("test_within_2sd")]
        print(f"learning: {model} downforce error " + ", ".join(f"{a}: {b:.2f}%" for a, b in zip(n, mean))
              + (f"; within 1.96 sd: {min(100 * float(r['test_within_2sd']) for r in cover):.0f}-"
                 f"{max(100 * float(r['test_within_2sd']) for r in cover):.0f}%" if cover else ""))
    ax.set(ylabel="downforce error (%)", xlabel="training samples")
    # the legend of (b) under both panels: inside, its longest entry did not fit at 8 pt
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0),
               handlelength=2.2, columnspacing=1.6)
    title(ax, "b", "Downforce error")
    fig.subplots_adjust(right=0.985)
    for ax, rows in zip(axes, (unet, cl_rows)):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ns = sorted({int(float(r["n_train"])) for r in rows if int(float(r["n_train"])) > 0})
        ax.set_xticks(ns, [f"{n:,}" for n in ns])
        ax.minorticks_off()
        ax.set_yticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
        tidy(ax, "both")
    save(fig, "learning")


def fig_sweeps(m):
    """The two wings outside the database across ride heights: downforce, the deviation of each
    model from OpenFOAM, and the drag (surface model, and the drag network
    when the models include one). Mean and range of two seeds."""
    line = grid_line(m)
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 4.6), sharex=True)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.19, top=0.945, wspace=0.36, hspace=0.3)
    for row, (wing, wname) in enumerate(WINGS):
        u = read_keyed(m["unet_sweeps"][wing], "run")
        f = read_keyed(os.path.join(m["force"], f"sweep_{wing}.csv"), "run")
        s = read_keyed(os.path.join(m["surface"], f"sweep_{wing}.csv"), "run")
        runs = sorted(s, key=lambda r: float(s[r]["h_over_c"]))
        missing = [r for r in runs if r not in u or r not in f]
        if missing:
            sys.exit(f"{wing}: runs {missing} missing from the U-Net's or the downforce network's sweep table")
        col = lambda t, k: np.array([float(t[r][k]) for r in runs])
        h, cfd = col(s, "h_over_c"), col(s, "downforce")
        if max(np.abs(col(f, "downforce") - cfd).max(), np.abs(col(u, "downforce") - cfd).max()) > 1e-3:
            sys.exit(f"{wing}: the sweep tables hold different OpenFOAM forces")
        to_of = lambda d: line[0] * d - line[1]  # -Cl from the grid -> OpenFOAM's (Cl = a Cl_grid + b)
        models = {"unet": [to_of(col(u, k)) for k in ("downforce_unet", "unet_min", "unet_max")],
                  "force": [col(f, k) for k in ("downforce_net", "net_min", "net_max")],
                  "surface": [col(s, k) for k in ("downforce_model", "model_min", "model_max")]}
        gp_note = ""
        if m.get("gp"):  # the Gaussian process: its band is 1.96 standard deviations, not the range of two seeds
            g = read_keyed(os.path.join(m["gp"], f"sweep_{wing}.csv"), "run")
            if [r for r in runs if r not in g] or np.abs(col(g, "downforce") - cfd).max() > 1e-3:
                sys.exit(f"{wing}: the Gaussian process's sweep table has other runs or another OpenFOAM downforce")
            gm, gs = col(g, "gp"), col(g, "gp_sd")
            models["gp"] = [gm, gm - 1.96 * gs, gm + 1.96 * gs]
            gp_note = (f"; Gaussian process within 1.96 sd at {int(sum(np.abs(gm - cfd) <= 1.96 * gs))} of {len(runs)}, "
                       f"sd {100 * (gs / cfd).min():.1f}-{100 * (gs / cfd).max():.1f}% of the downforce")
        ax = axes[row, 0]
        ax.plot(h, cfd, "-o", color=INK, lw=1.0, ms=3.2, mfc="white", mew=0.8, label="OpenFOAM", zorder=4)
        for k, (mean, lo, hi) in models.items():
            if k == "gp":  # its uncertainty here, on the downforce: in the middle panel it would set the scale
                ax.fill_between(h, lo, hi, color=COLOURS[k], alpha=0.22, lw=0)
            ax.plot(h, mean, "-", color=COLOURS[k], lw=0.9, marker=MARKERS[k], ms=3.0, mec="white", mew=0.5,
                    label="downforce or drag network" if k == "force" else NAMES[k])  # the drag panels share it
        ax.set_ylabel(r"downforce $-C_l$")
        tidy(ax)
        title(ax, "ad"[row], f"{wname}: downforce")
        ax = axes[row, 1]
        ax.axhline(0, color=INK, lw=0.8)
        for k, (mean, lo, hi) in models.items():
            if k != "gp":  # the range of the two seeds (the Gaussian process's band is in the left panel)
                ax.fill_between(h, 100 * (lo / cfd - 1), 100 * (hi / cfd - 1), color=COLOURS[k], alpha=0.16, lw=0)
            ax.plot(h, 100 * (mean / cfd - 1), "-", color=COLOURS[k], lw=0.9, marker=MARKERS[k], ms=3.0,
                    mec="white", mew=0.5)
        ax.set_ylabel("model $-$ OpenFOAM (%)")
        tidy(ax)
        title(ax, "be"[row], f"{wname}: downforce error")
        ax = axes[row, 2]
        cd = col(s, "cd")
        mean, lo, hi = (col(s, k) for k in ("cd_model", "cd_model_min", "cd_model_max"))
        ax.plot(h, cd, "-o", color=INK, lw=1.0, ms=3.2, mfc="white", mew=0.8, zorder=4)
        ax.fill_between(h, lo, hi, color=AQUA, alpha=0.16, lw=0)
        ax.plot(h, mean, "-", color=AQUA, lw=0.9, marker=MARKERS["surface"], ms=3.0, mec="white", mew=0.5)
        drag_note = ""
        if m.get("drag"):  # the drag network: the downforce network's colour and marker
            d = read_keyed(os.path.join(m["drag"], f"sweep_{wing}.csv"), "run")
            if [r for r in runs if r not in d] or np.abs(col(d, "drag") - cd).max() > 1e-6:
                sys.exit(f"{wing}: the drag network's sweep table has other runs or another OpenFOAM drag")
            dmean, dlo, dhi = (col(d, k) for k in ("drag_net", "net_min", "net_max"))
            ax.fill_between(h, dlo, dhi, color=COLOURS["force"], alpha=0.16, lw=0)
            ax.plot(h, dmean, "-", color=COLOURS["force"], lw=0.9, marker=MARKERS["force"], ms=3.0, mec="white",
                    mew=0.5, zorder=5)  # above OpenFOAM's line, which it hides otherwise
            drag_note = (f"; drag network {100 * np.mean(np.abs(dmean / cd - 1)):.1f}% "
                         f"(largest {100 * np.max(np.abs(dmean / cd - 1)):.1f}%)")
        ax.set_ylabel(r"drag $C_d$")
        ax.set_ylim(bottom=0)
        tidy(ax)
        title(ax, "cf"[row], f"{wname}: drag")
        for ax in axes[row]:
            log_h_axis(ax)
        best = h[np.argmax(cfd)]
        print(f"sweep {wing}: {len(runs)} runs, h/c {h.min():.3f}-{h.max():.3f}; mean |model - OpenFOAM|/OpenFOAM: "
              + ", ".join(f"{NAMES[k]} {100 * np.mean(np.abs(v[0] / cfd - 1)):.2f}% (largest "
                          f"{100 * np.max(np.abs(v[0] / cfd - 1)):.1f}%)" for k, v in models.items())
              + f"; surface model drag {100 * np.mean(np.abs(mean / cd - 1)):.1f}% "
                f"(largest {100 * np.max(np.abs(mean / cd - 1)):.1f}%)" + drag_note)
        print(f"   largest downforce at h/c {best:.3f} (OpenFOAM); "
              + ", ".join(f"{NAMES[k]} {h[np.argmax(v[0])]:.3f}" for k, v in models.items()) + gp_note)
    for ax in axes[1]:
        ax.set_xlabel(r"$h/c$")
    lim = max(max(abs(v) for v in ax.get_ylim()) for ax in axes[:, 1])  # the same scale for both wings
    for ax in axes[:, 1]:
        ax.set_ylim(-lim, lim)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), handlelength=2.0,
               columnspacing=1.6)  # two rows: five entries in one did not fit at 8 pt
    save(fig, "sweeps")


# ---------------------------------------------------------------- the surrogates at a glance (section 4)

MODELS_SAMPLE = "w0/goe331_h0209_a+0713_U0362.npz"  # the test sample that fig_models shows


def fig_models(m):
    """What each surrogate takes and gives, shown for one test sample. (a) The U-Net: its three input
    images, the network, its predicted fields, and the air cells next to the wing whose pressure
    gives the downforce. (b) The models on 68 numbers (the camber and the thickness at 32 points,
    the ride height, its logarithm, the incidence and the speed): the downforce network, the surface
    model with its predicted curves, and the Gaussian process."""
    import torch
    from matplotlib.colors import ListedColormap, TwoSlopeNorm
    from matplotlib.patches import Circle, FancyArrowPatch, Rectangle as Box
    import baseline_cl
    import field_figure as ff
    import surface_report
    import unet_data
    from predict import load_model
    torch.set_num_threads(4)

    W, H = FULL, 4.5
    fig = plt.figure(figsize=(W, H))
    ov = fig.add_axes([0, 0, 1, 1], zorder=-1)  # the drawing layer, in inches from the bottom left
    ov.set_xlim(0, W)
    ov.set_ylim(0, H)
    ov.axis("off")

    def axes_at(x, y, w, h):
        return fig.add_axes([x / W, y / H, w / W, h / H])

    def arrow(x0, y0, x1, y1):
        ov.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, color=MUTED,
                                     lw=0.8, shrinkA=0, shrinkB=0))

    def note(x, y, text, size=8, colour=INK2, **kw):
        ov.text(x, y, text, fontsize=size, color=colour, **{"ha": "center", "va": "top", **kw})

    def frame(ax):
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color(MUTED)
            s.set_linewidth(0.5)

    def network(x0, x1, yc, h, colour, n_out):
        """A fully connected network: the inputs, four hidden layers and the outputs."""
        layers = [4, 5, 5, 5, 5, n_out]
        pts = [[(x, yc + (k - (n - 1) / 2) * h / 4) for k in range(n)]
               for x, n in zip(np.linspace(x0, x1, len(layers)), layers)]
        for a, b in zip(pts[:-1], pts[1:]):
            for p in a:
                for q in b:
                    ov.plot([p[0], q[0]], [p[1], q[1]], color=colour, lw=0.5, alpha=0.45)
        for layer in pts:
            for p in layer:
                ov.add_patch(Circle(p, 0.021, facecolor=colour, edgecolor="white", lw=0.5, zorder=3))

    def unet_sketch(x0, yc, colour):
        """Blocks of the encoder (each level half the resolution of the one above), the bottom of the
        U and the decoder, with the skip connections from each encoder level to its decoder level."""
        heights, widths, step = [0.62, 0.44, 0.30, 0.20], [0.05, 0.065, 0.08, 0.095], 0.15
        tops = []
        for lev in range(4):
            c, hh, ww = yc - 0.11 * lev, heights[lev], widths[lev]
            tops.append(c + hh / 2)
            for x in {x0 + step * lev, x0 + step * (6 - lev)}:
                ov.add_patch(Box((x - ww / 2, c - hh / 2), ww, hh, facecolor=colour, alpha=0.18 + 0.12 * lev,
                                 edgecolor=colour, lw=0.6))
        for lev in range(3):
            y = tops[lev] - 0.04
            ov.add_patch(FancyArrowPatch((x0 + step * lev + widths[lev] / 2 + 0.01, y),
                                         (x0 + step * (6 - lev) - widths[lev] / 2 - 0.01, y),
                                         arrowstyle="-|>", mutation_scale=5, color=colour, lw=0.5,
                                         shrinkA=0, shrinkB=0, alpha=0.8))
        return x0 + step * 6

    # ---- (a) the U-Net, on the test sample
    net, kind = load_model(os.path.join(m["unet"][0], "model.pt"))
    data, pred, _, cl_pred, cl_cfd = ff.evaluate(net, kind, TEST, [MODELS_SAMPLE])
    path = os.path.join(TEST, *MODELS_SAMPLE.split("/"))
    with np.load(path) as d:
        outline, ground_y = unet_data.wing_outline(d)
    inp, out = data["inputs"][0], ff.physical(pred)[0]
    mask = inp[2] > 0.5
    extent = [-0.5 - 1 / 128, 1.5 - 1 / 128, -1 - 1 / 128, 1 - 1 / 128]  # pixels centred on the grid points
    y0 = max(-1.0, ground_y - 0.08)
    cmap = diverging_cmap()
    TW, TH = 0.72, 0.36  # a thumbnail: the 2 chords of the grid by 1 chord above the ground

    def thumb(x, y, field, cm, norm, label, masked=True):
        ax = axes_at(x, y, TW, TH)
        ax.set_facecolor(MUTED)  # the solid cells
        ax.imshow(np.ma.masked_where(mask.T, field.T) if masked else field.T, origin="lower", cmap=cm,
                  norm=norm, extent=extent, interpolation="nearest")
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylim(y0, y0 + 1.0)
        frame(ax)
        note(x + TW / 2, y - 0.025, label)

    def lim(field, centre=0.0):
        view = np.zeros_like(mask)
        view[:, (np.arange(128) * 2 / 128 - 1 >= y0) & (np.arange(128) * 2 / 128 - 1 <= y0 + 1)] = True
        return float(np.abs(field[~mask & view] - centre).max())

    ov.text(0.05, H - 0.06, r"$\mathbf{(a)}$ Field model: images in, fields out", fontsize=8, va="top")
    rows = [H - 0.64, H - 1.18, H - 1.72]  # the bottoms of the three thumbnails of a column
    mid = rows[1] + TH / 2
    dist = inp[1]
    thumb(0.20, rows[0], inp[0], ListedColormap([BLUE_RAMP[2]]), None, "speed in the air")
    thumb(0.20, rows[1], dist, LinearSegmentedColormap.from_list("distance", BLUE_RAMP),
          matplotlib.colors.Normalize(0.0, lim(dist)), "signed distance")
    thumb(0.20, rows[2], mask.astype(float), ListedColormap(["white", MUTED]), None, "mask of the solids",
          masked=False)
    arrow(0.98, mid, 1.18, mid)
    end = unet_sketch(1.28, mid + 0.12, BLUE)
    note(1.28 + 0.45, mid + 0.62, "U-Net", size=8, colour=INK)
    note(1.28 + 0.45, mid - 0.58, "2.3 million weights")
    arrow(end + 0.08, mid, end + 0.28, mid)
    xo = end + 0.36
    p = out[0]
    thumb(xo, rows[0], p, cmap, TwoSlopeNorm(0.0, -lim(p), lim(p)), r"pressure $p$")
    thumb(xo, rows[1], out[1], cmap, TwoSlopeNorm(1.0, 1 - lim(out[1], 1), 1 + lim(out[1], 1)),
          r"velocity $u_x$")
    thumb(xo, rows[2], out[2], cmap, TwoSlopeNorm(0.0, -lim(out[2]), lim(out[2])), r"velocity $u_y$")
    # the air cells above and below the wing's cells, coloured by the predicted pressure: their sum is Cl
    xz = xo + TW + 0.30
    arrow(xo + TW + 0.07, mid, xz - 0.07, mid)
    weights = unet_data.lift_weights(mask)
    wing = unet_data.wing_cells(mask)
    rgba = np.ones((128, 128, 4))
    rgba[wing] = matplotlib.colors.to_rgba(MUTED)
    rgba[mask & ~wing] = matplotlib.colors.to_rgba(SOLID)
    lift_cells = weights != 0
    rgba[lift_cells] = cmap(TwoSlopeNorm(0.0, -lim(p), lim(p))(p[lift_cells]))
    zx = (-0.06, 1.06)
    zy = (outline[:, 1].min() - 0.05, outline[:, 1].max() + 0.05)
    zw = W - 0.07 - xz
    zh = zw * (zy[1] - zy[0]) / (zx[1] - zx[0])
    ax = axes_at(xz, mid - zh / 2, zw, zh)
    ax.imshow(rgba.transpose(1, 0, 2), origin="lower", extent=extent, interpolation="nearest")
    ax.plot(*np.vstack([outline, outline[:1]]).T, color=INK, lw=0.5)
    ax.set_xlim(*zx)
    ax.set_ylim(*zy)
    frame(ax)
    note(xz + zw / 2, mid - zh / 2 - 0.025, "the air cells next to the wing,\ncoloured by the pressure:")
    note(xz + zw / 2, mid - zh / 2 - 0.315, r"summed, it gives the downforce $C_l$", size=8, colour=INK)

    # ---- (b) the models on 68 numbers
    ov.text(0.05, 2.50, r"$\mathbf{(b)}$ Models on 68 numbers", fontsize=8, va="top")
    name = str(data["airfoil"][0])
    pts = baseline_cl.airfoil_points(name, unet_data.AIRFOIL_DIRS)
    le = int(np.argmin(pts[:, 0]))
    sides = sorted([pts[:le + 1], pts[le:]], key=lambda s: s[:, 1].mean(), reverse=True)
    xs = pts[:, 0].min() + (pts[:, 0].max() - pts[:, 0].min()) * baseline_cl.stations(32)
    upper, lower = (np.interp(xs, *s[np.argsort(s[:, 0], kind="stable")].T) for s in sides)
    assert np.allclose(np.concatenate([(upper + lower) / 2, upper - lower]), baseline_cl.shape_features(pts, 32))
    ax = axes_at(0.10, 1.30, 1.15, 0.36)
    ax.fill(pts[:, 0], -pts[:, 1], color=SOLID, lw=0)  # drawn the way it flies: upside down
    ax.plot(pts[:, 0], -pts[:, 1], color=MUTED, lw=0.5)
    ax.vlines(xs, -upper, -lower, color=INK2, lw=0.5)
    ax.plot(xs, -(upper + lower) / 2, "o", color=INK, ms=1.6, mew=0)
    ax.set_xlim(-0.04, 1.04)
    yc_air = -0.5 * (pts[:, 1].min() + pts[:, 1].max())
    half = 0.5 * 1.08 * 0.36 / 1.15
    ax.set_ylim(yc_air - half, yc_air + half)
    ax.axis("off")
    note(0.675, 1.27, "camber and thickness\nat 32 points")
    note(0.675, 0.96, r"$+\ h/c,\ \log h/c,\ \alpha,\ U_\infty$")
    note(0.675, 0.78, "= 68 numbers", size=8, colour=INK)
    ys = {"force": 2.00, "surface": 1.22, "gp": 0.40}
    for y in ys.values():
        arrow(1.30, 1.22, 1.52, y)
    xn0, xn1 = 1.62, 2.36
    xc = 0.5 * (xn0 + xn1)
    network(xn0, xn1, ys["force"], 0.34, COLOURS["force"], 1)
    note(xc, ys["force"] + 0.33, "Downforce and drag networks", size=8, colour=INK)
    note(xc, ys["force"] - 0.21, r"4 $\times$ 256 neurons")
    network(xn0, xn1, ys["surface"], 0.34, COLOURS["surface"], 5)
    note(xc, ys["surface"] + 0.33, "Surface model", size=8, colour=INK)
    note(xc, ys["surface"] - 0.21, r"4 $\times$ 512 neurons")
    # the Gaussian process: a mean through a few points and its band of two standard deviations
    gx, gy = np.array([0.08, 0.3, 0.55, 0.92]), np.array([0.3, 0.75, 0.45, 0.6])
    k = lambda a, b: np.exp(-0.5 * (a[:, None] - b[None, :]) ** 2 / 0.18 ** 2)
    t = np.linspace(0, 1, 120)
    kinv = np.linalg.inv(k(gx, gx) + 1e-4 * np.eye(len(gx)))
    mean = 0.5 + k(t, gx) @ kinv @ (gy - 0.5)
    sd = np.sqrt(np.clip(1 - np.einsum("ij,jk,ik->i", k(t, gx), kinv, k(t, gx)), 0, None))
    to_x, to_y = (lambda v: xn0 + (xn1 - xn0) * v), (lambda v: ys["gp"] - 0.17 + 0.34 * v)
    ov.fill_between(to_x(t), to_y(mean - 0.3 * sd), to_y(mean + 0.3 * sd), color=COLOURS["gp"], alpha=0.35, lw=0)
    ov.plot(to_x(t), to_y(mean), color=COLOURS["gp"], lw=1.1)
    ov.plot(to_x(gx), to_y(gy), "o", color=INK2, ms=2.2, mew=0)
    note(xc, ys["gp"] + 0.33, "Gaussian process", size=8, colour=INK)
    note(xc, ys["gp"] - 0.21, r"Mat$\acute{\rm e}$rn 5/2 kernel")
    for y in ys.values():
        arrow(xn1 + 0.08, y, xn1 + 0.28, y)
    xr = xn1 + 0.35
    ov.text(xr, ys["force"], r"$C_l$ (one network) or $C_d$ (the other)", fontsize=8, color=INK, va="center")
    ov.text(xr, ys["gp"], r"$C_l$ and its standard deviation", fontsize=8, color=INK, va="center")
    # the surface model's predicted curves for the same sample
    folder = os.path.join(m["surface"], "s0")
    with open(os.path.join(folder, "summary.json")) as f:
        summary = json.load(f)
    st = summary["settings"]
    snet = baseline_cl.make_net(len(summary["scale"]["x_mean"]), st["width"], st["depth"], 4 * st["points"] + 1)
    snet.load_state_dict(torch.load(os.path.join(folder, "model.pt"), map_location="cpu", weights_only=True))
    snet.eval()
    c = surface_report.curves(path, snet, summary, unet_data.AIRFOIL_DIRS)
    cw, ch, cy, cx = 0.62, 0.46, ys["surface"] - 0.17, xr + 0.27
    for j, (key, scale, label) in enumerate((("cp_pred", -1, r"$-C_p$"), ("cf_pred", 1e3, r"$C_f\times10^3$"))):
        ax = axes_at(cx + j * (cw + 0.40), cy, cw, ch)
        for s, ls in ((0, "-"), (1, (0, (2.4, 1.2)))):
            ax.plot(c["xc"][s], scale * c[key][s], ls=ls, color=COLOURS["surface"], lw=1.0)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 1], ["0", "1"])
        ax.tick_params(labelsize=8, pad=1, length=2)
        ax.set_xlabel(r"$x/c$", fontsize=8, labelpad=-4)
        ax.set_ylabel(label, fontsize=8, labelpad=1)
        ax.locator_params(axis="y", nbins=3)
        if key == "cf_pred":
            ax.set_ylim(min(-1, 1e3 * min(v[c["xc"][s] > 0.03].min() for s, v in enumerate(c["cf_pred"]))) * 1.15,
                        1e3 * max(v[c["xc"][s] > 0.03].max() for s, v in enumerate(c["cf_pred"])) * 1.15)
            ax.axhline(0, color=MUTED, lw=0.5, zorder=0)
    xe = cx + 2 * cw + 0.40
    arrow(xe + 0.06, ys["surface"] + 0.06, xe + 0.22, ys["surface"] + 0.06)
    ov.text(xe + 0.26, ys["surface"] + 0.06, "$C_l$, $C_d$, $C_m$\nand the\nseparation", fontsize=8, color=INK,
            va="center", linespacing=1.3)
    note(cx + cw + 0.20, cy - 0.24, "solid: the side facing the ground\ndashed: the side facing up")
    print(f"models: {MODELS_SAMPLE}: {name}, h/c {data['h'][0]:.3f}, alpha {data['alpha'][0]:.2f}, U {data['U'][0]:.1f};"
          f" -Cl from the grid {-cl_cfd[0]:.3f} simulated, {-cl_pred[0]:.3f} U-Net")
    save(fig, "models")


# ---------------------------------------------------------------- where the downforce peaks (section 5)

MAP_DIR = os.path.join(GE, "data", "ride_height_map")  # the map (ride_height_map.py): peaks.csv, curves.npz
PEAK_WING = "goe265"  # the test airfoil whose three simulated sweeps panel (a) shows
SHAPE = (("camber_pct", "camber"), ("thickness_pct", "thickness"), ("x_camber", "camber position"),
         ("x_thickness", "thickness position"), ("te_camber_deg", "trailing-edge angle"))


def regular_sweeps(sweeps):
    """The simulated sweeps with the peak inside the range for both the simulations and the networks,
    no run that did not converge next to the simulated peak ('*') and no irregular dip ('!')."""
    return [s for s in sweeps if s["peak_at_cfd"] == s["peak_at_net"] == "inside"
            and s["unsteady_near_peak"] == "0" and s["dips_cfd"] == "0"]


def fig_peaks():
    """Where the downforce peaks. (a) One test airfoil at three incidences, simulated against the
    downforce network; (b) the peak ride height of the simulated sweeps against the networks'; (c) the
    peak ride height of the 1,444 airfoils by incidence, at three Reynolds numbers; (d) by thickness
    and camber at 5 deg; (e) where the flow on the side facing the ground separates in the simulated
    sweeps, against the ride height over that of the peak; (f) what the peak ride height and the peak
    downforce follow (joint linear fit on the five shape numbers, 5 deg)."""
    rows = list(csv.DictReader(open(os.path.join(MAP_DIR, "peaks.csv"))))
    cur = np.load(os.path.join(MAP_DIR, "curves.npz"))
    sweeps = list(csv.DictReader(open(os.path.join(RESULTS, "ride_height_sweeps.csv"))))
    points = list(csv.DictReader(open(os.path.join(RESULTS, "ride_height_points.csv"))))
    reg = regular_sweeps(sweeps)
    num = lambda seq, k: np.array([float(r[k]) for r in seq])
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 5.0))
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.11, top=0.955, wspace=0.43, hspace=0.45)

    # (a) one wing, three incidences: simulation (circles) and networks (line: mean, band: the two seeds)
    ax = axes[0, 0]
    names, speeds, alphas, h = list(cur["airfoils"]), list(cur["speeds"]), list(cur["alphas"]), cur["h"]
    i, s = names.index(PEAK_WING), speeds.index(30.0)
    for a_deg in (2, 5, 8):
        k = alphas.index(float(a_deg))
        d, rng = cur["downforce"][i, s, k], cur["network_range"][i, s, k]
        ax.fill_between(h, d - rng / 2, d + rng / 2, color=ORANGE, alpha=0.25, lw=0)
        ax.plot(h, d, "-", color=ORANGE, lw=1.0, label="downforce network" if a_deg == 2 else None)
        sw = next(x for x in sweeps if x["sweep"] == f"{PEAK_WING}_a{a_deg:02d}")
        pts = sorted((p for p in points if p["sweep"] == sw["sweep"] and p["converged"] == "1"), key=lambda p: float(p["h"]))
        ax.plot(num(pts, "h"), num(pts, "downforce_cfd"), "o", color=INK, ms=3.0, mfc="white", mew=0.8, zorder=4,
                label="OpenFOAM" if a_deg == 2 else None)
        ax.plot(float(sw["h_peak_cfd"]), float(sw["downforce_peak_cfd"]), "v", color=INK, ms=4.2, zorder=5,
                label="peak" if a_deg == 2 else None)
        ax.annotate(f"{a_deg}°", xy=(h[-1], d[-1]), xytext=(3, 0), textcoords="offset points", va="center",
                    color=INK2, fontsize=8)
    ax.set_ylabel(r"downforce $-C_l$")
    log_h_axis(ax)
    ax.set_xlim(0.045, 0.75)
    ax.set_xlabel(r"$h/c$")
    tidy(ax)
    ax.set_ylim(bottom=0.35)  # room for the legend under the 2-degree curve
    ax.legend(loc="lower left", fontsize=8, handlelength=1.4, borderaxespad=0.1)
    title(ax, "a", f"{PEAK_WING} at 30 m/s")

    # (b) peak ride height: networks against simulation
    ax = axes[0, 1]
    x, y = num(reg, "h_peak_cfd"), num(reg, "h_peak_net")
    lims = (0.05, 0.32)
    ax.plot(lims, lims, "-", color=MUTED, lw=0.7)
    ax.plot(x, y, MARKERS["force"], color=ORANGE, ms=4.2, mec="white", mew=0.5, zorder=4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([0.05, 0.1, 0.2, 0.3], ["0.05", "0.1", "0.2", "0.3"])
    ax.set_yticks([0.05, 0.1, 0.2, 0.3], ["0.05", "0.1", "0.2", "0.3"])
    ax.minorticks_off()
    ax.set_xlim(*lims)
    ax.set_ylim(*lims)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"peak $h/c$, OpenFOAM")
    ax.set_ylabel(r"peak $h/c$, downforce network")
    tidy(ax, "both")
    apart = 100 * np.abs(y / x - 1)
    wings = sorted({r["airfoil"] for r in reg})
    ax.text(0.04, 0.96, f"{len(reg)} sweeps, {len(wings)} wings\nmedian {np.median(apart):.1f}% apart",
            transform=ax.transAxes, va="top", fontsize=8, color=INK2)
    title(ax, "b", "peak ride height")
    print(f"peaks: {len(reg)} regular simulated sweeps of {len(wings)} wings ({', '.join(wings)}): peak h/c "
          f"networks vs OpenFOAM {np.median(apart):.1f}% apart (median), {apart.max():.1f}% at most")

    # (c) the 1,444 airfoils: median peak ride height by incidence (band: 10-90% at 3 million)
    ax = axes[0, 2]
    A = sorted({float(r["alpha_deg"]) for r in rows})
    for U, ls, lab in ((10, "--", r"$Re = 1\times10^6$"), (30, "-", r"$3\times10^6$"), (50, ":", r"$5\times10^6$")):
        q = []
        for a in A:
            hp = [float(r["h_peak"]) for r in rows if float(r["U"]) == U and float(r["alpha_deg"]) == a
                  and r["peak_at"] == "inside"]
            q.append(np.percentile(hp, [10, 50, 90]))
        q = np.array(q)
        if U == 30:
            ax.fill_between(A, q[:, 0], q[:, 2], color=ORANGE, alpha=0.18, lw=0)
            print("peaks: median peak h/c of the airfoils with the peak inside, 30 m/s: "
                  + ", ".join(f"{a:g} deg {m:.3f}" for a, m in zip(A, q[:, 1])))
        ax.plot(A, q[:, 1], ls, color=ORANGE, lw=1.0, label=lab)
    sim = [r for r in reg if float(r["U"]) == 30]
    ax.plot(num(sim, "alpha_deg"), num(sim, "h_peak_cfd"), "o", color=INK, ms=3.0, mfc="white", mew=0.8, zorder=4,
            label="OpenFOAM")
    ax.set_yscale("log")
    ax.set_yticks([0.05, 0.1, 0.2, 0.4], ["0.05", "0.1", "0.2", "0.4"])
    ax.minorticks_off()
    ax.set_ylim(0.045, 1.1)  # room for the legend above the data
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_xlabel(r"incidence $\alpha$ (°)")
    ax.set_ylabel(r"peak $h/c$")
    tidy(ax)
    ax.legend(loc="upper left", fontsize=8, handlelength=1.8, borderaxespad=0.1)
    title(ax, "c", "1,444 airfoils")

    # (d) the peak ride height by thickness and camber, 5 deg, 30 m/s
    ax = axes[1, 0]
    sel = [r for r in rows if float(r["U"]) == 30 and float(r["alpha_deg"]) == 5 and r["peak_at"] == "inside"]
    cmap = LinearSegmentedColormap.from_list("camber", BLUE_RAMP[3:])
    sc = ax.scatter(num(sel, "thickness_pct"), num(sel, "h_peak"), c=np.clip(num(sel, "camber_pct"), 0, 8),
                    cmap=cmap, vmin=0, vmax=8, s=2.5, lw=0, rasterized=True)
    sim5 = [r for r in reg if float(r["U"]) == 30 and float(r["alpha_deg"]) == 5 and r["airfoil"] in names]
    thick = {r["airfoil"]: float(r["thickness_pct"]) for r in sel}
    sim5 = [r for r in sim5 if r["airfoil"] in thick]
    ax.plot([thick[r["airfoil"]] for r in sim5], num(sim5, "h_peak_cfd"), "o", color=INK, ms=3.4, mfc="none",
            mew=0.9, zorder=4)
    ax.set_yscale("log")
    ax.set_yticks([0.05, 0.1, 0.2, 0.4], ["0.05", "0.1", "0.2", "0.4"])
    ax.minorticks_off()
    ax.set_ylim(0.045, 0.62)
    ax.set_xlim(0, 5 * np.ceil(num(sel, "thickness_pct").max() / 5))
    ax.set_xlabel("largest thickness (% of chord)")
    ax.set_ylabel(r"peak $h/c$")
    tidy(ax, "both")
    cax = ax.inset_axes([0.52, 0.12, 0.42, 0.045])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", ticks=[0, 4, 8])
    cb.ax.tick_params(labelsize=8, length=2, width=0.5)
    cb.outline.set_linewidth(0.5)
    cb.ax.set_title("largest camber (%)", fontsize=8, pad=2)
    title(ax, "d", r"shape, $\alpha = 5$°")
    print(f"peaks: panel (d) {len(sel)} airfoils with the peak inside at 5 deg, 30 m/s; simulated: "
          + ", ".join(f"{r['airfoil']} t {thick[r['airfoil']]:.1f}% peak {float(r['h_peak_cfd']):.3f}" for r in sim5))

    # (e) separation on the side facing the ground in the simulated sweeps (1 = attached)
    ax = axes[1, 1]
    shade = lambda a: [MUTED, INK2, INK][0 if a < 3 else (1 if a < 6.5 else 2)]
    at_peak = []
    for r in reg:
        pts = sorted((p for p in points if p["sweep"] == r["sweep"] and p["converged"] == "1"), key=lambda p: float(p["h"]))
        xs = np.nan_to_num(num(pts, "x_sep_ground"), nan=1.0)
        ax.plot(num(pts, "h") / float(r["h_peak_cfd"]), xs, "-", color=shade(float(r["alpha_deg"])), lw=0.7, alpha=0.9)
        at_peak.append(float(r["x_sep_at_peak"]))
        ax.plot(1.0, float(r["x_sep_at_peak"]), "o", color=shade(float(r["alpha_deg"])), ms=2.6, zorder=4)
    ax.axvline(1.0, color=MUTED, lw=0.6, ls="--")
    ax.set_xscale("log")
    ax.set_xticks([0.3, 0.5, 1, 2, 4], ["0.3", "0.5", "1", "2", "4"])
    ax.minorticks_off()
    ax.set_xlim(0.28, 5.5)
    ax.set_ylim(0.3, 1.02)
    ax.set_xlabel(r"$h/h_\mathrm{peak}$")
    ax.set_ylabel(r"separation $x/c$, side facing the ground")
    for a_lab, a_val in (("2°", 2), ("5°", 5), ("8°", 8)):
        ax.plot([], [], "-", color=shade(a_val), lw=1.0, label=a_lab)
    ax.legend(loc="upper left", fontsize=8, handlelength=1.4, borderaxespad=0.1)
    tidy(ax)
    title(ax, "e", "separation, OpenFOAM")
    at_peak = np.array(at_peak)
    print(f"peaks: separation at the simulated peak x/c {np.median(at_peak):.3f} (median), 10-90% "
          f"{np.percentile(at_peak, 10):.3f}-{np.percentile(at_peak, 90):.3f}, range {at_peak.min():.3f}-{at_peak.max():.3f}")

    # (f) what the peak follows: change per standard deviation of each shape number, joint linear fit
    ax = axes[1, 2]
    X = np.array([[float(r[k]) for k, _ in SHAPE] for r in sel])
    Z = np.column_stack([np.ones(len(sel)), (X - X.mean(0)) / X.std(0)])
    c_h, *_ = np.linalg.lstsq(Z, np.log(num(sel, "h_peak")), rcond=None)
    dpk = num(sel, "downforce_peak")
    c_d, *_ = np.linalg.lstsq(Z, dpk, rcond=None)
    eff_h, eff_d = 100 * (np.exp(c_h[1:]) - 1), 100 * c_d[1:] / dpk.mean()
    r2 = lambda yv, c: 1 - np.sum((yv - Z @ c) ** 2) / np.sum((yv - yv.mean()) ** 2)
    ypos = np.arange(len(SHAPE))[::-1]
    ax.barh(ypos + 0.19, eff_h, height=0.36, color=INK2, label=r"peak $h/c$")
    ax.barh(ypos - 0.19, eff_d, height=0.36, color="#c4c2bc", edgecolor=INK2, linewidth=0.5, label="peak downforce")
    ax.axvline(0, color=INK, lw=0.7)
    ax.set_yticks(ypos, [lab.replace(" ", "\n") for _, lab in SHAPE])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("change per standard\ndeviation (%)")
    tidy(ax, "x")
    ax.set_ylim(-0.6, len(SHAPE) + 1.0)  # room for the legend above the bars
    ax.legend(loc="upper right", fontsize=8, handlelength=1.2, borderaxespad=0.1)
    pos = ax.get_position()  # room for the names on the left
    ax.set_position([pos.x0 + 0.03, pos.y0, pos.width - 0.03, pos.height])
    title(ax, "f", r"shape effects, $\alpha = 5$°")
    print(f"peaks: joint fit at 5 deg, 30 m/s ({len(sel)} airfoils): per SD, peak h/c "
          + ", ".join(f"{lab} {v:+.0f}%" for (_, lab), v in zip(SHAPE, eff_h))
          + f" (R2 {r2(np.log(num(sel, 'h_peak')), c_h):.2f}); "
          + "peak downforce " + ", ".join(f"{lab} {v:+.1f}%" for (_, lab), v in zip(SHAPE, eff_d))
          + f" (R2 {r2(dpk, c_d):.2f}; mean {dpk.mean():.3f}); SD of the shape numbers "
          + ", ".join(f"{lab} {v:.2f}" for (_, lab), v in zip(SHAPE, X.std(0))))
    save(fig, "peaks")


FIGURES = {"setup": fig_setup, "dataset": fig_dataset, "validation": fig_validation, "models": fig_models,
           "errors": fig_errors, "fields": fig_fields, "surface": fig_surface, "learning": fig_learning,
           "sweeps": fig_sweeps, "peaks": fig_peaks}
OF_MODELS = {"models", "errors", "fields", "surface", "learning", "sweeps"}  # these take the models to show


def main(argv=None):
    global OUT
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="figures to make (default: all): " + ", ".join(FIGURES))
    ap.add_argument("--out", default=OUT, help="folder for the figures (default data/paper_figures)")
    args = ap.parse_args(argv)
    unknown = [n for n in args.names if n not in FIGURES]
    if unknown:
        ap.error(f"unknown figure(s) {unknown}; choose from {list(FIGURES)}")
    OUT = args.out
    style()
    for n in args.names or FIGURES:
        FIGURES[n](MODELS) if n in OF_MODELS else FIGURES[n]()


if __name__ == "__main__":
    main()
