#!/usr/bin/env python3
"""The numbers in the tables of the paper, from the published files and the tables in results/.

Usage, from the ground_effect folder (Windows; a few seconds):
    ..\\.venv\\Scripts\\python.exe paper_tables.py            (all the tables)
    ..\\.venv\\Scripts\\python.exe paper_tables.py 3 6        (some of them)
1: the runs and the samples; 2: the Tyrrell 026 corrected for its finite span (finite_wing.py);
3: the controlled comparisons of the U-Net; 4: the errors of the force coefficients (the times per
prediction were measured as described in docs/16-final-models.md); 5: the settings of the models;
6: all the models (classical_baselines.py, foundation_baselines.py).

Needs the files of the Zenodo record in data/ (docs/howto.md). Errors are those of the 102 test
samples, the mean of two seeds, unless a line says otherwise.
"""
import csv
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
UNET = os.path.join(HERE, "data", "unet")
FINAL = os.path.join(UNET, "final")


def rows_of(*path):
    with open(os.path.join(*path), newline="") as f:
        return list(csv.DictReader(f))


def pct(v, digits=1):
    return f"{100 * v:.{digits}f}%"


def table_1():
    """8,000 training runs were started (dataset.sh, eight times 1,000) and 120 test runs; samples.csv
    lists those that ran to the end."""
    import unet_data
    for name, started in (("train", 8000), ("test", 120)):
        runs = [r for f in glob.glob(os.path.join(HERE, "data", "dataset", name, "w*", "samples.csv")) for r in rows_of(f)]
        good = [r for r in runs if r["converged"] == "1"]
        print(f"{name:6s} {started:6,d} runs started, {len(runs):5,d} ran to the end, {len(good):5,d} converged "
              f"({pct(len(good) / started, 0)} of those started), {len({r['airfoil'] for r in good}):5,d} airfoils")
        if name == "train":
            files = [os.path.basename(f) for f in unet_data.sample_files(os.path.join(HERE, "data", "dataset", name))]
            print(f"       of which validation: {sum(unet_data.is_validation(f, 10) for f in files)}")
    for wing in ("naca4412", "tyrrell026"):
        runs = rows_of(RESULTS, f"sweep_{wing}_final.csv")
        near = sum(r["converged"] == "1" and r["h_over_c"] != "inf" for r in runs)
        print(f"{wing}: {len(runs)} runs, {near} converged in ground effect")


def table_2():
    """The downforce at the centre of the span, in two dimensions and at the corrected incidence."""
    print(f"{'h/c':>6s}{'2D':>8s}{'corrected':>11s}{'tripped':>9s}{'free':>7s}{'corrected against tripped':>27s}")
    for r in rows_of(RESULTS, "finite_wing.csv"):
        if float(r["h_over_c"]) < 1 and r["tunnel_tripped"]:
            c, t = float(r["downforce_corrected"]), float(r["tunnel_tripped"])
            print(f"{r['h_over_c']:>6s}{float(r['downforce_2d']):8.3f}{c:11.3f}{t:9.3f}{r['tunnel_free']:>7s}{100 * (c / t - 1):+26.1f}%")


def lift_errors(run, which="test"):
    """Per sample of a U-Net run (seeds 0 and 1): the mean error of its downforce, from the pressure on the
    grid, against that of the simulated pressure; also |Cl| and the airfoil."""
    out = {}
    for s in (0, 1):
        for r in rows_of(UNET, f"{run}_s{s}", f"errors_{which}.csv"):
            o = out.setdefault(r["file"], {"d": [], "cl": abs(float(r["cl_cfd"])), "airfoil": r["airfoil"]})
            o["d"].append(abs(float(r["cl_pred"]) - float(r["cl_cfd"])))
    return out


def closer(a, b, which="test"):
    """On how many samples run b is closer than run a, with the Wilcoxon signed-rank test."""
    a, b = lift_errors(a, which), lift_errors(b, which)
    ea, eb = (np.array([np.mean(t[k]["d"]) for k in sorted(a)]) for t in (a, b))
    size = np.mean([v["cl"] for v in a.values()])
    return ea.mean() / size, eb.mean() / size, int((eb < ea).sum()), len(ea), wilcoxon(ea, eb).pvalue


def table_3():
    """Each group changes one thing. 'Closer' counts the test samples closer than with the group's first line."""
    def study(folder, start=None, **match):  # loss_study.csv: one line per run and set of samples
        r = [x for x in rows_of(UNET, folder, "loss_study.csv") if x["set"] == "test"
             and all(x[k] == v for k, v in match.items()) and (start is None or x["start"] == start)]
        assert len(r) == 2, (folder, match, len(r))
        return [np.mean([float(x[k]) for x in r]) for k in ("cl", "p_near_wing", "all_zeroed")]

    def curve(folder, run):  # learning_curve.csv: one line per run
        r = [x for x in rows_of(UNET, folder, "learning_curve.csv") if x["run"] in (run + "_s0", run + "_s1")]
        assert len(r) == 2, (folder, run, len(r))
        return [np.mean([float(x[k]) for x in r]) for k in ("test_cl", "test_p_near_wing", "test_all_zeroed")]

    def line(label, v, pair=None):
        c = closer(*pair) if pair else None
        print(f"  {label:42s}{pct(v[0]):>8s}{pct(v[1]):>8s}{pct(v[2], 2):>8s}" + (f"{c[2]:7d} of {c[3]}, p = {c[4]:.1e}" if c else ""))

    wall, dist, mask_dist = "learning_curve_wall", "distance", "distance_mask"
    print(f"  {'':42s}{'force':>8s}{'near':>8s}{'field':>8s}  closer")
    print("Loss, 789 training samples, mask input, from the free-air model")
    line("mean absolute error", study("loss", loss="plain"))
    for w in ("0.001", "0.003", "0.01", "0.03", "0.1"):
        line(f"+ lift term, weight {w}", study("loss", loss="cl" + w))
    line("weighted near the wall", study("loss", loss="wall10"))
    print("Loss, 3,096 training samples, mask input, from the free-air model")
    line("mean absolute error", study("loss_all", loss="plain"))
    line("weighted near the wall", study("loss_all", loss="wall10"), ("plain_all/f1_pretrained", wall + "/f1_pretrained"))
    print("Input, 3,096 training samples, weighted loss, random initial weights")
    line("mask", study("distance", "scratch", loss=wall))
    line("+ signed distance from the mask", study("distance", "scratch", loss=mask_dist), (wall + "/f1_scratch", mask_dist + "/f1_scratch"))
    line("+ signed distance from the exact outline", study("distance", "scratch", loss=dist), (wall + "/f1_scratch", dist + "/f1_scratch"))
    print("Initial weights, weighted loss (random; then from the free-air model)")
    for label, folder, run in (("mask, 97 samples", wall, "f0.03125"), ("mask, 3,096 samples", wall, "f1")):
        line(label, curve(folder, run + "_scratch"))
        line("   from the free-air model", curve(folder, run + "_pretrained"), (f"{folder}/{run}_scratch", f"{folder}/{run}_pretrained"))
    line("exact distance, 3,096 samples", study("distance", "scratch", loss=dist))
    line("   from the free-air model", study("distance", "pretrained", loss=dist), (dist + "/f1_scratch", dist + "/f1_pretrained"))
    print("Training length, 6,177 training samples, the final model")
    line("80,000 iterations", curve("final/final_unet", "f1_scratch"))
    line("160,000 iterations", curve("final/final_unet_160k", "f1_scratch"), ("final/final_unet/f1_scratch", "final/final_unet_160k/f1_scratch"))
    print("The same choices on the validation samples (Appendix B):")
    for label, a, b in (("input: mask -> exact distance", wall + "/f1_scratch", dist + "/f1_scratch"),
                        ("start: free-air model -> random", dist + "/f1_pretrained", dist + "/f1_scratch")):
        x, y, n, of, p = closer(a, b, "val")
        print(f"  {label:42s}{pct(x):>8s} -> {pct(y)}, closer on {n} of {of}, p = {p:.1e}")


def all_models():
    seen, out = set(), []
    for r in rows_of(RESULTS, "classical_baselines.csv") + rows_of(RESULTS, "foundation_baselines.csv"):
        if (r["label"], r["coefficient"]) not in seen:
            seen.add((r["label"], r["coefficient"]))
            out.append(r)
    return sorted(out, key=lambda r: (r["coefficient"] == "Cd", float(r["test_rel_error"])))


def table_4():
    for r in all_models():
        if r["label"].startswith(("Surface", "Downforce", "Drag", "Gaussian", "U-Net")) and "160" not in r["label"]:
            print(f"  {r['coefficient']}  {r['label']:30s}{pct(float(r['test_rel_error']), 2):>8s}")
    m = []
    for s in (0, 1):
        t = rows_of(FINAL, "surface_model", f"s{s}", "errors_test.csv")
        p, q = (np.array([float(r[k]) for r in t]) for k in ("cm_pred", "cm_surface"))
        m.append(np.abs(p - q).mean() / np.abs(q).mean())
    print(f"  Cm  {'Surface model':30s}{pct(np.mean(m), 2):>8s}")


def table_5():
    for name, folder in (("U-Net", "final_unet/f1_scratch_s0"), ("downforce network", "baseline_cl_openfoam/s0"),
                         ("drag network", "baseline_cd/s0"), ("surface model", "surface_model/s0")):
        with open(os.path.join(FINAL, *folder.split("/"), "summary.json")) as f:
            s = json.load(f)
        s = s.get("settings", s)
        skip = ("data", "test", "out", "files", "airfoil_dirs", "device", "pretrained", "compare", "sweep", "jobs", "threads")
        print(f"  {name}: " + ", ".join(f"{k} {v}" for k, v in s.items() if k not in skip and not isinstance(v, (dict, list))))
    with open(os.path.join(FINAL, "gp", "gp.json")) as f:
        g = json.load(f)
    print("  Gaussian process: " + ", ".join(f"{k} {v}" for k, v in g.items() if not isinstance(v, (dict, list))))


def table_6():
    print(f"  {'':4s}{'':30s}{'error':>8s}{'RMSE':>9s}{'R2':>8s}{'largest':>9s}   network closer on: samples, airfoils (p)")
    for r in all_models():
        n = r["network_closer_samples"]
        print(f"  {r['coefficient']:4s}{r['label']:30s}{pct(float(r['test_rel_error']), 2):>8s}{float(r['test_rmse']):9.4f}{float(r['test_r2']):8.3f}"
              f"{float(r['test_largest_error']):9.4f}   " + (f"{n:>3s}, {r['network_closer_airfoils']} ({float(r['wilcoxon_p_airfoils']):.2g})" if n else "-"))


TABLES = {"1": table_1, "2": table_2, "3": table_3, "4": table_4, "5": table_5, "6": table_6}

if __name__ == "__main__":
    if any(n not in TABLES for n in sys.argv[1:]):
        sys.exit(__doc__)
    for n in sys.argv[1:] or TABLES:
        print(f"\n=== Table {n}")
        TABLES[n]()
