#!/usr/bin/env python3
"""Networks trained beforehand on synthetic tables, against the force networks (step 20).

TabPFN v2 (Hollmann et al., Nature, 2025) and TabICL v2 (Qu et al., ICML, 2026) are large networks
for tables of numbers. Their weights are used as published: they read the training samples together
with the new inputs and predict a distribution for each new value, and nothing is trained here.

The comparison follows classical_baselines.py: the same 68 inputs (unscaled, as both models ask),
the same training, validation and test samples, the same parts of the training samples for the
learning curve, and the same scores and tests. The one choice, the mean or the median of the
predicted distribution, is made on the validation samples, for each number of training samples and
for the drag separately. The two seeds set the order of the inputs within each model's eight passes.
With --sweep both models also predict the ride-height sweeps.

The predictions are saved as they are made, so a stopped run continues where it was. With
--validation-only the test samples are not scored: for trying things without looking at them.

It needs two packages and downloads the models' weights once (44 and 114 MB, no account needed):
    ..\\.venv\\Scripts\\python.exe -m pip install tabpfn==10.5.0 tabicl==2.2.1

On the laptop, from the ground_effect folder:
    ..\\.venv\\Scripts\\python.exe foundation_baselines.py --data data\\dataset\\train --files data\\unet\\final\\train_files.txt --test data\\dataset\\test --final data\\unet\\final --out data\\unet\\final\\foundation --sweep data\\sweep_naca4412 data\\sweep_tyrrell026 --csv ..\\results\\foundation_baselines.csv --learning-curve-csv ..\\results\\foundation_learning_curve.csv
"""
import argparse
import csv
import hashlib
import os
import time

import numpy as np

import baseline_cl
import classical_baselines as cb
import unet_data

LABELS = {"tabpfn": "TabPFN v2", "tabicl": "TabICL v2"}
STATS = ("mean", "median")
KEYS, SEEDS = cb.KEYS, cb.SEEDS
NETWORK = {"cl": ("baseline_cl_openfoam", "Downforce"), "cd": ("baseline_cd", "Drag")}  # its folder in --final


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="folder of the training and validation samples")
    ap.add_argument("--files", help="only these samples of --data, one per line (train_files.txt of the final runs)")
    ap.add_argument("--test", required=True, help="folder of the test samples")
    ap.add_argument("--airfoil-dirs", nargs="+", default=list(unet_data.AIRFOIL_DIRS),
                    help="folders of the airfoil files the simulations used")
    ap.add_argument("--final", required=True, help="folder of the final runs (see classical_baselines.py)")
    ap.add_argument("--out", required=True, help="folder for the predictions")
    ap.add_argument("--models", nargs="+", choices=list(LABELS), default=list(LABELS))
    ap.add_argument("--sweep", nargs="*", default=[], help="folders of ride-height sweeps to predict")
    ap.add_argument("--fractions", type=float, nargs="+", default=list(cb.FRACTIONS),
                    help="parts of the training samples for the learning curve (1 is needed for the scores)")
    ap.add_argument("--threads", type=int, default=6, help="CPU threads (default 6)")
    ap.add_argument("--validation-only", action="store_true", help="stop after the validation errors")
    ap.add_argument("--csv", help="write the scores into this file")
    ap.add_argument("--learning-curve-csv", help="write the downforce's test error against the number of samples")
    return ap.parse_args(argv)


# ---------------------------------------------------------------- the two models

def make(model, seed, threads):
    """The model with its published weights and default settings."""
    if model == "tabpfn":
        os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "1")  # more than 1,000 samples without a GPU
        import torch
        from tabpfn import TabPFNRegressor
        from tabpfn.constants import ModelVersion
        torch.set_num_threads(threads)
        return TabPFNRegressor.create_default_for_version(ModelVersion.V2, random_state=seed)
    from tabicl import TabICLRegressor
    return TabICLRegressor(random_state=seed, n_jobs=threads, batch_size=1)  # one pass at a time, for the memory


def predict(model, fitted, x):
    """{"mean", "median"} of the predicted distributions, from one pass over the training samples."""
    out = fitted.predict(x, output_type="main" if model == "tabpfn" else list(STATS))
    return {s: np.asarray(out[s], dtype=float) for s in STATS}


# ---------------------------------------------------------------- the runs

def checksum(train, x_new):
    """Of the training samples' names and the new inputs: saved predictions of others are not reused."""
    names = "\n".join(r["file"] for r in train).encode()
    return hashlib.md5(names + np.round(x_new, 9).tobytes()).hexdigest()


def run(sets, parts, args):
    """{(model, target, fraction, seed): {set: {stat: predictions}, "n", "seconds"}}."""
    names = [n for n in sets if n != "train"]
    ends = np.cumsum([len(sets[n]) for n in names])
    x_new = np.vstack([baseline_cl.features(sets[n]) for n in names])
    os.makedirs(os.path.join(args.out, "preds"), exist_ok=True)
    out = {}
    jobs = [(m, "cl", f, s) for f in sorted(args.fractions) for s in SEEDS for m in args.models]
    jobs += [(m, "cd", 1.0, s) for s in SEEDS for m in args.models if 1.0 in args.fractions]
    for model, target, fraction, seed in jobs:
        train = parts[(fraction, seed)]
        md5 = checksum(train, x_new)
        path = os.path.join(args.out, "preds", f"{model}_v2_{target}_f{fraction:g}_s{seed}.npz")
        if os.path.exists(path):
            with np.load(path, allow_pickle=False) as d:
                if str(d["md5"]) != md5:
                    raise SystemExit(f"{path}: made from other samples; move it away to predict again")
                pred, seconds = {s: d[s] for s in STATS}, float(d["seconds"])
        else:
            t = time.time()
            fitted = make(model, seed, args.threads)
            fitted.fit(baseline_cl.features(train), np.array([r[KEYS[target]] for r in train]))
            pred = predict(model, fitted, x_new)
            seconds = time.time() - t
            for s in STATS:
                if pred[s].shape != (len(x_new),) or not np.isfinite(pred[s]).all():
                    raise SystemExit(f"{path}: the {s} has shape {pred[s].shape} or is not finite")
            np.savez(path, md5=md5, seconds=seconds, **pred)
        v = {"n": len(train), "seconds": seconds}
        for i, name in enumerate(names):
            v[name] = {s: pred[s][ends[i] - len(sets[name]):ends[i]] for s in STATS}
        out[(model, target, fraction, seed)] = v
        true = np.array([r[KEYS[target]] for r in sets["val"]])
        errors = ", ".join(f"{s} {100 * cb.rel(v['val'][s], true):.2f}%" for s in STATS)
        print(f"{LABELS[model]} {target} n={len(train):5d} seed {seed}: validation error {errors}  ({seconds:.0f} s)",
              flush=True)
    return out


def chosen(new, sets, model, target, fraction):
    """The mean or the median, whichever is closer on the validation samples (average of the seeds)."""
    true = np.array([r[KEYS[target]] for r in sets["val"]])
    return min(STATS, key=lambda s: np.mean([cb.rel(new[(model, target, fraction, seed)]["val"][s], true)
                                             for seed in SEEDS]))


# ---------------------------------------------------------------- results

def learning_curve(new, sets, args):
    true = np.array([r["cl_openfoam"] for r in sets["test"]])
    rows = []
    for model in args.models:
        for fraction in sorted(args.fractions):
            stat = chosen(new, sets, model, "cl", fraction)
            runs = [new[(model, "cl", fraction, s)] for s in SEEDS]
            error = float(np.mean([cb.rel(r["test"][stat], true) for r in runs]))
            rows.append({"model": model, "label": LABELS[model], "n_train": runs[0]["n"], "seeds": len(SEEDS),
                         "prediction": stat, "test_rel_error": error})
    return rows


def sweeps(new, sets, args):
    """Each sweep: the deviation from OpenFOAM at every ride height (mean of the seeds' predictions), next to
    the force network's (from its own sweep tables, where they exist)."""
    for folder in args.sweep:
        recs = sets["sweep:" + folder]
        name = os.path.basename(os.path.normpath(folder)).replace("sweep_", "")
        for target in ("cl", "cd"):
            true = np.array([r[KEYS[target]] for r in recs])
            table = {"h_over_c": [r["h_run"] for r in recs], "openfoam": np.abs(true)}
            for model in args.models:
                stat = chosen(new, sets, model, target, 1.0)
                p = np.mean([new[(model, target, 1.0, s)]["sweep:" + folder][stat] for s in SEEDS], axis=0)
                table[model + "_pct"] = 100 * (p / true - 1)
            path = os.path.join(args.final, NETWORK[target][0], f"sweep_{name}.csv")
            if os.path.exists(path):
                with open(path) as f:
                    net = {r["run"]: float(r["net_vs_openfoam_pct"]) for r in csv.DictReader(f)}
                table["network_pct"] = np.array([net[r["run"]] for r in recs])
            off = [k for k in table if k.endswith("_pct")]
            print(f"{name}, {NETWORK[target][1].lower()}: mean deviation from OpenFOAM over {len(recs)} ride heights: "
                  + ", ".join(f"{LABELS.get(k[:-4], 'force network')} {np.abs(table[k]).mean():.2f}% "
                              f"(largest {np.abs(table[k]).max():.2f}%)" for k in off))
            with open(os.path.join(args.out, f"sweep_{name}_{target}.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(list(table))
                for row in sorted(zip(*table.values())):
                    w.writerow([f"{v:.6g}" for v in row])


def main(argv=None):
    args = parse(argv)
    if 1.0 not in args.fractions and not args.validation_only:
        raise SystemExit("--fractions needs 1 (all the training samples) for the scores")
    t = time.time()
    sets = baseline_cl.load_sets(argparse.Namespace(data=args.data, files=args.files, test=args.test, stations=32,
                                                    airfoil_dirs=args.airfoil_dirs, val_percent=10, sweep=args.sweep))
    print("samples: " + ", ".join(f"{len(v)} {k}" for k, v in sets.items()) + f" ({time.time() - t:.0f} s)", flush=True)
    new = run(sets, cb.subsets(sets, args.fractions), args)
    if args.validation_only:
        return

    models = cb.final_models(sets, args.final, os.path.join(args.final, "classical"))
    for model in args.models:
        for target in ("cl", "cd"):
            stat = chosen(new, sets, model, target, 1.0)
            runs = [new[(model, target, 1.0, s)] for s in SEEDS]
            models[(model, target)] = {"label": LABELS[model], "val": [r["val"][stat] for r in runs],
                                       "test": [r["test"][stat] for r in runs], "settings": {"prediction": stat},
                                       "edges": []}
    rows = cb.scores(models, sets)
    print("\nTest samples, against OpenFOAM's forces; 'closer': samples and airfoils on which the downforce "
          "(drag) network is closer, Wilcoxon p over the airfoils")
    print(f"{'':3s}{'model':50s} {'validation':>10s} {'test':>7s} {'RMSE':>8s} {'largest':>8s} {'closer':>16s}  "
          "p (airfoils)")
    for r in rows:
        closer = (f"{r['network_closer_samples']:>3d}/{r['n_samples']}, {r['network_closer_airfoils']:>2d}/{r['n_airfoils']}"
                  if "network_closer_samples" in r else "(reference)")
        p = f"{r['wilcoxon_p_airfoils']:.1e}" if "wilcoxon_p_airfoils" in r else ""
        print(f"{r['coefficient']} {r['label']:50s} {100 * r['val_rel_error']:9.2f}% {100 * r['test_rel_error']:6.2f}% "
              f"{r['test_rmse']:8.5f} {r['test_largest_error']:8.5f} {closer:>16s}  {p}")
    lc = learning_curve(new, sets, args)
    print("\nDownforce, test error against the number of training samples (mean over the seeds):")
    for r in lc:
        print(f"  {r['label']} n={r['n_train']:5d}: {100 * r['test_rel_error']:6.2f}% ({r['prediction']})")
    print()
    sweeps(new, sets, args)
    if args.csv:
        cb.write_csv(args.csv, [c for c in cb.SCORE_COLUMNS if c != "settings_at_end_of_range"],
                     [{k: v for k, v in r.items() if k != "settings_at_end_of_range"} for r in rows
                      if r["model"] in (*args.models, "network")])
    if args.learning_curve_csv:
        cb.write_csv(args.learning_curve_csv, list(lc[0]), lc)


if __name__ == "__main__":
    main()
