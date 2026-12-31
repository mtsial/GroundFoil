# How to run it

[README](../README.md) · [All steps](steps.md) · [Every command](commands.md)

The commands most people need. The simulations run in Docker, everything else
in Python on Windows.

- [Set up](#set-up)
- [Run a simulation](#run-a-simulation)
- [Get the data and the networks](#get-the-data-and-the-networks)
- [Predict any wing](#predict-any-wing)
- [Reproduce the paper's numbers](#reproduce-the-papers-numbers)

## Set up

You need Docker Desktop and Python. In the project folder, in PowerShell:
```powershell
docker build -t openfoam-ml .     # OpenFOAM v2606 + gmsh + Python
git clone --config core.autocrlf=false https://github.com/thunil/Deep-Flow-Prediction.git
cd Deep-Flow-Prediction
git apply ../patches/openfoam-v2606.patch
cd ..
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run a simulation

Start the container:
```powershell
docker run -it --rm -v ${PWD}:/work openfoam-ml
```
Inside it (a simulation takes a few minutes):
```bash
cd /work/Deep-Flow-Prediction/data && bash download_airfoils.sh    # only once
cd /work/ground_effect
python3 groundGen.py --airfoil naca23012.dat --h 0.2 --alpha 4 --U 30
python3 /work/scripts/view_sample.py data/train/<file>.npz /work/results/sample.png
```
`--h` is the ride height in chords, `--alpha` the angle in degrees and `--U` the
speed in m/s. The last line draws the result.

## Get the data and the networks

Download the files from [Zenodo](https://doi.org/10.5281/zenodo.24424328) into the
project folder and unzip them in this order:
```powershell
.venv\Scripts\python.exe -m zipfile -e groundfoil_samples.zip ground_effect\data\dataset
.venv\Scripts\python.exe -m zipfile -e groundfoil_models.zip ground_effect\data\unet
.venv\Scripts\python.exe -m zipfile -e groundfoil_drag_models.zip ground_effect\data\unet
.venv\Scripts\python.exe -m zipfile -e sweep_naca4412.zip ground_effect\data
.venv\Scripts\python.exe -m zipfile -e sweep_peaks.zip ground_effect\data
.venv\Scripts\python.exe -m zipfile -e sweep_goe775_check.zip ground_effect\data
.venv\Scripts\python.exe -m zipfile -e ride_height_map.zip ground_effect\data
.venv\Scripts\python.exe -m zipfile -e groundfoil_paper_files.zip ground_effect\data
```
The last file comes with version 1.2, published with the paper. To check the
downloads, run `sha256sum -c SHA256SUMS.txt` in Git Bash.

### Airfoil smoothing

The airfoil files are not on Zenodo, because the UIUC database states no terms for
passing them on. Make them from the files that `download_airfoils.sh` fetched (a
few minutes):
```powershell
.venv\Scripts\python.exe ground_effect\smooth_airfoils.py Deep-Flow-Prediction\data\airfoil_database --out data\airfoil_database_smooth --jobs 8
.venv\Scripts\python.exe ground_effect\smooth_airfoils.py Deep-Flow-Prediction\data\airfoil_database_test --out data\airfoil_database_test_smooth --jobs 8
```
To check them, run `sha256sum -c ../airfoil_checksums.txt` in Git Bash, in the
folder `data`.

## Predict any wing

`--airfoil` takes an airfoil file, `nacaXXXX` or a name from the dataset:
```powershell
cd ground_effect
$final = "data\unet\final"
..\.venv\Scripts\python.exe predict.py --airfoil naca4412 --h 0.1 --alpha 4 --U 30 --force-model $final\baseline_cl_openfoam\s0 $final\baseline_cl_openfoam\s1 --surface-model $final\surface_model\s0 $final\surface_model\s1 --model $final\final_unet\f1_scratch_s0\model.pt $final\final_unet\f1_scratch_s1\model.pt --plot flow.png
```
It prints the downforce from each network, with the drag and the moment, and
draws the flow. [More options](commands.md#predictions-for-any-wing-and-pictures-of-the-flow).

## Reproduce the paper's numbers

With the data and the airfoil files in place:
```powershell
cd ground_effect
..\.venv\Scripts\python.exe check_results.py    # the main numbers (half a minute)
..\.venv\Scripts\python.exe paper_figures.py    # the figures, into data\paper_figures (a minute)
..\.venv\Scripts\python.exe paper_tables.py     # the tables
```
The LES data are not public, so the validation figure lacks the LES points.

---

[README](../README.md) · [All steps](steps.md) · [Every command](commands.md)
