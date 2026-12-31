# GroundFoil: deep learning for inverted airfoils in ground effect

[![Code DOI: 10.5281/zenodo.24176980](https://img.shields.io/badge/Code_DOI-10.5281%2Fzenodo.24176980-blue)](https://doi.org/10.5281/zenodo.24176980)
[![Dataset DOI: 10.5281/zenodo.24424328](https://img.shields.io/badge/Dataset_DOI-10.5281%2Fzenodo.24424328-blue)](https://doi.org/10.5281/zenodo.24424328)

GroundFoil predicts the airflow and the forces of upside-down wings close to
the ground, like the front wing of a racing car. It has two parts: a dataset of
6,988 flow simulations of 1,444 airfoils (OpenFOAM, steady 2D RANS), and neural
networks trained and tested on it. It builds on the work of
[Thuerey et al.](https://github.com/thunil/Deep-Flow-Prediction), which we
reproduced first.

[The study in twenty steps](docs/steps.md) · [All results](docs/results.md) · [How to run it](docs/howto.md) · [Glossary](docs/glossary.md)

![A test sample: the U-Net's three inputs and the three simulated fields it learns to predict](results/unet_inputs.png)

*A test sample, the airfoil goe331 at 0.21 chords above the ground. Top: what the
largest network, a U-Net, gets. Bottom: what it learns to predict, the pressure
and the velocity.*

## Main results

On 28 airfoils the networks have not seen, compared with OpenFOAM:

| | Result |
|---|---|
| Whole flow field (U-Net) | 0.99% error |
| Downforce (small network) | 1.2% error; 4.0% from the U-Net's pressure |
| Drag (small network) | 1.6% error; the simulations themselves are uncertain by about 10% |
| Time for one prediction | 0.65 ms with a small network, 318 s with OpenFOAM |
| Ride height with the most downforce | 1.4% off (median, eight unseen wings) |

- **Checked:** the simulations were compared with finer meshes, a high-resolution
  LES and wind-tunnel tests of an F1 front wing. Corrected for the wing's tips, the
  downforce is within about 5%, but less certain below 0.18 chords.
- **Not covered:** 12.3% of the runs, mostly close to the ground, found no steady
  solution. They are left out.

[All results](docs/results.md) ·
[Check the main numbers yourself](docs/howto.md#the-papers-numbers-figures-and-tables), in half a minute

## Workflow

[The study in twenty steps](docs/steps.md), each with its own page:

| Steps | |
|---|---|
| 1 | repeating Thuerey et al.'s study |
| 2–6 | setting up and checking the simulations |
| 7 | the dataset |
| 8–17 | the networks |
| 18 | where the downforce peaks |
| 19–20 | other models, for comparison |

Also: [every command](docs/howto.md), [every file](docs/layout.md) and a
[glossary](docs/glossary.md).

## Quick start

You need Docker Desktop. In this folder, in PowerShell:
```powershell
docker build -t openfoam-ml .     # OpenFOAM v2606 + gmsh + Python
git clone --config core.autocrlf=false https://github.com/thunil/Deep-Flow-Prediction.git
docker run -it --rm -v ${PWD}:/work openfoam-ml
```
Inside the container, one simulation (a few minutes):
```bash
cd /work/Deep-Flow-Prediction/data && bash download_airfoils.sh
cd /work/ground_effect
python3 groundGen.py --airfoil naca23012.dat --alpha 4 --h 0.2 --U 30
```
To predict without a simulation, see
[predictions for any wing](docs/howto.md#predictions-for-any-wing-and-pictures-of-the-flow).

## Data

The simulations and the trained networks are on Zenodo:
https://doi.org/10.5281/zenodo.24424328

## Reference

A paper is in preparation. Until then, please cite the code and the dataset:

- M. T. A. Sial, *GroundFoil: deep learning for inverted airfoils in ground effect*,
  Zenodo, https://doi.org/10.5281/zenodo.24176980
- M. T. A. Sial, *GroundFoil dataset: RANS simulations of inverted airfoils in ground
  effect, and trained surrogate models*, Zenodo, https://doi.org/10.5281/zenodo.24424328
- N. Thuerey, K. Weissenow, L. Prantl and X. Hu, "Deep learning methods for
  Reynolds-averaged Navier–Stokes simulations of airfoil flows", *AIAA Journal* 58(1),
  25–36, 2020, https://doi.org/10.2514/1.J058291

[Other references](docs/references.md). The airfoil shapes come from the
[UIUC database](https://m-selig.ae.illinois.edu/ads/coord_database.html).

## License

[Apache License 2.0](LICENSE), as the original code.
