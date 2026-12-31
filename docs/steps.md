# The study, step by step

[README](../README.md) · [All results](results.md)

Twenty steps, each with its own page. The numbers are those of each step; the
final ones are in [All results](results.md).

1. **[Reproduction](01-reproduction.md):** Thuerey et al.'s free-air
   study on current software, with the paper's errors.
2. **[Ground-effect setup](02-ground-effect-setup.md):** the airfoil
   upside down above a moving ground; the iterations, the incoming turbulence
   and the solver settings.
3. **[Mesh study](03-mesh-study.md):** a mesh on which the downforce is
   converged (GCI 0.04%), with skin friction within 7–8% of high-resolution LES.
4. **[Wind-tunnel validation](04-wind-tunnel.md):** the Tyrrell 026 F1
   wing; within about 5% of the tunnel down to 0.18 chords from the ground,
   once corrected for the tips of the tunnel's wing.
5. **[Airfoil shapes](05-airfoil-shapes.md):** all airfoil files
   smoothed (1,462 used).
6. **[Parameter scan](06-parameter-scan.md):** where steady RANS
   converges, and the rules for keeping a run.
7. **[The dataset](07-dataset.md):** the first 4,000 runs, and 102 test
   samples on 28 airfoils kept out of training.
8. **[U-Net learning curve](08-unet-learning-curve.md):** a 1.8% error
   on unseen airfoils with 789 samples (24% for the free-air model as it is).
9. **[Downforce](09-downforce.md):** the downforce from the predicted
   pressure, 11% off, and 7.7% with a loss weighted next to the wing.
10. **[All the data](10-all-data.md):** with 3,096 samples, downforce
    6.2% and field 1.4%, both still falling.
11. **[A new wing](11-naca4412-sweep.md):** the NACA 4412, never seen:
    downforce within 5%, peak at the CFD's ride height.
12. **[The F1 wing](12-tyrrell026-sweep.md):** the Tyrrell 026: the
    curve's shape right, but 10–19% too little downforce.
13. **[The exact wing shape](13-distance-input.md):** the distance to
    the wing's surface as an input: downforce 3.9%, field 0.9%.
14. **[The downforce alone](14-downforce-model.md):** a small network for
    the downforce beats the U-Net's: 1.6% against 3.9%.
15. **[The pressure along the wing](15-surface-model.md):** a network for
    the surface pressure and friction: the downforce, the drag, the moment
    and where the flow separates.
16. **[All the data](16-final-models.md):** the final models on 6,177
    samples; a Gaussian process is best with up to about 200 samples.
17. **[The drag alone](17-drag-model.md):** a network for the drag,
    1.6% against 7.5% for the drag added up along the surface.
18. **[Where the downforce peaks](18-ride-height-map.md):** the peak's
    ride height for all 1,444 airfoils, checked against 264 new simulations.
19. **[Classical regressions](19-classical-baselines.md):** polynomial,
    random forest and support vector regression, three to five times less
    accurate than the networks.
20. **[Pre-trained models](20-pretrained-models.md):** two modern
    networks for tables, as published: 1.8–2.0% for the downforce, against
    the small network's 1.2%.

---

[README](../README.md) · [All results](results.md)
