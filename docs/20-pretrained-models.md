# 20. Modern pre-trained models: do they beat the small networks?

[README](../README.md) · ← [19. Classical regressions](19-classical-baselines.md) · [Workflow](../README.md#workflow)

Not here. TabPFN v2 and TabICL v2 are large networks for tables of numbers,
trained beforehand by their authors on synthetic tables. Used as published,
they are 1.8–2.0% off for the downforce on the 28 test airfoils, where our
small network is 1.2% off. For the drag the small network is also closer on
average, but not by a margin we can be sure of.

*Words used here: [glossary](glossary.md). References: [list](references.md).*

---

**The test.** The same inputs, samples and scores as in
[step 19](19-classical-baselines.md). Nothing is trained: for every prediction
the two models read the training samples together with the new inputs. The
command is in [How to run it](howto.md#pre-trained-models).

| Error on the 102 test samples | Downforce | Drag |
|---|---|---|
| Small networks (steps 14 and 17) | 1.24% | 1.60% |
| Gaussian process (step 16) | 1.50% | – |
| TabICL v2 | 1.80% (p = 0.02) | 2.25% (p = 0.31) |
| TabPFN v2 | 2.00% (p = 0.001) | 2.14% (p = 0.07) |

p: against the small network, over the 28 airfoils
([all scores](../results/foundation_baselines.csv)).

The downforce with less data ([table](../results/foundation_learning_curve.csv)):

| Training samples | 97 | 193 | 386 | 772 | 1,544 | 3,088 | 6,177 |
|---|---|---|---|---|---|---|---|
| Small network | 12.4% | 6.0% | 3.1% | 2.2% | 1.8% | 1.4% | 1.2% |
| Gaussian process | 7.4% | 5.3% | 3.7% | 2.7% | 2.5% | 2.1% | 1.5% |
| TabICL v2 | 8.5% | 5.3% | 3.6% | 2.8% | 2.2% | 2.1% | 1.8% |
| TabPFN v2 | 7.5% | 6.1% | 4.6% | 3.6% | 2.8% | 2.4% | 2.0% |

- **With little data** they are about as good as the Gaussian process; from
  about 400 samples on, the small network is ahead.
- **Closest to the ground** (h/c below 0.08) they fall behind most: 3.4% and
  4.5% off, against 1.9%.
- **Settings:** the small network's were tuned, so we also tried others for
  the two models, on the validation samples. None gained more than 0.06
  points, so both keep their defaults.
- **Not tested:** fine-tuning them on our data, and newer versions of TabPFN,
  whose licence differs.

Built with PriorLabs-TabPFN
([licence](https://huggingface.co/Prior-Labs/TabPFN-v2-reg/blob/main/LICENSE.txt)).

---

[README](../README.md) · ← [19. Classical regressions](19-classical-baselines.md) · [Workflow](../README.md#workflow)
