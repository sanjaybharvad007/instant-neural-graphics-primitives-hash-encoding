# Instant Neural Graphics Primitives: the Multiresolution Hash Encoding, from Scratch

**A from-scratch implementation of the hash encoding from NVIDIA's Instant NGP paper, with measurements of where it wins, where it only ties, and what it costs. Includes a hand-written C inference kernel.**

A small neural network can store a photo, a 3-D shape or a whole scene as a function from coordinates to values. Such networks used to be slow to train and blurry. In 2022, Müller, Evans, Schied and Keller at NVIDIA showed that replacing the network's input with a lookup into a few small trainable hash tables made them train in seconds. This repository builds that encoding with no graphics or NeRF library and tests it on a CPU.

![One photo fitted four ways](results/figures/fig1_reconstructions.png)

| Result | Number |
|---|---|
| Photo fit after one minute, hash encoding | 32.6 dB |
| Same photo after two minutes, positional encoding with a comparable number of parameters | 21.1 dB |
| Time to reach 20 dB: hash against that baseline | 2.9 s against 91 s |
| Smooth 3-D shape: hash against positional encoding | no difference in quality, 4.4× slower |
| Small radiance field at equal training time | 39.6 dB against 39.2 dB, a tie |
| C inference kernel against PyTorch, one thread | 4.2× faster after one loop change |

PSNR is in decibels: +10 dB is a tenfold smaller squared error. Everything ran on two CPU cores; all 66 training runs take about 35 minutes. Every number below was produced by `python -m ingp all` and is stored in [`results/`](results/).

A longer narrative version of this page, written as a blog post, is in [`docs/BLOG.md`](docs/BLOG.md).

---

## Contents

1. [Summary of findings](#1-summary-of-findings)
2. [How the encoding works](#2-how-the-encoding-works)
3. [Setup](#3-setup)
4. [Results](#4-results)
5. [What did not work](#5-what-did-not-work)
6. [Limitations](#6-limitations)
7. [Reproducing](#7-reproducing)
8. [Repository layout](#8-repository-layout)
9. [The library](#9-the-library)
10. [Viewer](#10-viewer)
11. [Testing](#11-testing)
12. [References](#12-references)

---

## 1. Summary of findings

| # | Finding | Section |
|---|---|---|
| 1 | **On photos the hash encoding is in a different class.** 32.6 dB on one photo and 42.2 dB on another, against 21.1 and 28.8 dB for a positional-encoding MLP with two thirds as many parameters and twice the training time. | §4.1 |
| 2 | **It gets there fast.** By the time the small positional-encoding model finishes (14 s), the hash model is 7 dB ahead of it. | §4.1 |
| 3 | **Quality is bought with table memory, smoothly.** From 1,024 to 262,144 rows per level, PSNR rises from 22.1 to 35.6 dB. Even with 257 grid vertices sharing every row at the finest level, it still beats the large positional-encoding baseline. | §4.2 |
| 4 | **Collisions degrade quality gracefully.** There is no cliff where hashing starts; each halving of the table costs 1.5 to 3 dB. | §4.2 |
| 5 | **More levels help with diminishing returns**: 21.7 dB with 2 levels, 30.8 with 8, 33.8 with 16, at a cost in time that is linear in the number of levels. | §4.3 |
| 6 | **Interpolation is most of the cost and little of the quality on this task.** Nearest-vertex lookup is 2.9× faster and 1.3 dB worse. | §4.3 |
| 7 | **On a smooth shape the encoding buys nothing.** A signed-distance function of three simple solids is fitted equally well by a 6,785-parameter positional-encoding MLP, in a quarter of the time. | §4.4 |
| 8 | **On a small radiance field it wins per step and ties per second.** After 400 steps: 39.6 dB against 30.8. After equal training time: 39.6 against 39.2. | §4.5 |
| 9 | **A loop order in the C kernel is worth 3.2×.** Writing the MLP so each output has its own accumulator lets the compiler vectorise it: 0.59 to 1.91 megapixels per second on one thread, with no intrinsics and no `-ffast-math`. | §4.6 |

Findings 1 to 5 agree with the paper. Findings 6 to 8 are qualifications that a CPU and small problems make visible; §6 explains why they should not be read as contradicting it.

---

## 2. How the encoding works

A neural field is a function `f(x) → value` with `x` a coordinate. The difficulty is that an MLP given a raw coordinate learns smooth functions easily and fine detail very slowly. Two fixes are compared here.

**Positional (frequency) encoding.** Feed the MLP `sin` and `cos` of the coordinate at many frequencies. This is what the original NeRF did. It has no trainable parameters, so all the detail must be stored in the MLP's weights, and every weight affects every pixel.

**Multiresolution hash encoding.** Lay several grids over the domain, from coarse (8 cells across) to fine (512 across). Store a short trainable feature vector at every grid vertex. To encode a point, find the cell it falls in at each level, interpolate the feature vectors at that cell's corners, and concatenate the results from all levels. A tiny MLP turns that into the output.

Two things make this work:

- **Locality.** A training sample only touches the handful of table rows around it. Learning one part of the image does not disturb another, and each step is a few memory lookups plus a very small MLP.
- **Hashing instead of allocating.** A 512×512 grid has 263,169 vertices; in 3-D a fine grid has millions. The encoding caps every level at `T` rows. Coarse levels fit and get one row per vertex. Fine levels do not, so a vertex's row is chosen by a hash of its integer coordinates, and several vertices share a row. Nothing resolves these collisions. The paper's argument is that colliding vertices rarely both matter (most of a scene is empty or smooth), the gradients of the ones that do matter dominate, and the MLP can use the other levels to tell colliding points apart.

With the baseline settings here (12 levels, 2 features, `T = 2¹⁵`), the nine coarsest levels are stored exactly and the three finest hash, with 1.8, 3.8 and 8.0 vertices per row.

---

## 3. Setup

Full definitions are in [`docs/METHODS.md`](docs/METHODS.md).

**Three tasks.**

| Task | Input → output | Trained on | Scored by |
|---|---|---|---|
| Photo | (x, y) → RGB | random pixels of a 640×427 photo | PSNR over all pixels |
| Shape | (x, y, z) → signed distance | random points around three analytic solids | inside/outside overlap (IoU) on a 48³ grid |
| Radiance field | (x, y, z) → density, colour | 24 rendered 48×48 photographs, through volume rendering | PSNR on 6 held-out views |

The scene for the 3-D tasks is analytic (a torus, a sphere and a rounded box), so ground truth is exact and nothing has to be downloaded. The photos ship with scikit-learn.

**Four models on photos.**

| Model | Encoding | MLP | Parameters |
|---|---|---|---:|
| raw coordinates | none | 2×64 | 4,547 |
| frequency | 10 octaves | 2×64 | 7,107 |
| frequency, large MLP | 10 octaves | 4×256 | 209,155 |
| hash | 12 levels, 2¹⁵ rows | 2×64 | 305,423 |

The large frequency model exists so that the hash encoding is compared with something of similar size and not only with models 40 times smaller.

**Training.** Adam with the paper's settings. Each model uses the better of a small grid of learning rates. One CPU thread per run; "seconds" counts optimisation only, never evaluation.

**Study design.** Three seeds per setting. Tables give the mean with the lowest and highest seed.

---
