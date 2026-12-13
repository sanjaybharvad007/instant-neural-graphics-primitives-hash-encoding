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

## 4. Results

### 4.1 Photos

![Quality against training time](results/figures/fig2_training_curves.png)

| Photo | Model | Steps | Seconds | Final PSNR, dB | Seconds to 20 dB | Hash PSNR after the same time |
|---|---|---:|---:|---:|---:|---:|
| china | raw coordinates | 1,000 | 10 | 17.39 (17.28–17.56) | never | 25.6 |
| china | frequency | 1,000 | 14 | 19.72 (19.62–19.86) | never | 27.0 |
| china | frequency, large MLP | 600 | 119 | 21.07 (21.01–21.21) | 91 | 32.6 |
| china | hash | 1,000 | 59 | 32.56 (32.45–32.63) | 2.9 | |
| flower | raw coordinates | 1,000 | 12 | 22.21 (22.14–22.25) | 2.2 | 38.3 |
| flower | frequency | 1,000 | 12 | 26.37 (25.99–26.61) | 0.5 | 38.4 |
| flower | frequency, large MLP | 600 | 149 | 28.84 (28.77–28.88) | 20 | 42.2 |
| flower | hash | 1,000 | 59 | 42.15 (41.86–42.39) | 1.5 | |

The last column is the fair comparison: what the hash model had reached by the moment each other model stopped. It is ahead of every baseline at that baseline's own finishing time, by 7 to 16 dB.

The seed ranges are a few hundredths to a few tenths of a dB. The gap between the hash model and any baseline is at least 11 dB.

Per step, the hash model is the most expensive of the small models (59 ms against 14 ms for the small frequency model) and half the cost of the large one (199 ms). Its advantage comes from how much each step achieves.

In the first second of training the small frequency model is ahead: it takes cheaper steps and the hash tables start near zero. The curves cross at about 2 seconds.

The figure at the top shows what the numbers look like. Raw coordinates give a blur. The frequency models show the building and lose the texture, with a woven artefact from the axis-aligned sines. The hash model keeps roof tiles and foliage.

![The hash model during training](results/figures/fig7_progress.png)

### 4.2 Table size and collisions

![Table size sweep](results/figures/fig3_table_size.png)

| Rows per level | Parameters | Levels that hash (of 12) | Vertices per row, finest level | PSNR, dB |
|---:|---:|---:|---:|---:|
| 1,024 | 24,687 | 8 | 257 | 22.11 (22.07–22.16) |
| 4,096 | 65,811 | 6 | 64 | 25.04 (24.92–25.11) |
| 16,384 | 185,437 | 4 | 16 | 29.60 (29.41–29.88) |
| 32,768 | 305,423 | 3 | 8 | 32.56 (32.45–32.63) |
| 65,536 | 487,121 | 2 | 4 | 34.40 (33.68–34.93) |
| 262,144 | 995,667 | 1 | 1.0 | 35.55 (34.13–36.40) |

Three things to read off this table.

**Quality tracks memory with no cliff.** Each doubling of the table is worth 1.5 to 3 dB until collisions are nearly gone. The encoding does not fall apart when hashing begins; it loses a little at a time.

**Heavy collisions are survivable.** At 1,024 rows, two thirds of the levels are hashed and each row of the finest level is shared by 257 vertices. The result, 22.1 dB with 24,687 parameters, is still better than the large frequency model's 21.1 dB with 209,155.

**The last doubling buys little.** Going from 4 vertices per row to 1 quadruples the finest table and adds 1.2 dB, with a seed range wider than that gain. Time per step barely changes with table size (56 to 65 s per 1,000 steps), since a lookup costs the same in a small table or a large one at these sizes.

### 4.3 Levels and interpolation

![Level sweep](results/figures/fig4_levels.png)

| Levels | Parameters | PSNR, dB | Seconds |
|---:|---:|---:|---:|
| 2 | 70,373 | 21.68 (21.61–21.80) | 18 |
| 4 | 106,089 | 26.90 (26.68–27.23) | 28 |
| 8 | 207,629 | 30.81 (30.75–30.91) | 46 |
| 12 | 305,423 | 32.56 (32.45–32.63) | 59 |
| 16 | 404,091 | 33.84 (33.77–33.92) | 81 |

The coarsest and finest resolutions are the same in every row; only the number of grids in between changes. Two levels (one 8-cell grid and one 512-cell grid) reach 21.7 dB. Filling in the intermediate scales is worth another 12 dB. Time grows linearly with levels and quality does not, so the right count depends on the budget.

| Lookup | PSNR, dB | Seconds |
|---|---:|---:|
| bilinear interpolation of 4 vertices | 32.56 (32.45–32.63) | 59 |
| nearest vertex | 31.27 (31.24–31.30) | 20 |

Snapping to the nearest vertex is 2.9 times faster and costs 1.3 dB. On this task that is a good trade, and it should not be generalised: the photo is sampled only at pixel centres, and the finest grid (512 across) is close to the pixel grid (640 across), so there is little between vertices to interpolate. A nearest-vertex field is piecewise constant, which shows as blocks when the image is rendered above its training resolution and gives zero gradients with respect to position, which the 3-D tasks rely on.

### 4.4 A smooth 3-D shape: no benefit

| Model | Parameters | Inside/outside IoU | Error near the surface | Seconds |
|---|---:|---:|---:|---:|
| frequency, 2×64 MLP | 6,785 | 0.957 (0.947–0.970) | 0.0015 (0.0013–0.0018) | 18 |
| hash, 2×64 MLP | 265,961 | 0.958 (0.945–0.967) | 0.0014 (0.0012–0.0016) | 77 |

The two are indistinguishable in quality. The hash model has 39 times the parameters and takes 4.4 times as long.

The shape is a torus, a sphere and a rounded box. Its distance function is smooth almost everywhere and has no fine detail. A small MLP with a few sine features can represent that directly; the hash tables have nothing to add. The encoding's benefit is proportional to how much high-frequency content there is to store.

### 4.5 A small radiance field: better per step, level per second

![Radiance field](results/figures/fig5_nerf.png)

The network outputs density and colour at 3-D points and is trained only by comparing rendered rays with pixels of 24 photographs.

| Model | Seconds per 100 steps | PSNR at step 400 | Seconds to 30 dB | PSNR after 86 s |
|---|---:|---:|---:|---:|
| frequency, 2×64 MLP | 4.6 | 30.8 | 17 | 39.2 (39.0–39.6) |
| hash, 2×64 MLP | 21.5 | 39.6 | 31 | 39.6 (36.5–41.9) |

Per optimisation step the hash model learns much faster: 39.6 dB after 400 steps against 30.8. Each of its steps costs 4.7 times as much on a CPU. Given the same 86 seconds, the frequency model takes 1,800 steps and arrives at 39.2 dB. On wall-clock time the two are level, and the frequency model reaches 30 dB first.

The hash model's seed range is also wide (5.4 dB against 0.6).

This is a small, smooth scene at 48×48 pixels, the same shapes as §4.4. It is the 3-D counterpart of that result with more headroom. See §6 for why this does not transfer to real scenes on a GPU.

### 4.6 The C inference kernel

`kernel/hashgrid.c` evaluates a trained photo model at any resolution: about 230 lines of C with OpenMP, no dependencies. Its output matches PyTorch to within one of 255 levels, with 0.001% of values differing at all.

![Inference throughput](results/figures/fig6_kernel.png)

Megapixels per second at 1280×854, twice the training resolution:

| Engine | Mpix/s | Against PyTorch |
|---|---:|---:|
| PyTorch, 1 thread | 0.46 | 1.0× |
| C, textbook MLP loop, 1 thread | 0.59 | 1.3× |
| C, vectorisable MLP loop, 1 thread | 1.91 | 4.2× |
| C, vectorisable MLP loop, 2 threads | 3.81 | 8.3× |

The first version of the kernel was only 1.3 times faster than PyTorch. The time was in the MLP, written the obvious way:

```c
for (o = 0; o < n_out; o++) {            /* for each output ...          */
    float s = bias[o];
    for (i = 0; i < n_in; i++)           /* ... sum over the inputs      */
        s += w[o][i] * x[i];
    y[o] = s;
}
```

The inner loop is one running floating-point sum. C does not allow the compiler to reorder it, so it cannot use vector instructions without `-ffast-math`. Swapping the loops gives every output its own accumulator:

```c
memcpy(y, bias, n_out * sizeof(float));
for (i = 0; i < n_in; i++) {             /* for each input ...           */
    if (x[i] == 0) continue;             /* (zero after ReLU: skip)      */
    for (o = 0; o < n_out; o++)          /* ... add it to every output   */
        y[o] += w_t[i][o] * x[i];
}
```

Now the inner loop is independent across `o` and vectorises as written. That change alone is 3.2×, with the same compiler flags. Both forms are in the source behind a compile-time switch, and a test checks they produce the same image. Two threads give a further 2.0× on this two-core machine.

These are CPU numbers from a small scalar kernel. The published system runs on a GPU with hand-tuned CUDA and is orders of magnitude faster; nothing here measures that.

---

## 5. What did not work

The full log is in [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md).

- **Comparing only against small baselines.** The first comparison was hash (305k parameters) against a 7k-parameter frequency model, which flatters the hash encoding. A 209k-parameter frequency model was added. It closes 1.4 dB of a 13 dB gap.
- **The large frequency model diverged at the hash model's learning rate.** At 0.01 it sat at 9.4 dB. Each model now uses the better of a small grid (0.003 for that one).
- **The radiance-field comparison was first run at equal steps**, which showed the hash model 9 dB ahead. The frequency model had used a fifth of the time. Re-run at equal time, the gap is 0.4 dB.
- **The shape task was expected to show the encoding's benefit in 3-D.** It shows none (§4.4).
- **The first C kernel was barely faster than PyTorch** (1.3×). Profiling by elimination pointed at the MLP, and the loop interchange in §4.6 fixed it.
- **The "textbook" baseline was at first unfairly slow.** After the weights were transposed for the fast loop, the textbook loop read them with a stride and dropped to 0.43 Mpix/s. It now reads its own row-major copy (0.59).

---

## 6. Limitations

- **CPU only.** The hash encoding was designed for GPUs, where thousands of table lookups run in parallel and a tiny MLP is nearly free. On a CPU in PyTorch the lookups are comparatively expensive, which is why per-second results (§4.4, §4.5) are less favourable than per-step ones. The paper's headline speed claims are about GPU implementations and are not tested here.
- **Small problems.** A 640×427 photo, a three-solid shape, 48×48 views of a smooth scene. The paper's results are on gigapixel images and real captured scenes, where there is far more detail for the tables to hold and far more for a small MLP to fail at. The ties in §4.4 and §4.5 are results about easy problems.
- **Scaled-down settings.** 12 levels and 2¹⁵ rows against the paper's 16 and 2¹⁹.
- **Photo fitting is memorisation.** The model is scored on the pixels it was trained on. This measures speed and compactness of storage, not generalisation.
- **No view dependence, no occupancy grid.** The radiance field has no reflections, and rays are sampled uniformly with no empty-space skipping, which is a large part of the published system's speed.
- **Learning rates were chosen from two or three values per model**, not tuned carefully. A better-tuned frequency baseline would narrow the gaps somewhat.
- **Baselines are 2020-era.** There is no comparison with later encodings (tensor factorisations, Gaussian splats).
- **Three seeds.** Enough for the photo results, where ranges are tiny. Thin for the radiance field, where the hash model's seeds span 5 dB.
- **Timings include contention** from two runs sharing two cores. They are comparable with each other and not with another machine.
- **The C kernel covers 2-D inference only.** No training, no 3-D, no hand-written SIMD.

---

## 7. Reproducing

Requirements: Python 3.10 or later, PyTorch, scikit-learn (for the two photos), Pillow, matplotlib, pytest. A C compiler for the kernel (skipped if absent). No GPU, no downloads.

```bash
pip install -r requirements.txt

python -m ingp all         # train 66 runs, run 8 experiments, write figures and tables
python -m ingp list        # score, size and training time of every run
```

`all` takes about 35 minutes on two cores (60 CPU-minutes of training). Each stage can be run alone and training is cached per run:

```bash
python -m ingp train --only nerf          # one sweep
python -m ingp analyze --only kernel      # one experiment
python -m ingp report                     # figures, tables.md, summary.json
```

**Rendering the shipped model without training anything.** The photo model is committed under `results/models/` (1.2 MB). It is a function of continuous coordinates, so it can be rendered at any resolution:

```bash
python scripts/render.py --width 1920 --engine c --threads 2 --out china_1920.png
```

```
1920x1281 rendered with c in 0.84 s (2.93 megapixels per second) -> china_1920.png
```

**Building the kernel by hand.**

```bash
gcc -O3 -march=native -fopenmp -o hashgrid kernel/hashgrid.c -lm
gcc -O3 -march=native -fopenmp -DTEXTBOOK_MLP -o hashgrid_textbook kernel/hashgrid.c -lm
```

**Expect different timings.** Quality numbers should reproduce to within a few tenths of a dB. Timings depend on the machine; the ratios are what to compare. See [`docs/REPRODUCING.md`](docs/REPRODUCING.md).

**Docker.** `docker build -t ingp . && docker run --rm -v "$PWD/results:/work/results" ingp`. The Dockerfile has not been built; the environment this was developed in has no Docker daemon.

---

## 8. Repository layout

```
ingp/
  encoding.py          identity, frequency and multiresolution hash encodings
  field.py             encoding + MLP
  scene.py             analytic 3-D scene and cameras
  render.py            ray-box intersection and volume rendering
  tasks.py             photo, signed-distance and radiance-field tasks
  train.py             fitting loop that records quality against steps and seconds
  export.py            binary export for the C kernel; build and run helpers
  registry.py          the 66 runs
  runner.py            parallel, cached execution
  store.py             SQLite store for runs and measurements
  stats.py             summaries over seeds
  experiments/         the eight experiments, E1–E8
  report/              figures and tables
  cli.py               python -m ingp {train,analyze,report,all,list}
kernel/
  hashgrid.c           C inference kernel with OpenMP
tests/                 51 tests
scripts/
  render.py            render the shipped model at any resolution
viewer/                TypeScript page comparing methods at equal training time
results/
  figures/             the seven figures in this README
  pictures/            reconstructions at every evaluation step
  tables.md            every table, generated
  summary.json         every measurement, machine-readable
  results.sqlite       the same, queryable
  models/              the trained photo model
docs/
  BLOG.md              the story of this project as a blog post
  METHODS.md           exact definitions
  EXPERIMENT_LOG.md    what was tried, in order
  REPRODUCING.md       timings, determinism, how to extend
```

---

## 9. The library

**Encode points.**

```python
import torch
from ingp.encoding import EncodingConfig, HashEncoding

enc = HashEncoding(2, EncodingConfig(levels=12, log2_table=15, base_res=8, max_res=512))
enc(torch.rand(1000, 2)).shape        # [1000, 24]: 12 levels x 2 features
enc.level_stats()[-1]                 # finest level: 263,169 vertices in 32,768 rows
```

**Fit a photo.**

```python
from ingp.tasks import TaskConfig
from ingp.train import RunConfig, TrainConfig, fit

result = fit(RunConfig("demo", TaskConfig("image", "flower"), train=TrainConfig(steps=200)))
result["history"]                     # step, seconds and PSNR at each evaluation point
```

**Fit a radiance field and render a new view.**

```python
from ingp.encoding import EncodingConfig
from ingp.render import render_image
from ingp.tasks import radiance_from
from ingp.train import load

cfg = RunConfig("scene", TaskConfig("nerf"), EncodingConfig(levels=8, base_res=4, max_res=128),
                train=TrainConfig(steps=200, batch=1024))
fit(cfg, "runs/scene")
field, _ = load("runs/scene")
image = render_image(radiance_from(field), azimuth=70.0, elevation=30.0, size=96)
```

**Export to the C kernel.**

```python
from ingp.export import build_kernel, export_field, run_kernel
from ingp.train import load

field, _ = load("results/models/china-hash")
export_field(field, "model.bin")
image, stats = run_kernel(build_kernel("build"), "model.bin", 1920, 1281, threads=2)
```

**Design decisions:**

- *Dense where possible, hashed where necessary*, decided per level, as in the paper. A test checks that dense levels never collide and hashed levels follow the published formula.
- *Time is measured, not assumed.* Every evaluation point records training seconds, so methods can be compared at equal time as well as equal steps. Several conclusions here differ between the two.
- *The C kernel is tested against PyTorch* over hashed and dense levels, both lookup modes and several MLP depths, and the two MLP loop forms are tested against each other.
- *Analytic ground truth for 3-D.* The scene is a formula, so there is no dataset to download and no ambiguity about the right answer.
- *Experiments write to a store; figures only read from it.*

---

## 10. Viewer

A single page with one slider of training time. For each method it shows the best picture that method had produced by that moment, next to the original, and outlines whichever is ahead. It makes the crossover in §4.1 visible: frequency encoding leads for the first second or two, then the hash encoding passes it and keeps going.

```bash
make viewer        # builds, copies the pictures, serves on http://localhost:8000
```

Written in TypeScript with no runtime dependencies; its pure functions are tested under Node.

---

## 11. Testing

```bash
make test           # 51 Python tests, under a minute
make viewer-test    # 6 TypeScript tests
make lint           # pyflakes
```

What the tests pin down:

- **Encoding**: resolutions grow geometrically between the two ends; dense levels give every vertex its own row; hashed rows match the published formula computed independently; interpolation reproduces a linear function exactly and is continuous across cell boundaries; gradients reach only the four corners of the cell a point lies in, with weights summing to one.
- **Scene and rendering**: the distance function has unit gradient; an empty field renders as background and an opaque one as its colour; a unit path through density ln 2 transmits exactly half; rays that miss the cube return background.
- **Tasks**: a field that returns the true image scores infinite PSNR; the true distance function scores IoU 1; training and test cameras do not overlap.
- **Training**: same seed, same curve; the hash encoding beats raw coordinates at equal steps; a saved run reloads to the same score.
- **Kernel**: C and PyTorch agree within one level of 255 across eight configurations; one and two threads give identical images; truncated and corrupt model files are rejected.
- **Pipeline**: all 66 runs in miniature, all eight experiments, the report.
- **Shipped results**: the committed model reproduces its stored score, and every figure appears in this README.

Continuous integration (`.github/workflows/ci.yml`) runs lint and both suites on every push.

---

## 12. References

- Müller, Evans, Schied, Keller. *Instant Neural Graphics Primitives with a Multiresolution Hash Encoding.* ACM Transactions on Graphics (SIGGRAPH) 2022. [arXiv:2201.05989](https://arxiv.org/abs/2201.05989)
- Mildenhall, Srinivasan, Tancik, Barron, Ramamoorthi, Ng. *NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis.* ECCV 2020. [arXiv:2003.08934](https://arxiv.org/abs/2003.08934)
- Tancik et al. *Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains.* NeurIPS 2020. [arXiv:2006.10739](https://arxiv.org/abs/2006.10739)
- Park, Florence, Straub, Newcombe, Lovegrove. *DeepSDF: Learning Continuous Signed Distance Functions for Shape Representation.* CVPR 2019. [arXiv:1901.05103](https://arxiv.org/abs/1901.05103)
- Teschner, Heidelberger, Müller, Pomeranets, Gross. *Optimized Spatial Hashing for Collision Detection of Deformable Objects.* VMV 2003. (The spatial hash.)

## Licence

MIT. See [LICENSE](LICENSE).
