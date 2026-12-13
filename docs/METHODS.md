# Methods

Exact definitions of what is built and what is measured, with the module that implements each.

## 1. Encodings (`ingp/encoding.py`)

All encodings take a coordinate `x ∈ [0, 1]^d`, with `d = 2` for images and `d = 3` for shapes and scenes.

**Identity.** `2x − 1`.

**Frequency.** `[2x − 1, sin(2^k π x), cos(2^k π x)]` for `k = 0 … K − 1`, per coordinate. `K = 10` for images, 6 in 3-D. No trainable parameters.

**Multiresolution hash** (Müller et al., 2022). `L` levels. Level `l` is a grid with

```
N_l = ⌊N_min · b^l⌋,     b = exp((ln N_max − ln N_min)/(L − 1))
```

cells per axis and `(N_l + 1)^d` vertices. Each level has a table of `min((N_l + 1)^d, T)` rows of `F` trainable numbers, initialised uniformly in ±10⁻⁴.

- If the level's vertices fit (`(N_l + 1)^d ≤ T`), vertex `v` uses row `Σ_i v_i (N_l + 1)^i`. No two vertices share a row.
- Otherwise vertex `v` uses row `(v_0·1 ⊕ v_1·2654435761 ⊕ v_2·805459861) mod T`, where `⊕` is bitwise exclusive-or. Vertices that map to the same row share its features. Nothing detects or resolves these collisions; the gradients of colliding vertices are simply averaged by the optimiser.

For a point, the level's output is the `d`-linear interpolation of the rows of the `2^d` vertices of the cell containing it. The encoding is the concatenation over levels, `L·F` numbers.

| Setting | Images | 3-D |
|---|---:|---:|
| Levels `L` | 12 | 8 |
| Features per vertex `F` | 2 | 2 |
| Rows per level `T` | 2¹⁵ | 2¹⁵ |
| Coarsest `N_min` | 8 | 4 |
| Finest `N_max` | 512 | 128 |

The paper's defaults are larger (`L = 16`, `T = 2¹⁹`, `N_max` up to 524,288) because it targets gigapixel images and real scenes on a GPU. These are scaled to a 640×427 photo and a CPU.

## 2. Field (`ingp/field.py`)

Encoding, then an MLP with ReLU activations and a linear output. "Small" is 2 hidden layers of 64 units, as in the paper. "Large" is 4 hidden layers of 256, used for one frequency-encoding baseline so that it has a parameter count comparable to the hash model.

## 3. Tasks (`ingp/tasks.py`)

### Photo

A 640×427 RGB photograph (two are used, both shipped with scikit-learn). Input: the pixel centre `((col + ½)/W, (row + ½)/H)`. Output: RGB. Loss: mean squared error over a batch of 16,384 random pixels. Score: PSNR over all 273,280 pixels,

```
PSNR = −10 · log₁₀(mean squared error),   values in [0, 1].
```

The model is evaluated on the pixels it was trained on. This is a compression task, not a generalisation task: the question is how quickly and how compactly a network can store one image.

### Signed-distance shape

An analytic scene of three solids in the unit cube: a torus, a sphere and a rounded box (`ingp/scene.py`). Output: signed distance to the nearest surface, truncated to ±0.1. Loss: mean absolute error on 16,384 points per step, half uniform in the cube and half within about 0.01 of the surface. Scores on a fixed 48³ grid: intersection-over-union of the predicted and true interiors, and mean absolute error within 0.03 of the surface.

### Radiance field

The same three solids as a volume: density `60·σ(−distance/0.012)` per shape, each with a fixed colour, on a white background. Twenty-four training photographs of 48×48 pixels are rendered from cameras circling the scene at two elevations; six held-out views use a third elevation and different azimuths.

The network outputs four numbers per 3-D point: density (through an exponential) and colour (through a sigmoid). It never sees the density or colour directly. It is trained by rendering 1,024 random training rays per step and comparing the resulting pixel colours with the photographs. Score: mean PSNR over the six held-out views.

Colour does not depend on viewing direction, in the scene or in the model. There are no reflections to learn.

## 4. Volume rendering (`ingp/render.py`)

A ray is clipped to the unit cube and sampled at 48 points (one per equal interval, jittered during training). With spacing `δ`:

```
α_i   = 1 − exp(−density_i · δ)
T_i   = Π_{j<i} (1 − α_j)
pixel = Σ_i T_i α_i colour_i + (1 − Σ_i T_i α_i) · white
```

Ground-truth photographs use the analytic scene and 192 samples per ray.

## 5. Training (`ingp/train.py`)

Adam with `β = (0.9, 0.99)` and `ε = 10⁻¹⁵`, as in the paper. The small `ε` matters for hash tables: a row that is rarely touched has a tiny second-moment estimate, and a conventional `ε` of 10⁻⁸ would shrink its updates.

| Model | Learning rate | Steps |
|---|---:|---:|
| Hash, any task | 0.01 | 1,000 (radiance field: 400) |
| Raw coordinates, frequency (small MLP), photos | 0.01 | 1,000 |
| Frequency, large MLP, photos | 0.003 | 600 |
| Frequency, 3-D | 0.003 | 1,000 (radiance field: 400) |

Each learning rate is the better of a small grid tried for that model (see the experiment log). No schedule, no weight decay.

**Timing.** Every run uses one CPU thread. "Seconds" is time spent in forward, backward and optimiser steps; evaluation is excluded. Two runs execute at once on a two-core machine, so times include some contention and are comparable to each other, not to another machine.

## 6. C inference kernel (`kernel/hashgrid.c`, `ingp/export.py`)

A trained 2-D hash field is exported to a flat binary file (header, tables, MLP weights). The kernel evaluates the field at every pixel centre of a requested resolution and writes a PPM. Image rows are distributed over threads with an OpenMP `parallel for`. It is compiled with `gcc -O3 -march=native -fopenmp`.

It uses the same indexing, hash, interpolation order and 32-bit floats as the PyTorch code. Tests compare the two over hashed and dense levels, interpolated and nearest lookup, and MLPs of different depth: outputs must agree to within one of 255 levels, in fewer than 1% of values.

Throughput is megapixels per second, best of three repeats, for PyTorch on one thread and the kernel on one thread and on all cores. The kernel has no hand-written vector code; it relies on the compiler.

The MLP is written in two forms selected at compile time. The default adds each input's contribution to all outputs (`dst[o] += w[o]·x`), which the compiler can vectorise because every output has its own accumulator. `-DTEXTBOOK_MLP` sums over inputs for each output, a single ordered floating-point sum that stays scalar without `-ffast-math`. Both are benchmarked.

## 7. Study design (`ingp/registry.py`)

| Sweep | What varies | Runs |
|---|---|---:|
| encodings | 4 methods × 2 photos | 24 |
| table size | `T` = 2¹⁰, 2¹², 2¹⁴, 2¹⁶, 2¹⁸ (baseline 2¹⁵) | 15 |
| levels | `L` = 2, 4, 8, 16 (baseline 12), same coarsest and finest resolution | 12 |
| interpolation | nearest-vertex lookup | 3 |
| sdf | frequency, hash | 6 |
| nerf | frequency, hash | 6 |
| | | **66** |

Three seeds per setting. The seed sets the initial weights and the sequence of training samples.

## 8. Statistics (`ingp/stats.py`)

Tables report the mean of three seeds with the lowest and highest. No significance tests. For photo fitting the seed range is typically a few hundredths of a dB, far smaller than the differences between methods.
