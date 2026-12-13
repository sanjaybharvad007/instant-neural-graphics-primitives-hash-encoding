# Experiment log

What was tried, in order, including what failed. The README reports the final state; this file reports how it got there.

## 1. First fit

'china' photo, 500 steps, one thread.

| Model | Learning rate | Parameters | Seconds | PSNR |
|---|---:|---:|---:|---:|
| hash | 0.01 | 305,423 | 32 | 30.4 |
| frequency, 2×64 | 0.01 | 7,107 | 7.9 | 18.9 |
| frequency, 2×64 | 0.001 | 7,107 | 7.5 | 18.3 |
| raw coordinates, 2×64 | 0.001 | 4,547 | 5.2 | 16.1 |

The encoding worked at the first attempt. The comparison was unfair in two ways: the hash model had 43 times the parameters, and four times the training time.

## 2. A baseline of comparable size

Added a frequency-encoding model with a 4×256 MLP (209,155 parameters). 300 steps:

| Learning rate | PSNR |
|---:|---:|
| 0.001 | 19.1 |
| 0.003 | 19.8 |
| 0.01 | 9.4 (diverged) |

0.003 was kept. It costs 0.2 s per step, more than three times the hash model, so it was given 600 steps (two minutes) and not 1,000.

To handle the difference in time, every evaluation point records training seconds, and the main table reports what the hash model had reached when each baseline finished.

## 3. 3-D tasks, first look

300 steps on the shape: hash IoU 0.940 in 23 s, frequency 0.947 in 4.5 s. No advantage, and the hash curve was not monotonic (0.91, 0.89, 0.94). This was not expected. It was kept as a result.

200 steps on the radiance field: hash 34.8 dB in 44 s.

## 4. Full study, first pass

Radiance field at 400 steps each: hash 39.6 dB in 86 s, frequency 30.8 dB in 19 s. On its face a 9 dB win. The frequency model had used 22% of the time.

Re-run with the frequency model given 1,800 steps (83 s):

| Step | 400 | 800 | 1,200 | 1,800 |
|---|---:|---:|---:|---:|
| Frequency PSNR | 30.8 | 34.2 | 36.3 | 39.2 |

At equal time the two are 0.4 dB apart, inside the hash model's seed range. The registry now gives the frequency model the larger step count and the experiment reports both comparisons.

## 5. Interpolation

Nearest-vertex lookup was included as an ablation expecting a large loss. It lost 1.3 dB and ran 2.9 times faster. Explanation in README §4.3: the finest grid is close to the pixel grid and the task only samples pixel centres. Not a general result.

## 6. C kernel

Version 1, MLP as output-by-output dot products:

| Engine | Mpix/s at 1280×854 |
|---|---:|
| PyTorch, 1 thread | 0.46 |
| C, 1 thread | 0.59 |
| C, 2 threads | 1.18 |

Per pixel the kernel does 12 levels × 4 lookups and an MLP of about 5,800 multiply-adds. The MLP dominates, and its inner loop is an ordered scalar reduction the compiler will not vectorise.

Version 2, loops interchanged with transposed weights and a skip for zero inputs: 1.91 Mpix/s on one thread, 3.81 on two.

The first before/after measurement was unfair to the old loop: once the weights were stored transposed, the old loop read them with a stride and fell to 0.43. It was given its own row-major copy, which restores 0.59. Both forms are compiled from the same file and tested against each other.

Not tried: `-ffast-math`, explicit SIMD intrinsics, batching pixels through the MLP, or parallelising over levels.

## 7. Presentation

- The reconstruction figure's "close-up" titles ran into the row above; replaced by a single row label.
- The progress strip's title overlapped the panel captions; given its own margin.

## Not done

- Any GPU measurement.
- Larger images, where the hash encoding's advantage should grow.
- A detailed 3-D scene, where it should stop tying.
- Occupancy-grid ray skipping.
- A proper learning-rate search per model.
- More seeds for the radiance field.
