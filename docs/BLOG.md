# I rebuilt NVIDIA's hash encoding on a laptop CPU. Here is where it wins and where it doesn't.

*A draft blog post. Every number and picture comes from this repository; paths are relative to the repo root so the images work if you publish from here. Edit the voice to your own before posting.*

---

In 2022 a team at NVIDIA published a paper with a demo that looked like a magic trick: a neural network learning a 3-D scene from photographs in about five seconds. Two years earlier the same task took a day. The paper is *Instant Neural Graphics Primitives with a Multiresolution Hash Encoding* by Müller, Evans, Schied and Keller, and the trick turned out to be one idea about what to feed the network.

I wanted to understand that idea well enough to build it without their code, and to find its limits. So I wrote the encoding from scratch, fitted photos, a 3-D shape and a small radiance field with it, measured it against the method it replaced, and wrote a small C program to run the result. I had two CPU cores and no GPU.

The short version: on photos it is as good as advertised. On two of my three tasks, measured in wall-clock time on a CPU, it only tied. And the most satisfying speed-up in the whole project came from swapping two `for` loops.

## The problem: networks are bad at detail

A *neural field* stores something as a function. For a photo, the function takes a pixel position `(x, y)` and returns a colour. Train a small network on one image and the network *is* the image.

The naive version does not work. Here is a small network trained on raw coordinates, next to two better attempts and the method this post is about:

![One photo, four methods](../results/figures/fig1_reconstructions.png)

Raw coordinates produce a smear. Networks learn smooth functions first and get to fine detail extremely slowly.

The standard fix, used in the original NeRF, was *positional encoding*: feed the network sines and cosines of the coordinate at many frequencies. That is the second and third panel. You can see the building now. You can also see the weave-like artefacts and the missing roof tiles, even when I make the network 30 times bigger and train it for two minutes.

The fourth panel is the hash encoding after one minute.

## The idea: stop making the network remember

With positional encoding, everything the model knows about the image is in the network's weights, and every weight affects every pixel. Learning the top-left corner jostles the bottom-right.

The hash encoding moves the memory out of the network and into tables:

1. Lay a grid over the image and store a small trainable vector (two numbers) at every grid corner.
2. To look up a point, find which cell it is in and blend the four corner vectors.
3. Do that at 12 grids of increasing resolution, from 8 cells across to 512, and concatenate.
4. Feed those 24 numbers to a tiny network.

A training sample now only touches the few table entries around it. The network's job shrinks from "memorise a photo" to "turn 24 local numbers into a colour".

The catch is memory. A 512×512 grid has a quarter of a million corners, and in 3-D the fine grids have millions. So each level is capped at a fixed number of rows. Coarse grids fit. Fine grids do not, and a corner's row is picked by a hash of its coordinates:

```python
row = (x * 1) ^ (y * 2654435761) ^ (z * 805459861)   # then modulo the table size
```

Different corners will land on the same row and share its numbers. Nothing detects this. Nothing fixes it. The claim is that it mostly does not matter, because the corners that collide are rarely both important, and the network can use the other eleven levels to tell them apart.

That last claim was the one I most wanted to test.

## Result 1: on photos, it is not close

![Quality against training time](../results/figures/fig2_training_curves.png)

On the temple photo, after one minute of training on one CPU thread:

| Method | Parameters | Training time | Quality (PSNR) |
|---|---:|---:|---:|
| Raw coordinates | 4,547 | 10 s | 17.4 dB |
| Positional encoding | 7,107 | 14 s | 19.7 dB |
| Positional encoding, large network | 209,155 | 119 s | 21.1 dB |
| Hash encoding | 305,423 | 59 s | **32.6 dB** |

PSNR is logarithmic: 10 dB is a tenfold reduction in squared error. The hash encoding is more than ten times more accurate than a positional-encoding network of similar size, in half the time. It reaches 20 dB in 2.9 seconds; the large baseline needs 91.

I care about that third row. It is easy to make a new method look good by comparing it with something tiny. Giving the old method a comparable parameter budget closed 1.4 dB of a 13 dB gap.

Here is the hash model learning, in close-up:

![Training progress](../results/figures/fig7_progress.png)

## Result 2: collisions really are fine

To test the collision claim I shrank the tables until almost everything collided.

![Table size sweep](../results/figures/fig3_table_size.png)

| Rows per level | Corners sharing each row (finest level) | Quality |
|---:|---:|---:|
| 1,024 | 257 | 22.1 dB |
| 4,096 | 64 | 25.0 dB |
| 16,384 | 16 | 29.6 dB |
| 32,768 | 8 | 32.6 dB |
| 65,536 | 4 | 34.4 dB |
| 262,144 | 1 | 35.6 dB |

There is no cliff. Quality falls a couple of dB each time the table halves. At the extreme, 257 grid corners are fighting over every row and the model has 24,687 parameters in total. It still beats the 209,155-parameter positional-encoding network.

That was the result that convinced me the idea is sound and not a lucky configuration.

## Result 3: where it does not help

This is the part the demo videos do not show, and the part I learned most from.

**A smooth 3-D shape.** I fitted the signed-distance function of a torus, a sphere and a box.

| Method | Parameters | Accuracy (IoU) | Time |
|---|---:|---:|---:|
| Positional encoding | 6,785 | 0.957 | 18 s |
| Hash encoding | 265,961 | 0.958 | 77 s |

Identical quality. Thirty-nine times the parameters. Four times slower.

**A small radiance field.** A NeRF-style model of the same shapes, trained from 24 tiny rendered photographs.

![Radiance field](../results/figures/fig5_nerf.png)

After 400 training steps the hash model was 9 dB ahead, and my first draft of this section said so. Then I noticed the baseline had finished in a fifth of the time. I re-ran it with the same wall-clock budget:

| Method | After 400 steps | After 86 seconds |
|---|---:|---:|
| Positional encoding | 30.8 dB | 39.2 dB |
| Hash encoding | 39.6 dB | 39.6 dB |

A tie.

Two things are going on, and neither is a flaw in the paper.

First, **these are easy problems**. A torus has no fine detail. A small network with a few sine features can represent it directly, and the tables have nothing to add. The hash encoding's benefit is proportional to how much high-frequency content there is to store. A photo of roof tiles has a lot. Three smooth blobs have almost none.

Second, **I am on a CPU**. The encoding was designed for GPUs, where a million table lookups happen in parallel and are nearly free. In PyTorch on one CPU thread, each hash step cost me 4.7 times as much as a positional-encoding step. The paper's speed claims are about a GPU implementation, and I did not test them.

The lesson I took: *per step* and *per second* are different questions, and a benchmark should say which one it is answering.

## Result 4: a 3× speed-up from swapping two loops

To finish, I wrote a small C program that loads a trained photo model and renders it at any resolution. It produces the same image as PyTorch to within one brightness level out of 255.

The first version was disappointing: 1.3 times faster than PyTorch. Almost all the time was in the little network, written the way anyone would write it:

```c
for (o = 0; o < n_out; o++) {        // for each output...
    float s = bias[o];
    for (i = 0; i < n_in; i++)       // ...add up the inputs
        s += w[o][i] * x[i];
    y[o] = s;
}
```

The inner loop is one running sum. Floating-point addition is not associative, so the C standard forbids the compiler from reordering it, which means it cannot use vector instructions (unless you pass `-ffast-math` and accept slightly different answers).

Swap the loops:

```c
memcpy(y, bias, n_out * sizeof(float));
for (i = 0; i < n_in; i++) {         // for each input...
    if (x[i] == 0) continue;         // (ReLU made it zero: skip)
    for (o = 0; o < n_out; o++)      // ...add it to every output
        y[o] += w_t[i][o] * x[i];
}
```

Now every output has its own accumulator. The inner loop's iterations are independent, and the compiler vectorises it without being asked.

![Inference throughput](../results/figures/fig6_kernel.png)

| Engine | Megapixels per second |
|---|---:|
| PyTorch, 1 thread | 0.46 |
| C, first version, 1 thread | 0.59 |
| C, loops swapped, 1 thread | 1.91 |
| C, loops swapped, 2 threads | 3.81 |

Same compiler, same flags, same arithmetic. 3.2 times faster from changing which loop is on the inside.

It is a tiny version of something that is true across performance engineering: the fastest code is usually the code whose structure lets the hardware do many independent things at once.

## What I would tell someone starting this

- **Build the baseline at a fair size.** My first comparison was against a network 40 times smaller.
- **Measure time, not only steps.** Half my conclusions changed when I did.
- **Test on something easy too.** The shape experiment is the least impressive result here and the most informative.
- **Check your fast code against your slow code.** The C kernel has tests that compare it with PyTorch across eight configurations. They caught nothing in the end, and I would not have trusted the numbers without them.

## What this does not show

I used a CPU, small images and a toy 3-D scene. The paper's results are on gigapixel images and real scenes on a GPU, with extra machinery I did not build (it skips empty space, and it has hand-written CUDA). My ties on the 3-D tasks say that the hash encoding is not free and not always needed. They do not say the paper is wrong about anything.

## Try it

```bash
git clone https://github.com/sanjaybharvad007/instant-neural-graphics-primitives-hash-encoding
cd instant-neural-graphics-primitives-hash-encoding
pip install -r requirements.txt

# render the shipped model at 1920 pixels wide with the C kernel
python scripts/render.py --width 1920 --engine c --threads 2

# reproduce everything (about 35 minutes on two cores)
python -m ingp all
```

The README has every table, the methods are written out in `docs/METHODS.md`, and `docs/EXPERIMENT_LOG.md` lists what I got wrong along the way.

## References

- Müller, Evans, Schied, Keller. *Instant Neural Graphics Primitives with a Multiresolution Hash Encoding.* SIGGRAPH 2022. https://arxiv.org/abs/2201.05989
- Mildenhall et al. *NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis.* ECCV 2020. https://arxiv.org/abs/2003.08934
- Tancik et al. *Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains.* NeurIPS 2020. https://arxiv.org/abs/2006.10739
