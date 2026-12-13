# Reproducing and extending

## Timings

Two CPU cores, no GPU, one thread per run, two runs at a time.

| Stage | Command | Time |
|---|---|---:|
| Train 66 runs | `python -m ingp train` | about 35 minutes wall, 60 CPU-minutes |
| Eight experiments | `python -m ingp analyze` | 25 s (almost all of it the kernel benchmark) |
| Report | `python -m ingp report` | about 10 s |
| Python tests | `python -m pytest -q` | under a minute |

Per run: photo with hash encoding about 60 s; small baselines 10–15 s; large frequency baseline 2–2.5 minutes; shape 18–77 s; radiance field about 85 s.

## Disk

`runs/` is about 100 MB (weights for 66 runs and saved reconstructions for the seed-0 photo runs) and is not committed. `results/` is 5 MB and is.

## Determinism

- Initial weights and training samples are seeded; each run uses one thread.
- Quality numbers repeat exactly on one machine and should agree within a few tenths of a dB elsewhere.
- **Timings do not transfer.** They depend on the CPU, on PyTorch's build and on what else is running. Compare ratios. Anything stated "at equal time" depends on the relative cost of a hash step and an MLP step, which on a GPU is very different.
- The kernel benchmark reports the best of three repeats and still varies by 10–20% between invocations on a shared machine.

What should hold on any CPU: the hash encoding more than 10 dB ahead of every baseline on both photos; PSNR rising steadily with table size; no quality difference on the shape; the vectorisable MLP loop several times faster than the textbook one.

`tests/test_shipped_results.py` checks the committed model against the committed numbers and involves no training.

## Adding an encoding

In `ingp/encoding.py`: write a module with `dim`, `out_dim` and `forward(x)` for `x ∈ [0, 1]^d`, add its name to `ENCODINGS`, and return it from `build_encoding`. Fields, tasks and training need no change. To include it in the photo comparison, add an entry to `IMAGE_METHODS` in `ingp/registry.py` and a label and colour in `ingp/report/style.py`.

## Adding a task

In `ingp/tasks.py`: a class with `dim_in`, `dim_out`, `loss(field, batch, generator)`, `predict(field)` and `evaluate(field) -> dict`. Register it in `build_task` and `KINDS`, and add its input and output sizes to the table in `ingp.train.load`.

## Adding a run or a sweep

Add a list to `all_runs` in `ingp/registry.py`, for example more features per vertex:

```python
"features": [hash_variant(f"F{f}", s, features=f) for f in (1, 4, 8) for s in SEEDS],
```

`python -m ingp train --only features` trains it. If you change a run's configuration after training it, the runner stops with an error naming the run; delete its directory under `runs/` to retrain.

## Changing the kernel

`kernel/hashgrid.c` must keep producing the same image as `ingp.export.torch_render`. Run `python -m pytest tests/test_kernel.py` after any change: it compares the two over hashed and dense levels, both lookup modes and several MLP depths, and compares the two MLP loop forms with each other. If you change the file format, change `export_field` in `ingp/export.py` and the layout test with it.
