"""Write a trained 2-D hash field to the binary format read by kernel/hashgrid.c, and drive that kernel.

File layout (little-endian, 32-bit):
    magic "INGP", dim, levels, features, table_size, n_layers, interpolate
    per level:  resolution, rows, dense, then rows * features floats
    per layer:  in, out, then out * in floats (row-major), then out floats of bias
"""
from __future__ import annotations

import re
import shutil
import struct
import subprocess
from pathlib import Path

import torch

from ingp.encoding import HashEncoding
from ingp.field import Field

MAGIC = 0x50474E49
KERNEL_SOURCE = Path(__file__).resolve().parents[1] / "kernel" / "hashgrid.c"


def export_field(field: Field, path: Path | str) -> int:
    """Write the field; returns the number of bytes written."""
    enc = field.encoding
    if not isinstance(enc, HashEncoding) or enc.dim != 2:
        raise ValueError("only 2-D hash-encoded fields can be exported")
    linears = [m for m in field.mlp if isinstance(m, torch.nn.Linear)]
    blob = struct.pack("<I6i", MAGIC, 2, enc.cfg.levels, enc.cfg.features, enc.table_size, len(linears), int(enc.cfg.interpolate))
    for res, rows, dense, table in zip(enc.resolutions, enc.rows, enc.dense, enc.tables):
        blob += struct.pack("<3i", res, rows, int(dense)) + table.detach().float().numpy().tobytes()
    for layer in linears:
        blob += struct.pack("<2i", layer.in_features, layer.out_features)
        blob += layer.weight.detach().float().numpy().tobytes() + layer.bias.detach().float().numpy().tobytes()
    Path(path).write_bytes(blob)
    return len(blob)


def compiler() -> str | None:
    return shutil.which("gcc") or shutil.which("cc")


def build_kernel(out_dir: Path | str, openmp: bool = True, textbook_mlp: bool = False) -> Path:
    """Compile the kernel into ``out_dir`` and return the binary's path.

    ``textbook_mlp`` selects the straightforward MLP loop instead of the vectorisable one, for benchmarking.
    """
    cc = compiler()
    if cc is None:
        raise RuntimeError("no C compiler found")
    binary = Path(out_dir) / ("hashgrid_textbook" if textbook_mlp else "hashgrid")
    binary.parent.mkdir(parents=True, exist_ok=True)
    flags = ["-O3", "-march=native"] + (["-fopenmp"] if openmp else []) + (["-DTEXTBOOK_MLP"] if textbook_mlp else [])
    subprocess.run([cc, *flags, "-o", str(binary), str(KERNEL_SOURCE), "-lm"], check=True, capture_output=True)
    return binary


def run_kernel(binary: Path, model: Path, width: int, height: int, threads: int = 1, repeats: int = 1,
               out: Path | None = None) -> tuple[torch.Tensor, dict]:
    """Render with the C kernel. Returns the image ``[H, W, 3]`` uint8 and its timing line as a dict."""
    out = out or Path(model).with_suffix(".ppm")
    done = subprocess.run([str(binary), str(model), str(out), str(width), str(height), str(repeats)], check=True,
                          capture_output=True, text=True, env={"OMP_NUM_THREADS": str(threads)})
    stats = {k: float(v) for k, v in re.findall(r"(\w+)=([\d.]+)", done.stdout)}
    return read_ppm(out), stats


def read_ppm(path: Path | str) -> torch.Tensor:
    data = Path(path).read_bytes()
    header = re.match(rb"P6\s+(\d+)\s+(\d+)\s+255\s", data)
    if header is None:
        raise ValueError("not a binary PPM")
    width, height = int(header.group(1)), int(header.group(2))
    return torch.frombuffer(bytearray(data[header.end():]), dtype=torch.uint8).reshape(height, width, 3)


@torch.no_grad()
def torch_render(field: Field, width: int, height: int, chunk: int = 65536) -> torch.Tensor:
    """The same image from the PyTorch field, for comparison with the kernel."""
    ys, xs = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    coords = torch.stack([(xs + 0.5) / width, (ys + 0.5) / height], dim=-1).reshape(-1, 2)
    out = torch.cat([field(coords[i: i + chunk]) for i in range(0, len(coords), chunk)])
    return (out.clamp(0, 1) * 255).round().to(torch.uint8).reshape(height, width, 3)
