"""One look for every figure: fixed colours per entity, thin marks, quiet axes."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
REFERENCE = "#9a9a9a"            # non-learned baselines and reference lines

# colour follows the entity, never its position in a chart
METHOD_COLOUR = {"identity": REFERENCE, "frequency": ORANGE, "frequency_big": YELLOW, "hash": BLUE}
METHOD_LABEL = {"identity": "raw coordinates", "frequency": "frequency encoding", "frequency_big": "frequency encoding, large MLP",
                "hash": "hash encoding"}

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "lines.linewidth": 2, "lines.markersize": 6,
    "legend.frameon": False, "figure.dpi": 130, "savefig.bbox": "tight",
})


def save(fig, out, name: str) -> str:
    fig.savefig(out / name)
    plt.close(fig)
    return name


def band(ax, xs, stats: list[dict], colour: str, label: str, marker: str = "o") -> None:
    """Mean line with a min-max band over seeds. ``stats`` is one summary per x position."""
    ax.fill_between(xs, [s["min"] for s in stats], [s["max"] for s in stats], color=colour, alpha=0.18, linewidth=0)
    ax.plot(xs, [s["mean"] for s in stats], color=colour, marker=marker, label=label, markeredgecolor="white", markeredgewidth=1)
