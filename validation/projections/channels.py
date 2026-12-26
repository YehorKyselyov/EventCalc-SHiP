"""Channel contribution at the lower crossing of the combined yield."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root = Path(__file__).resolve().parent


def contributions(model, name):
    """Interpolate each channel at the first upward crossing of the mean yield."""
    with np.load(root / f"{model}.npz") as data:
        j = data["experiments"].tolist().index(name)
        mass = data["mass"]
        channels = np.stack(
            [data[k][:, j].mean(axis=1) for k in ("hadronic", "tau", "direct")]
        )
    total = channels.sum(axis=0)
    threshold = -np.log(0.1)
    rows = []
    for m, y, components in zip(mass, total, channels.transpose(1, 0, 2)):
        crossings = np.flatnonzero((y[:-1] < threshold) & (y[1:] >= threshold))
        if not len(crossings):
            continue
        i = crossings[0]
        fraction = np.interp(
            np.log(threshold), np.log(np.maximum(y[i : i + 2], 1e-100)), [0.0, 1.0]
        )
        left, right = np.log(np.maximum(components[:, i : i + 2], 1e-100)).T
        values = np.exp(left + fraction * (right - left))
        values[components.max(axis=1) == 0] = 0
        rows.append([m, *values])
    return np.array(rows).T


fig, axes = plt.subplots(1, 3, figsize=(13, 4.7), sharey=True)
for ax, (model, name, title, lo, hi) in zip(
    axes,
    [
        ("dp", "SHiP", "Dark photon   /   SHiP", 0.24, 5),
        ("dp", "NA62 dump", "Dark photon   /   NA62", 0.24, 1.05),
        ("idm", "SHiP", "Inelastic dark matter   /   SHiP", 8, 22.5),
    ],
):
    mass, *channels = contributions(model, name)
    for l, h in (
        [(0, 3.05), (3.14, 3.64), (3.73, 5.1)]
        if model == "dp" and name == "SHiP"
        else [(0, 40)]
    ):
        keep = (mass >= l) & (mass <= h)
        vals = np.array(channels)[:, keep]
        ax.stackplot(
            mass[keep],
            vals / vals.sum(0),
            colors=["#14786d", "#d58a31", "#d5e4f5"],
            labels=["Hadrons", "Tau pairs", "Direct electron and muon pairs"],
        )
    ax.set(xlim=(lo, hi), ylim=(0, 1), xlabel="Mediator mass [GeV]")
    if name == "SHiP" and model == "dp":
        ax.set_xscale("log")
        ax.set_xticks([0.3, 0.5, 1, 2, 3, 5], labels=["0.3", "0.5", "1", "2", "3", "5"])
        ax.minorticks_off()
    ax.set_title(title, fontsize=12, weight="bold")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", color="white", alpha=0.55)
    for sp in ax.spines.values():
        sp.set_color("#becbda")
fig.subplots_adjust(top=0.76, left=0.057, bottom=0.215, right=0.983, wspace=0.1)
fig.legend(
    *[v[:3] for v in axes[0].get_legend_handles_labels()],
    loc="upper right",
    ncol=3,
    frameon=False,
    bbox_to_anchor=(0.99, 0.97),
)
fig.text(
    0.055,
    0.902,
    "What contributes to the signal?",
    weight="bold",
    fontsize=17,
    color="#132941",
)
fig.text(
    0.055,
    0.049,
    "Share of accepted events at the lower mixing boundary. White gaps mark omitted mass windows. NA62 iDM is dominated by direct pairs.",
    fontsize=10,
)
fig.savefig(root / "channels.png", dpi=180)
