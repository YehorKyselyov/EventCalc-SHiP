"""Pack per-mass results and render the four independent scans and their mean."""

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import itertools

import matplotlib.pyplot as plt
from contourpy import contour_generator
from matplotlib.ticker import LogLocator

out = Path(__file__).resolve().parent
labels = ["SHiP", "NA62 dump", "BEBC", "CHARM"]
pot = ["6", "1", "2.72", "2.4"]
colors = ["#155dc4", "#8639ac", "#d4600a", "#008777"]
for model, title in [("dp", "Dark photon"), ("idm", "Inelastic dark matter")]:
    path = out / (model + ".npz")
    if len(sys.argv) > 1:
        files = sorted(Path(sys.argv[1]).glob(model + "_*.npz"))
        assert len(files) == {"dp": 92, "idm": 88}[model]
        data = {}
        for f in files:
            with np.load(f) as a:
                for k in a.files:
                    data.setdefault(k, []).append(a[k])
        assert np.all(np.array(data["count"]) == 8192)
        assert np.all(np.array(data["epsilon2"]) == data["epsilon2"][0])
        data["epsilon2"] = data["epsilon2"][0]
        assert np.all(np.array(data["yield_scale"]) == data["yield_scale"][0])
        data["yield_scale"] = data["yield_scale"][0]
        np.savez_compressed(path, **data, experiments=labels)
    a = np.load(path)
    np.testing.assert_allclose(a["yield_scale"], [1, *([(63.55 / 184) ** (1 / 3)] * 3)])
    m, e, y = a["mass"], a["epsilon2"], a["events"]
    assert np.all(np.diff(m) > 0) and y.shape == (len(m), 4, 4, len(e))
    assert np.isfinite(y).all() and np.min(y) >= 0
    dp = model == "dp"
    fig = plt.figure(figsize=(12, 7))
    ax = fig.add_axes([0.09, 0.19, 0.68, 0.65])
    ax.set(
        xscale="log",
        yscale="log",
        xlim=(m[0], m[-1]),
        ylim=(1e-18, 1e-5) if dp else (1e-12, 1e-2),
    )
    ax.set_xlabel(r"Mediator mass  $m_{A'}$  [GeV]", fontsize=13)
    ax.set_ylabel(r"Kinetic mixing  $\varepsilon^2$", fontsize=13)
    ax.yaxis.set_major_locator(LogLocator(numticks=16))
    ax.grid(which="major", color="#dae1e8")
    ax.grid(which="minor", axis="x", color="#eff2f6")
    ax.tick_params(labelsize=11)
    for spine in ax.spines.values():
        spine.set_color("#9aaabd")
    groups = (
        np.split(np.arange(len(m)), np.searchsorted(m, [3.05, 3.64]))
        if dp
        else [np.arange(len(m))]
    )
    if dp:
        for left, right in itertools.pairwise(groups):
            ax.axvspan(m[left[-1]], m[right[0]], color="#e3e7ec")
    for j, color in enumerate(colors):
        for k in range(5):
            z = y[:, j].mean(axis=1) if k == 4 else y[:, j, k]
            for g in groups:
                c = contour_generator(
                    x=np.log10(m[g]),
                    y=np.log10(e),
                    z=np.log10(np.maximum(z[g].T, 1e-100)),
                )
                for line in c.lines(np.log10(-np.log(0.1))):
                    ax.plot(
                        *10**line.T,
                        color=color,
                        lw=2 if k == 4 else 0.8,
                        alpha=1 if k == 4 else 0.22,
                    )
        top = 0.77 - j * 0.116
        fig.text(0.80, top, labels[j], color=color, weight="bold", fontsize=14)
        fig.text(
            0.80,
            top - 0.044,
            r"$" + pot[j] + r"\times 10^{" + ("20" if j == 0 else "18") + "}$ POT",
            fontsize=12,
        )
    fig.text(0.09, 0.925, title, fontsize=22, weight="bold", color="#172d47")
    fig.text(
        0.09,
        0.868,
        r"Projected dilepton sensitivity   /   $A^\prime \to e^+e^-,\,\mu^+\mu^-$"
        if dp
        else r"Projected dilepton sensitivity   /   $\Delta=0.1$,   $\alpha_D=0.1$,   $m_{A\prime}/m_{\chi_1}=3$",
        fontsize=13,
    )
    fig.text(
        0.80,
        0.235,
        "Bold   Mean yield\nFaint  Individual runs",
        fontsize=11,
        linespacing=1.6,
        color="#374b62",
    )
    fig.text(
        0.09,
        0.052,
        "2.303 events   •   W spectral shapes   •   SHiP ×1   •   NA62, BEBC and CHARM ×0.702 (estimated Cu/W yield)",
        fontsize=11,
    )
    fig.text(
        0.09,
        0.015,
        "Grey strips mark omitted resonance windows."
        if dp
        else "Curves reaching the top edge continue beyond the displayed scan range or remain open there.",
        fontsize=10,
        color="#43586d",
    )
    fig.savefig(path.with_suffix(".png"), dpi=185)
    plt.close(fig)
