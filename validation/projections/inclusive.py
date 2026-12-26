"""Independent channel strata with common production normalization and lifetime."""

import atexit
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
from eventcalc.experiments.na62 import classify, prepare_hadrons
from eventcalc.production.dark_photon.spectral_widths import spectral_point
from eventcalc.sensitivity import PreparedAcceptance, charges_from_pdg
from exhad.api import Generator
from scan import ORIGIN, SETUPS, YIELD_SCALE, DecayBatch, Density, at_mass, dm
from scipy.spatial.transform import Rotation


@lru_cache(None)
def generator():
    g = Generator("dark-photon", workers=1, chunk_size=2048)
    atexit.register(g.close)
    return g


def library(model, m):
    if model == "dp":
        w = spectral_point(m)
        return np.array([w[3:].sum(), w[2]]) / w.sum(), None
    q, c, g = dm.spectrum(m)
    # Draw only the hadronic part of the transition. Retain absolute BR externally.
    keep = np.array([row.has_hadrons for row in dm.catalog()])
    return np.array([c[-1, keep].sum() / c[-1].sum(), 0]), (q, c * keep, g * keep)


def pool(model, m, kind, seed, dist):
    if model == "idm":
        # Process-local override of the distribution only for this conditional draw.
        with patch.object(dm, "spectrum", return_value=dist):
            v = dm.generate(m, 1024, seed=seed)
            assert not set(v["channel"]) & {"e-pair", "mu-pair"}
            a = v["particles"]
            a[a[:, :, 5] == -999] = 0
    else:
        if kind == 0:
            events = generator().generate(m, 2048, seed=seed)
        else:
            events = generator().generate_rows(m, {"tau-pair": 2048}, seed=seed)[
                "tau-pair"
            ]
        a = np.zeros((len(events), max(map(len, events)), 6))
        for i, ev in enumerate(events):
            a[i, : len(ev)] = ev
    mass = m if model == "dp" else m * 1.1 / 3
    resid = np.abs(a[:, :, :4].sum(1) - [0, 0, 0, mass]).max()
    shell = np.abs(a[:, :, 3] ** 2 - (a[:, :, :3] ** 2).sum(2) - a[:, :, 4] ** 2).max()
    assert np.isfinite(a).all() and resid < 2e-7 and shell < 1e-6, (resid, shell)
    return a, resid, shell


def mothers(model, m, mass, theta, phi, n, rng):
    parts = []
    for cat in ("primary", "cascade"):
        t, e, d, y, _ = at_mass(model, m, cat, 0.1)
        if y <= 0:
            continue
        full = Density(t, e, d, mass)
        try:
            part = Density(t, e, d, mass, theta)
        except ValueError as err:
            if "Empty compact production density" in str(err):
                continue
            raise
        parts.append((part, y * part.integral / full.integral * phi / np.pi))
    if not parts:
        return None, 0
    weights = np.array([w for _, w in parts])
    picks = rng.choice(len(parts), n, p=weights / weights.sum())
    angle = np.empty(n)
    energy = np.empty(n)
    for h, (part, _) in enumerate(parts):
        ix = picks == h
        angle[ix], energy[ix] = part.sample(ix.sum(), rng)
    az = rng.uniform(-phi, phi, n)
    p = np.sqrt(energy**2 - mass**2)
    return np.column_stack(
        (
            p * np.sin(angle) * np.cos(az),
            p * np.sin(angle) * np.sin(az),
            p * np.cos(angle),
            energy,
        )
    ), weights.sum()


def point(f):
    model = f.stem.split("_")[0]
    idx = int(f.stem.split("_")[1])
    target = f.parent.parent / "extras" / f.name
    a = np.load(f)
    scale = np.array([YIELD_SCALE[x[0]] for x in SETUPS])
    np.testing.assert_array_equal(a["yield_scale"], scale)
    m = float(a["mass"])
    mass = m if model == "dp" else m * 1.1 / 3
    br, dist = library(model, m)
    assert abs(br.sum() + a["br"].sum() - 1) < 1e-10
    eps = a["epsilon2"]
    unit = float(a["ctau_unit"])
    extra = np.zeros((2, *a["events"].shape))
    errors = np.zeros(2)
    assert a["events"].shape == (len(SETUPS), 4, len(eps))
    for kind, rate in enumerate(br):
        if rate <= 0:
            continue
        for rep in range(4):
            seed = 512341 + idx * 100 + kind * 10 + rep
            lib, r, s = pool(model, m, kind, seed, dist)
            errors = np.maximum(errors, [r, s])
            for j, (name, pot, response, cols, theta, phi) in enumerate(SETUPS[:2]):
                rng = np.random.default_rng([9413, idx, kind, rep, j])
                n = 16384 if j == 1 else 8192
                mom, y = mothers(model, m, mass, theta, phi, n, rng)
                if y == 0:
                    continue
                entries = lib[rng.integers(len(lib), size=n)]
                ids = entries[:, :, 5].astype(int)
                v = ~np.isin(abs(ids), [0, 12, 14, 16, 18, 4900101])
                q = charges_from_pdg(ids, visible=v)
                d = entries[:, :, :4].copy()
                d[:, :, :3] = np.einsum(
                    "nij,nkj->nki",
                    Rotation.random(n, random_state=rng).as_matrix(),
                    d[:, :, :3],
                )
                origins = np.broadcast_to(ORIGIN if j == 1 else np.zeros(3), (n, 3))
                batch = DecayBatch(
                    mom, d, v, np.full(n, y * rate / n), mass, origins, "rest", q, ids
                )
                if j == 1:
                    prep = prepare_hadrons(batch, ids, classify(ids), nz=128)
                    mask = np.ones(len(prep.selected), dtype=bool)
                else:
                    prep = response().prepare(batch)
                    mask = prep.selected == 1
                acc = PreparedAcceptance(
                    prep.lower[mask],
                    prep.upper[mask],
                    prep.weights[mask],
                    np.zeros(mask.sum(), dtype=int),
                    ("accepted",),
                )
                extra[kind, j, rep] = (
                    acc.evaluate(unit / eps)[:, 0] * pot * eps * YIELD_SCALE[name]
                )
    assert np.isfinite(extra).all() and extra.min() >= 0
    np.savez_compressed(
        target, mass=m, extra=extra, yield_scale=scale, br=br, errors=errors
    )
    print(f.stem, m, br, extra.sum(0).mean(1).max(1)[:2], flush=True)


def safe(f):
    try:
        point(f)
    except Exception:
        print("FAILED", f.name, traceback.format_exc(), flush=True)
        raise


if __name__ == "__main__":
    base = Path(sys.argv[1])
    (base / "extras").mkdir(exist_ok=True)
    jobs = sorted((base / "results").glob("*.npz"), reverse=True)
    assert len(jobs) == 181
    with ProcessPoolExecutor(int(sys.argv[2])) as p:
        list(p.map(safe, jobs))
