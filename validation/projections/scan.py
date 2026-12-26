"""Run with the PR checkout on PYTHONPATH, plus exHad for its iDM spectral model."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from eventcalc.experiments.bebc import BEBCResponse
from eventcalc.experiments.charm import CHARMResponse
from eventcalc.experiments.na62 import ORIGIN, NA62Response
from eventcalc.experiments.ship import ShipResponse
from eventcalc.production.dark_photon.compact import Density, at_mass
from eventcalc.sensitivity import DecayBatch
from exhad import inelastic_dark_matter as dm

# theta and |phi| importance bounds enclose each volume as viewed from the origin.
SETUPS = [
    ("SHiP", 6e20, ShipResponse, (1,), 0.05, np.pi),
    ("NA62", 1e18, NA62Response, (2, 5), 0.013, np.pi),
    ("BEBC", 2.72e18, BEBCResponse, (5,), 0.0055, np.pi),
    ("CHARM", 2.4e18, CHARMResponse, (5,), 0.014, 0.41),
]
# Common approximate Cu/W production transfer. Keep the W spectral shapes.
CU_OVER_W = (63.55 / 184.0) ** 0.29
YIELD_SCALE = {
    "SHiP": 1.0,
    "NA62": CU_OVER_W,
    "BEBC": CU_OVER_W,
    "CHARM": CU_OVER_W,
}
GRIDS = {"dp": np.geomspace(1e-20, 1e-4, 321), "idm": np.geomspace(1e-14, 1e-2, 241)}
MASSES = {
    "dp": np.unique(
        np.r_[
            np.geomspace(0.01, 5.0, 66),
            0.105,
            0.125,
            0.135,
            0.145,
            0.211,
            0.215,
            0.22,
            0.27,
            0.3,
            0.5,
            0.7,
            0.75,
            0.765,
            0.78,
            0.782,
            0.785,
            0.80,
            0.82,
            0.90,
            0.99,
            1.01,
            1.01946,
            1.03,
            1.05,
            3.049,
            3.141,
            3.639,
            3.731,
        ]
    ),
    "idm": np.unique(
        np.r_[
            np.geomspace(0.04, 40.0, 72),
            0.1,
            0.3,
            0.6,
            0.7,
            0.75,
            0.78,
            0.80,
            0.85,
            0.99,
            1.01946,
            1.05,
            5.0,
            6.4,
            10.0,
            20.0,
            30.0,
        ]
    ),
}


def spectrum(model, m):
    if model == "dp":
        from eventcalc.production.dark_photon.spectral_widths import spectral_point

        w = spectral_point(m)
        return dm.HBARC / w.sum(), w[:2] / w.sum(), None
    q, c, _ = dm.spectrum(float(m), ratio=3.0, delta=0.1, alpha_D=0.1)
    total = c[-1].sum()
    cols = [
        next(i for i, r in enumerate(dm.catalog()) if r.label == label)
        for label in ("e-pair", "mu-pair")
    ]
    return dm.HBARC / total, c[-1, cols] / total, (q, c[:, cols])


def decay(m, br, dist, n, rng):
    # Conditional e/mu sampling, including the inclusive BR exactly once in weights.
    channel = rng.choice(2, n, p=br / br.sum())
    ml = np.where(channel == 0, dm.ME, 0.1056583755)
    ids = np.where(channel == 0, 11, 13)
    q = np.full(n, m)
    if dist is not None:
        x, c = dist
        for j in np.unique(channel):
            mask = channel == j
            q[mask] = np.interp(rng.random(mask.sum()) * c[-1, j], c[:, j], x)
        m1 = m / 3
        m2 = 1.1 * m1
    axis = dm.directions(rng, n)
    if dist is not None:
        # Vector current angular distribution for chi' -> chi l+ l-.
        pending = np.arange(n)
        while len(pending):
            weight = dm.angular_weight(
                "lepton", axis[pending, 2], q[pending], m1, m2, ml[pending]
            )
            assert np.all((weight >= 0) & (weight <= 1.500001))
            pending = pending[rng.uniform(0, 1.500001, len(pending)) > weight]
            axis[pending] = dm.directions(rng, len(pending))
    vec = np.sqrt(np.maximum(0, (q / 2) ** 2 - ml**2))[:, None] * axis
    e = np.column_stack((vec, q / 2))
    d = np.stack((e, e * np.array([-1, -1, -1, 1])), axis=1)
    pdg = np.column_stack((ids, -ids))
    if dist is not None:
        energy = (m2 * m2 - m1 * m1 + q * q) / (2 * m2)
        k = np.sqrt(np.maximum(0, energy**2 - q * q))
        direction = dm.directions(rng, n)
        # Boost along z, then orient the entire decay isotropically.
        z = d[:, :, 2].copy()
        d[:, :, 2] = (energy / q)[:, None] * z + k[:, None] / 2
        d[:, :, 3] = energy[:, None] / 2 + (k / q)[:, None] * z
        for i in range(2):
            d[:, i, :3] = dm.rotate_z(d[:, i, :3], direction)
        dark = np.column_stack((-k[:, None] * direction, m2 - energy))
        d = np.concatenate([d, dark[:, None, :]], axis=1)
        pdg = np.column_stack((pdg, np.full(n, 4900101)))
    v = np.abs(pdg) < 20
    return d, pdg, v, np.where(v, -np.sign(pdg), 0.0)


def point(args):
    model, i, count, reps, folder = args
    m = float(MASSES[model][i])
    f = folder / f"{model}_{i:03d}.npz"
    if model == "dp" and (3.05 <= m <= 3.14 or 3.64 <= m <= 3.73):
        return
    mass = m if model == "dp" else m * 1.1 / 3
    unit, br, dist = spectrum(model, m)
    eps = GRIDS[model]
    tables = []
    for cat in ("primary", "cascade"):
        t, e, d, y, _ = at_mass(model, m, cat, 0.1)
        if y > 0:
            tables.append((t, e, d, y / Density(t, e, d, mass).integral))
    results = np.zeros((4, reps, len(eps)))
    for j, (name, pot, response, cols, theta_max, phi_max) in enumerate(SETUPS):
        # The pair needs >20 GeV at NA62. For iDM, its energy fraction
        # cannot exceed 1-(m1/m2)^2. Restrict the integration domain and
        # retain its actual probability instead of renormalizing the flux.
        rare = model == "idm" and name == "NA62"
        floor = max(mass, 115.0 if rare else (20.0 if name == "NA62" else mass))
        n = count * 16 if rare else count
        keep = []
        for t, e, d, norm in tables:
            try:
                part = Density(t, e, d, floor, theta_max)
            except ValueError as err:
                if "Empty compact production density" in str(err):
                    continue
                raise
            keep.append((part, norm * part.integral * phi_max / np.pi))
        if not keep:
            continue
        prob = np.array([item[1] for item in keep])
        for rep in range(reps):
            repeats = 8 if rare and 4.2 < m < 8 else 1
            for k in range(repeats):
                rng = np.random.default_rng(
                    [1010, int(model == "idm"), i, j, rep + k * reps]
                )
                cat = rng.choice(len(keep), n, p=prob / prob.sum())
                theta = np.empty(n)
                energy = np.empty(n)
                for h, (part, _) in enumerate(keep):
                    mask = cat == h
                    theta[mask], energy[mask] = part.sample(mask.sum(), rng)
                phi = rng.uniform(-phi_max, phi_max, n)
                p = np.sqrt(energy**2 - mass**2)
                pt = p * np.sin(theta)
                mom = np.column_stack(
                    (pt * np.cos(phi), pt * np.sin(phi), p * np.cos(theta), energy)
                )
                origins = np.broadcast_to(
                    ORIGIN if name == "NA62" else np.zeros(3), (n, 3)
                )
                d, ids, v, q = decay(m, br, dist, n, rng)
                b = DecayBatch(
                    mom,
                    d,
                    v,
                    np.full(n, prob.sum() * br.sum() / n),
                    mass,
                    origins,
                    "rest",
                    q,
                    ids,
                )
                if name == "NA62":
                    # Preselect with the same necessary p>10 cut before building
                    # the much larger vertex/transport arrays. Weights stay fixed.
                    (parent, lab, visible, w, o), _ = b.arrays()
                    valid = np.all(
                        np.linalg.norm(lab[:, :2, :3], axis=2) > 10.0, axis=1
                    )
                    if not valid.any():
                        continue
                    b = DecayBatch(
                        parent[valid],
                        lab[valid],
                        visible[valid],
                        w[valid],
                        mass,
                        o[valid],
                        "lab",
                        q[valid],
                        ids[valid],
                    )
                prepared = response().prepare(b)
                # Evaluate selected proper-distance intervals with the PR integrator.
                from eventcalc.sensitivity import PreparedAcceptance

                mask = np.isin(prepared.selected, cols)
                sel = PreparedAcceptance(
                    prepared.lower[mask],
                    prepared.upper[mask],
                    prepared.weights[mask],
                    np.zeros(mask.sum(), dtype=int),
                    ("accepted",),
                )
                results[j, rep] += (
                    sel.evaluate(unit / eps)[:, 0]
                    * pot
                    * eps
                    * YIELD_SCALE[name]
                    / repeats
                )
    assert np.isfinite(results).all() and results.min() >= 0
    np.savez_compressed(
        f,
        mass=m,
        events=results,
        epsilon2=eps,
        ctau_unit=unit,
        br=br,
        count=count,
        yield_scale=[YIELD_SCALE[x[0]] for x in SETUPS],
    )
    print(model, i, round(m, 5), results.mean(axis=1).max(axis=1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--count", type=int, default=8192)
    p.add_argument("--replicas", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    jobs = [
        (model, i, a.count, a.replicas, a.output)
        for model in MASSES
        for i in (
            [0, 40, len(MASSES[model]) - 1] if a.smoke else range(len(MASSES[model]))
        )
    ]
    if a.workers == 1:
        for job in jobs:
            point(job)
    else:
        with ProcessPoolExecutor(a.workers) as pool:
            list(pool.map(point, jobs))
