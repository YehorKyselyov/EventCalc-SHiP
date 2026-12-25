"""Run from repo root with PYTHONPATH=. and a new output folder."""

import json, sys, hashlib, resource
from pathlib import Path
import numpy as np
from examples.sensitivity_source import batches
from eventcalc.scan_sensitivity import run
from funcs.initLLP import LLP

out = Path(sys.argv[1]).resolve()
out.mkdir()
card = json.loads(Path("cards/sensitivity_example.json").read_text())


def measure(name, spec):
    arrays, meta = run(spec)
    np.savez(out / (name + ".npz"), **arrays)
    meta["peak_bytes_mac"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(
        name,
        meta["seconds"],
        meta["peak_bytes_mac"],
        arrays["events"].max(),
        flush=True,
    )
    (out / (name + ".json")).write_text(json.dumps(meta, indent=2))


measure("provider", card)
measure("warm", card)
measure("exact", dict(card, response_nodes=None))
files = []
for i in range(2):
    stream = list(batches(replica=i))
    data = {
        k: np.concatenate([getattr(b, k) for b in stream])
        for k in ("mother", "daughters", "visible", "weights", "charges")
    }
    f = out / f"r{i}.npz"
    np.savez(f, **data, mass=1.0, frame="rest")
    files.append(str(f))
measure("npz", dict(card, source=dict(kind="npz", replicas=files, chunk_size=511)))
root = Path("Distributions/HNL").resolve()
model = LLP(
    mass=None,
    particle_selection={"LLP_name": "HNL", "particle_path": str(root)},
    mixing_pattern=np.array([0.3, 0.4, 0.3]),
    defer_production_tables=True,
)
np.savez(out / "hnl.npz", br=model.get_Br(1.0), ctau=model.get_ctau(1.0))
(out / "inputs.json").write_text(
    json.dumps(
        {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [*root.glob("HNL*"), Path("cards/sensitivity_example.json")]
            if p.is_file()
        },
        indent=2,
    )
)
decay = out / "dp.json"
decay.write_text(
    json.dumps(
        dict(
            model="Dark-photons",
            events=256,
            masses=[0.3],
            c_taus=[1.0],
            decay_channels=["e-pair"],
            exhad="off",
            seed=17,
        )
    )
)
measure(
    "runtime",
    dict(
        card,
        mass_GeV=0.3,
        source=dict(
            kind="runtime", card=str(decay), events=256, chunk_size=128, seed=17
        ),
    ),
)
