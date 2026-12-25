"""Compare baseline outputs and paired examples. Run from validation checkout."""

from pathlib import Path
import sys, json
import numpy as np

before, after, examples = map(Path, sys.argv[1:])


def compare(a, b):
    with np.load(a) as ref, np.load(b) as candidate:
        assert set(ref.files) == set(candidate.files)
        for k in ref.files:
            np.testing.assert_allclose(candidate[k], ref[k], rtol=1e-12, atol=1e-18)


def read(path):
    return json.loads(path.read_text())


for key in ["provider", "warm", "exact", "npz", "runtime", "hnl"]:
    compare(before / (key + ".npz"), after / (key + ".npz"))
    if key != "hnl":
        a, b = [read(p / (key + ".json")) for p in (before, after)]
        for field in ["geometry", "selections", "threshold_intervals", "units"]:
            assert a[field] == b[field], (key, field)
    print("baseline matched", key)


def hashes(folder):
    return {Path(k).name: v for k, v in read(folder / "inputs.json").items()}


assert hashes(before) == hashes(after)
print("input SHA256", hashes(before))
for name in ["ship", "na62", "bebc", "charm"]:
    a, b = [
        examples / f"{name}_{kind}_scan" / "events.npz"
        for kind in ["spectrum", "parents"]
    ]
    compare(a, b)
    print(name, "peak", np.load(a)["events"].max())


def relative(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


print(
    "interpolation",
    relative(
        np.load(after / "provider.npz")["events"],
        np.load(after / "exact.npz")["events"],
    ),
)
for f in sorted(Path("tests/fixtures/na62").glob("mass_*.npz")):
    with np.load(f) as data:
        print(f.stem, relative(data["expected"][:, 6:], data["expected_256"][:, 6:]))
