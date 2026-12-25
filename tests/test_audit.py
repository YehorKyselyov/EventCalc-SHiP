"""Independent numerical and failure-mode checks for the port."""

from pathlib import Path
import json
import unittest
import numpy as np
from scipy.integrate import quad
from eventcalc.sensitivity import (
    DecayBatch,
    PreparedAcceptance,
    Selection,
    threshold_intervals,
)
from eventcalc.scan_sensitivity import run
from eventcalc.experiments.na62 import NA62Response, signal_region
from eventcalc.experiments.bebc import BEBCResponse, BEBCConfig
from eventcalc.experiments.charm import CHARMResponse, CHARMConfig
from eventcalc.experiments.ship import ShipResponse
from eventcalc.production.external import ParentBatch
from eventcalc.decay_runtime import RuntimeDecayAdapter
from funcs.simulation_config import config_from_mapping


def pair(z=0.0, px=0.0, pdg=11):
    # A two-body decay at rest boosted along a known lab ray.
    m = 0.4
    k = np.sqrt(0.2**2 - {11: 0.000511, 13: 0.10566, 211: 0.13957}[pdg] ** 2)
    return DecayBatch(
        np.array([[px, 0.0, 100.0, np.sqrt(10000 + px**2 + m * m)]]),
        np.array([[[0, k, 0, 0.2], [0, -k, 0, 0.2]]]),
        np.ones((1, 2), bool),
        np.array([0.7]),
        m,
        np.array([[0.0, 0.0, z]]),
        "rest",
        np.array([[-1.0, 1.0]]) if pdg != 211 else np.array([[1.0, -1.0]]),
        np.array([[pdg, -pdg]]),
    )


class Audit(unittest.TestCase):
    def test_displaced_na62_origin(self):
        r = NA62Response()
        for z in [105.0, 127.31, 179.99, 181.0]:
            b = pair(z)
            expected = 0.7 * (-np.expm1(-max(0, 180 - z) * 0.004))
            np.testing.assert_allclose(
                r.prepare(b).evaluate([1.0])[0, [0, 3]], expected, atol=1e-14
            )
            self.assertAlmostEqual(
                r.cutflow(b, [1.0])[0][0, 0, 0].sum(), expected, places=13
            )

    def test_no_conflicting_settings(self):
        card = json.loads(Path("cards/sensitivity_example.json").read_text())
        for exp in [
            dict(name="ship", geometry={}),
            dict(name="ship", config={"efficiency": 0.5}),
            dict(name="na62", geometry={}),
        ]:
            with self.assertRaises(ValueError):
                run(
                    dict(
                        card,
                        experiment=exp,
                        **(
                            {"geometry": {}}
                            if "geometry" in exp and exp["name"] == "ship"
                            else {}
                        ),
                    )
                )

    def test_external_chunking_and_channel_order(self):
        cfg = config_from_mapping(
            dict(
                model="Dark-photons",
                events=256,
                masses=[0.3],
                c_taus=[1.0],
                decay_channels=["e-pair", "mu-pair"],
                exhad="off",
            ),
            check_files=False,
        )
        n = 256
        z = np.linspace(20, 150, n)
        p = np.column_stack([z * 0, z * 0, z, np.hypot(z, 0.3)])
        parent = ParentBatch(p, np.zeros((n, 3)), np.linspace(-0.4, 1.0, n), 0.3)

        def sample(size):
            gen = RuntimeDecayAdapter(cfg, mass=0.3, seed=31)
            batches = list(gen.batches(parent.chunks(size)))
            np.testing.assert_array_equal(
                np.concatenate([x.mother for x in batches]), p
            )
            np.testing.assert_allclose(
                np.concatenate([x.weights for x in batches]),
                parent.weights * gen.generator.visible_branching_ratio,
            )
            ids = np.abs(np.concatenate([x.pdg_ids[:, 0] for x in batches]))
            self.assertGreater(np.count_nonzero(np.diff(ids)), 20)
            return np.concatenate([x.daughters for x in batches])

        np.testing.assert_array_equal(sample(256), sample(27))

    def test_volume_quadrature_and_efficiency(self):
        for r, lo, hi, px in [
            (ShipResponse(), 32, 82, 0),
            (BEBCResponse(BEBCConfig(efficiency=0.35)), 404, 405.85, 0),
            (CHARMResponse(CHARMConfig(efficiency=0.35)), 480, 515, 1),
        ]:
            for pdg in (11, 13):
                b = pair(px=px, pdg=pdg)
                values = r.prepare(b).evaluate([1.0])[0]
                expected = 0.7 * quad(lambda z: 0.004 * np.exp(-z * 0.004), lo, hi)[0]
                self.assertAlmostEqual(values[0], expected, places=13)
                if px or lo == 404:
                    self.assertAlmostEqual(values[-1], expected * 0.35, places=13)
                    self.assertAlmostEqual(
                        values[2 if pdg == 11 else 3], expected * 0.35, places=13
                    )

    def test_boundaries_and_extreme_lifetimes(self):
        self.assertFalse(signal_region(23, 0.03, channel="ee"))
        self.assertTrue(signal_region(23, 0.02999, channel="ee"))
        self.assertFalse(signal_region(40, 0.01, channel="mumu"))
        self.assertTrue(signal_region(39.99, 0.01999, channel="mumu"))
        a = PreparedAcceptance(
            [0, 3], [1, 4], [1, -0.5], [0, 0], (Selection("a"),), event_index=[0, 1]
        )
        for t in (1e-8, 0.1, 10, 1e8):
            expected = -np.expm1(-1 / t) * (1 - 0.5 * np.exp(-3 / t))
            self.assertAlmostEqual(a.evaluate([t])[0, 0], expected, places=14)
        self.assertEqual(
            len(threshold_intervals([1, 2, 3, 4, 5], [0, 3, 0, 3, 0], 2)), 2
        )

    def test_hnl_rejects_modified_input(self):
        import tempfile, shutil
        from funcs.HNLmerging import load_data
        from funcs.hnl_source_validation import HNLSourceValidationError

        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for name in ["HNL-decay.json", "HNLdecayWidth.dat", "HNL-source.json"]:
                paths.append(shutil.copy(Path("Distributions/HNL") / name, tmp))
            with open(paths[1], "ab") as output:
                output.write(b"\n")
            with self.assertRaises(HNLSourceValidationError):
                load_data(paths[:2], decay_only=True)
            with self.assertRaises(HNLSourceValidationError):
                load_data(paths[:2] + ["unused"] * 6)

    def test_duplicate_content_even_if_repacked(self):
        from examples.external_inputs import create
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "samples"
            create(root, events=32)
            card = json.loads((root / "ship_parents_scan.json").read_text())
            with np.load(root / "ship_parents_0.npz") as data:
                np.savez_compressed(root / "ship_parents_1.npz", **data)
            with self.assertRaisesRegex(ValueError, "distinct independently"):
                run(card, base=root)

    def test_na62_invalid_inputs(self):
        from eventcalc.experiments.na62 import evaluate_cutflow

        b = pair()
        for groups, t in [
            ([6], [1]),
            ([-1], [1]),
            ([], [1]),
            ([1], [0]),
            ([1], [float("nan")]),
        ]:
            with self.assertRaises(ValueError):
                evaluate_cutflow(b, b.pdg_ids, groups, t)

    def test_mass_and_exposure_metadata(self):
        from tempfile import TemporaryDirectory
        from examples.external_inputs import create

        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "samples"
            create(root, events=48)
            card = json.loads((root / "bebc_spectrum_scan.json").read_text())
            orig, _ = run(card, base=root)
            card["experiment"]["config"] = {"efficiency": 0.4}
            new, meta = run(card, base=root)
            self.assertEqual(meta["reconstruction_efficiency"], 0.4)
            np.testing.assert_allclose(new["events"][:, 0], orig["events"][:, 0])
            np.testing.assert_allclose(
                new["events"][:, 1:], orig["events"][:, 1:] * 0.4
            )
            with self.assertRaises(ValueError):
                run(dict(card, mass_GeV=0.31), base=root)
