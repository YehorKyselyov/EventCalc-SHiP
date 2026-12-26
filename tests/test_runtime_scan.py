"""Scanner regressions for target-relative runtime production and invisible DM."""

import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from eventcalc.experiments.na62 import NA62Response
from eventcalc.scan_sensitivity import run
from test_audit import pair


class RuntimeScan(unittest.TestCase):
    def setUp(self):
        self.card = json.loads(Path("cards/sensitivity_example.json").read_text())
        self.card.update(
            source=dict(
                kind="runtime", card="cards/inelastic_dm.json", events=4096, seed=17
            ),
            mass_GeV=3.0,
        )

    def test_invisible_defaults_and_explicit_override(self):
        with patch("eventcalc.sensitivity_runtime.runtime_batches") as batches:
            batches.return_value = [pair()]
            for override in (None, [12, 14, 16]):
                if override is not None:
                    self.card["source"]["invisible_pdgs"] = override
                _, meta = run(self.card)
                expected = override or [12, 14, 16, 18, 4900101]
                self.assertEqual(
                    list(batches.call_args.kwargs["invisible_pdgs"]), expected
                )
                self.assertEqual(meta["invisible_pdgs"], expected)

    def test_record_actual_runtime_seeds(self):
        with patch(
            "eventcalc.sensitivity_runtime.runtime_batches", return_value=[pair()]
        ) as gen:
            _, meta = run(self.card)
            self.assertEqual([c.kwargs["seed"] for c in gen.call_args_list], [17, 18])
            self.assertEqual(meta["replica_seeds"], [17, 18])
            self.assertNotIn("runtime_origin_offset_m", meta)

    def test_na62_point_and_correlated_runtime_origins(self):
        self.card.update(experiment=dict(name="na62"), response_nodes=None)
        offset = np.array([[0.0, -0.022, 23.07]])
        for origin in (None, np.array([[0.001, 0.002, 0.45]])):
            b = replace(pair(px=0.2), origins=origin)
            lab = offset if origin is None else origin + offset
            expected = (
                NA62Response()
                .prepare(replace(b, origins=lab))
                .evaluate(self.card["ctau_m"])
            )
            expected *= (
                self.card["exposure"]
                * np.array(self.card["production_scales"])[:, None]
            )
            self.assertGreater(expected[:, 2].max(), 0)
            with patch(
                "eventcalc.sensitivity_runtime.runtime_batches", return_value=[b]
            ):
                result, meta = run(self.card)
            np.testing.assert_allclose(result["events"], expected, rtol=1e-12)
            self.assertEqual(meta["runtime_origin_offset_m"], offset[0].tolist())
            if origin is not None:
                np.testing.assert_array_equal(origin, [[0.001, 0.002, 0.45]])

    def test_na62_provider_already_in_lab_frame(self):
        self.card.update(experiment=dict(name="na62"), response_nodes=None)
        self.card["source"] = dict(
            kind="provider", callable="examples.sensitivity_source:batches"
        )
        b = pair(z=170)
        with patch("examples.sensitivity_source.batches", return_value=[b]):
            result, meta = run(self.card)
        expected = NA62Response().prepare(b).evaluate(self.card["ctau_m"])
        expected *= (
            self.card["exposure"] * np.array(self.card["production_scales"])[:, None]
        )
        self.assertGreater(expected.max(), 0)
        np.testing.assert_allclose(result["events"], expected, rtol=1e-12)
        self.assertNotIn("runtime_origin_offset_m", meta)

    @unittest.skipUnless(os.getenv("EXHAD_ROOT"), "requires built exHad")
    def test_runtime_idm_invisible_yield(self):
        actual, _ = run(self.card)
        self.card["source"]["invisible_pdgs"] = [12, 14, 16, 18, 4900101]
        expected, _ = run(self.card)
        self.assertGreater(expected["events"][:, 1].max(), 0)
        np.testing.assert_allclose(actual["events"], expected["events"], rtol=1e-12)
        self.card["source"]["invisible_pdgs"] = [12, 14, 16]
        visible, _ = run(self.card)
        self.assertGreater(
            visible["events"][:, 1].max(), expected["events"][:, 1].max()
        )
