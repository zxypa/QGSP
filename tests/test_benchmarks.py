"""Offline tests for the benchmark timeline, masking and scoring."""

import hashlib
import io
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import numpy as np

from benchmarks.rescp import SCENARIOS, _read, _split
from benchmarks.run import evaluate


class TestBenchmarks(unittest.TestCase):
    def test_transient_download_error_and_checksum(self):
        payload = b"synthetic cache"
        spec = dict(directory="sample", sha256={"input": hashlib.sha256(payload).hexdigest()})
        busy = HTTPError("https://example.org", 503, "Service unavailable", None, None)
        responses = [busy, io.BytesIO(payload), io.BytesIO(b"wrong file")]
        with patch("benchmarks.rescp.urlopen", side_effect=responses), patch("benchmarks.rescp.sleep"):
            self.assertEqual(_read(spec, "input", None).read(), payload)
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                _read(spec, "input", None)

    def test_scenario_windows(self):
        self.assertEqual(len(SCENARIOS), 12)
        for name, spec in SCENARIOS.items():
            with self.subTest(name=name):
                self.assertLess(spec["history"], spec["warm"])
                self.assertLessEqual(spec["warm"] + 200, spec["test_start"])
                self.assertLessEqual(spec["test_steps"], spec["test_stop"] - spec["test_start"])
                self.assertTrue(all(k > spec["history"] for k in spec["extra_lags"]))
        self.assertEqual(SCENARIOS["E07"]["history"], 96)
        self.assertEqual(SCENARIOS["E07"]["extra_lags"], [112, 119])

    def test_split_preserves_calendar_gaps(self):
        positions = np.array([10, 11, 12, 13, 14, 15, 16, 18, 19, 20])
        indices = dict(valid_input_indices=positions, valid_target_indices=positions,
                       calib_indices=np.arange(10, 14), test_indices=np.arange(14, 20))
        spec = dict(offset=11, delay=1, test_start=3, test_stop=8, test_steps=3)
        local, score = _split(indices, spec)
        np.testing.assert_array_equal(local, positions - 11)
        np.testing.assert_array_equal(np.flatnonzero(score), [3, 5, 7])

    def test_feedback_and_pair_weighted_metrics(self):
        # Two test steps with three valid pairs. Only the last observation misses.
        errors = np.zeros((206, 2))
        errors[-1] = [3.0, 50.0]
        valid = np.ones_like(errors, dtype=bool)
        valid[-1, 1] = False
        score = np.arange(len(errors)) >= 204
        spec = dict(history=1, extra_lags=[], warm=2, test_start=204)
        with patch("benchmarks.run.QGSP") as estimator:
            model = estimator.return_value
            model.target_alpha = 0.1
            model.predict.return_value = (-np.ones(2), np.ones(2))
            metrics = evaluate(spec, errors, valid, score)

        np.testing.assert_array_equal(model.extend_history.call_args.args[0], errors[2:4])
        self.assertEqual(model.update.call_count, 202)
        self.assertEqual(metrics["n"], 3)
        self.assertAlmostEqual(metrics["coverage"], 2 / 3)
        self.assertAlmostEqual(metrics["width"], 2.0)
        self.assertAlmostEqual(metrics["winkler"], (6 + 20 * 2) / 3)
