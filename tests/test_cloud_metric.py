"""Regression tests for the default cloud-cover error metric."""
import unittest
from pathlib import Path

import xarray as xr
import yaml

from evaluation.metric_catalog import get_metric_func


class CloudCoverMetricTest(unittest.TestCase):
    def test_error_5_counts_only_errors_above_five_oktas(self):
        config = Path(__file__).resolve().parents[1] / "metric_config.yml"
        settings = yaml.safe_load(config.read_text(encoding="utf-8"))["cloud"]["metrics"]
        metric = get_metric_func(settings["ERROR_5"])
        delta = xr.DataArray([[0, -4, 5, -6, float("nan")]], dims=("lead_time", "station"))
        result = metric(xr.Dataset({"delta": delta}).chunk(), "lead_time").compute()
        self.assertEqual(result.dims, ("lead_time",))
        self.assertEqual(result.item(), 1 / 4)
