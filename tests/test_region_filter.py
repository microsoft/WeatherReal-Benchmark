"""Regression tests for named station subsets in the evaluation driver."""
import tempfile
import unittest
from pathlib import Path

import xarray as xr

from evaluate import filter_by_region
from evaluation.utils import ForecastData, get_metric_multiple_stations


class RegionFilterTest(unittest.TestCase):
    def setUp(self):
        self.merged = ForecastData(info=None, merge_data=xr.Dataset(
            {"delta": ("station", [2., 6., 3.])}, coords={"station": ["A", "B", "C"]}
        ))

    def test_station_list_is_a_filter_not_a_reindex(self):
        subset = filter_by_region(self.merged, "named", ["C", "unknown", "A", "C"])
        self.assertEqual(subset.merge_data.station.values.tolist(), ["A", "C"])
        self.assertEqual(subset.merge_data.delta.values.tolist(), [2., 3.])

    def test_empty_selection_keeps_station_axis(self):
        subset = filter_by_region(self.merged, "named", ["unknown"])
        self.assertEqual(subset.merge_data.sizes["station"], 0)

    def test_all_does_not_filter(self):
        self.assertIs(filter_by_region(self.merged, "all", []), self.merged)


    def test_region_csv_preserves_leading_zero_in_station_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "London.csv"
            path.write_text("Station\n03772099999\n", encoding="utf-8")
            regions = get_metric_multiple_stations(str(path))
        self.assertEqual(regions["London"], ["03772099999"])
