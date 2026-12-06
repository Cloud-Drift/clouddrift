"""Chunk processing tests shared by the gdp_sensor and gdp_source adapters.

Both adapters read whitespace-separated GDP files in chunks; these tests build raw rows in the
format of each file type and check the parsing, filtering and metadata handling.
"""

import asyncio
import gzip
import io
import os
import tempfile
import unittest
import warnings
from concurrent.futures import wait
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import xarray as xr

from clouddrift import datasets
from clouddrift.adapters.gdp import gdp_sensor, gdpsource
from tests.adapters.gdp.gdp_position_test import _metadata_df


def _sensor_row(id_, month, day, year, drogue="1.0", sst="20.5"):
    # ID, time (MM, DD.dd, YYYY), drogue, SST, voltage, sensor4, sensor5, sensor6
    return f"{id_} {month} {day} {year} {drogue} {sst} 12.0 0 0 0"


def _source_row(id_, month, day, year, drogue="1.0", sst="20.5", sensor_time=None):
    # ID, position time, lat, lon, sensor time, drogue, SST, voltage, sensors 4-6, quality index.
    # The sensor time is the position time unless given as (month, day, year).
    sen_month, sen_day, sen_year = sensor_time if sensor_time is not None else (month, day, year)
    return (
        f"{id_} {month} {day} {year} 10.5 200.25 {sen_month} {sen_day} {sen_year} "
        f"{drogue} {sst} 12.0 0 0 0 2"
    )


class _ChunkProcessingTests:
    """Mixin run against each adapter, defined by the subclasses."""

    module = gdp_sensor
    make_row = staticmethod(_sensor_row)

    def _chunk(self, *rows: str) -> pd.DataFrame:
        return pd.read_csv(
            io.StringIO("\n".join(rows) + "\n"),
            sep=r"\s+",
            header=None,
            names=self.module._INPUT_COLS,
        )

    def _process(self, chunk, metadata_ids=(1,), use_fill_values=True, md=None):
        md = _metadata_df(list(metadata_ids)) if md is None else md
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.module._process_chunk(chunk, 0, len(chunk), md, use_fill_values)
        return result, [str(x.message) for x in w]

    def _kept(self, result, id_=1):
        return list(result[id_]["obs_index"].values)

    def test_valid_rows(self):
        chunk = self._chunk(self.make_row(1, 3, 7.5, 1988), self.make_row(1, 3, 7.75, 1988))
        result, _ = self._process(chunk)
        self.assertEqual(self._kept(result), [0, 1])
        ds = result[1]
        np.testing.assert_allclose(ds["sst"].values, [20.5, 20.5])
        self.assertEqual(ds["sst"].dtype, np.float32)
        expected = np.array(["1988-03-07T12:00", "1988-03-07T18:00"], dtype="datetime64[ns]")
        np.testing.assert_array_equal(ds["sensor_datetime"].values, expected)

    def test_missing_metadata_uses_fill_values(self):
        chunk = self._chunk(self.make_row(1, 3, 7.5, 1988), self.make_row(9, 3, 7.5, 1988))
        result, messages = self._process(chunk, use_fill_values=True)
        self.assertEqual(set(result), {1, 9})
        self.assertEqual(result[9]["wmo_number"].values[0], -999)
        message = next(m for m in messages if "not found in the metadata" in m)
        self.assertIn("Using fill values for missing metadata ids: [9]", message)

    def test_missing_metadata_ignored_without_fill_values(self):
        chunk = self._chunk(self.make_row(1, 3, 7.5, 1988), self.make_row(9, 3, 7.5, 1988))
        result, messages = self._process(chunk, use_fill_values=False)
        self.assertEqual(set(result), {1})
        message = next(m for m in messages if "not found in the metadata" in m)
        self.assertIn("Ignoring data observations for missing metadata ids: [9]", message)

    def test_missing_metadata_only_without_fill_values(self):
        result, _ = self._process(
            self._chunk(self.make_row(9, 3, 7.5, 1988)), use_fill_values=False
        )
        self.assertEqual(result, {})

    def test_buoys_type_not_truncated(self):
        md = _metadata_df([1, 2, 3])
        md["buoys_type"] = ["SVP", "SVPB", "SVPBW"]
        chunk = self._chunk(*(self.make_row(i, 3, 7.5, 1988) for i in (1, 2, 3, 4)))
        result, _ = self._process(chunk, md=md)
        types = {id_: str(ds["buoys_type"].values[0]) for id_, ds in result.items()}
        self.assertEqual(types, {1: "SVP", 2: "SVPB", 3: "SVPBW", 4: "N/A"})

    def test_invalid_dates_are_filtered(self):
        chunk = self._chunk(
            self.make_row(1, 3, 7.5, 1988),
            self.make_row(1, 13, 7.5, 1988),  # month 13
            self.make_row(1, 2, 30.5, 1988),  # February 30
            self.make_row(1, 3, 7.5, 3000),  # year in the future
            # Values that pandas would turn into a valid date
            self.make_row(1, -89, 7.5, 1988),  # negative month
            self.make_row(1, 3, 107.5, 1988),  # day 107
            self.make_row(1, 3, 0.5, 1988),  # day 0
        )
        result, messages = self._process(chunk)
        self.assertEqual(self._kept(result), [0])
        self.assertIn("Filters removed 6 rows from chunk", messages)

    def test_truncated_row_only_removes_that_row(self):
        # The truncated row makes pandas read the month column as float (3.0, 3.0, NaN).
        chunk = self._chunk(self.make_row(1, 3, 7.5, 1988), self.make_row(1, 3, 7.75, 1988), "1")
        result, messages = self._process(chunk)
        self.assertEqual(self._kept(result), [0, 1])
        self.assertIn("Filters removed 1 rows from chunk", messages)

    def test_malformed_tokens_only_remove_their_row(self):
        good = self.make_row(1, 3, 7.5, 1988)
        cases = {
            "month": (
                [self.make_row(1, "3.0", 7.6, 1988), self.make_row(1, "3a", 7.7, 1988)],
                [0, 1],
            ),
            "year": (
                [self.make_row(1, 3, 7.6, "1988.0"), self.make_row(1, 3, 7.7, "19x8")],
                [0, 1],
            ),
            "id": ([self.make_row("x1", 3, 7.6, 1988)], [0]),
            "day": ([self.make_row(1, 3, "7.x", 1988)], [0]),
            "drogue": ([self.make_row(1, 3, 7.6, 1988, drogue="1.2.3")], [0]),
            # An unreadable sensor value keeps the row, with NaN for that value.
            "sst": ([self.make_row(1, 3, 7.6, 1988, sst="q")], [0, 1]),
        }
        for name, (rows, kept) in cases.items():
            with self.subTest(column=name):
                result, _ = self._process(self._chunk(good, *rows))
                self.assertEqual(self._kept(result), kept)
        np.testing.assert_array_equal(result[1]["sst"].values, [20.5, np.nan])

    def test_parallel_get_reads_file_in_bounded_chunks(self):
        rows = [
            self.make_row(1, 3, 7.5, 1988),
            self.make_row(1, 3, 7.75, 1988),
            self.make_row(2, 3, 8.0, 1988),
            self.make_row(1, 3, 8.25, 1988),
            self.make_row(2, 3, 8.5, 1988),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            fp = os.path.join(tmp, "buoydata_test.dat.gz")
            with gzip.open(fp, "wt") as f:
                f.write("\n".join(rows) + "\n")
            # One worker, so at most 2 chunks in flight; record the in-flight count at each wait.
            in_flight = []

            def recording_wait(fs, **kwargs):
                in_flight.append(len(fs))
                return wait(fs, **kwargs)

            with (
                warnings.catch_warnings(),
                patch.object(self.module.os, "cpu_count", return_value=2),
                patch.object(self.module, "wait", recording_wait),
            ):
                warnings.simplefilter("ignore")
                drifter_datasets = asyncio.run(
                    self.module._parallel_get([fp], _metadata_df([1, 2]), 1, tmp, True, None)
                )

        # 5 chunks of 1 row: the reader waits for a result each time 2 chunks are in flight.
        self.assertGreaterEqual(len(in_flight), 3)
        self.assertLessEqual(max(in_flight), 2)

        by_id = {int(ds["id"].values[0]): ds for ds in drifter_datasets}
        self.assertEqual(set(by_id), {1, 2})
        np.testing.assert_array_equal(by_id[1]["obs_index"].values, [0, 1, 3])
        np.testing.assert_array_equal(by_id[2]["obs_index"].values, [2, 4])
        np.testing.assert_array_equal(by_id[1]["rowsize"].values, [3])


class gdp_sensor_chunk_tests(_ChunkProcessingTests, unittest.TestCase):
    module = gdp_sensor
    make_row = staticmethod(_sensor_row)


class gdp_source_chunk_tests(_ChunkProcessingTests, unittest.TestCase):
    module = gdpsource
    make_row = staticmethod(_source_row)

    def test_position_values(self):
        result, _ = self._process(self._chunk(self.make_row(1, 3, 7.5, 1988)))
        ds = result[1]
        np.testing.assert_allclose(ds["latitude"].values, [10.5])
        np.testing.assert_allclose(ds["longitude"].values, [200.25])
        np.testing.assert_allclose(ds["quality_index"].values, [2])
        self.assertNotIn("qualityIndex", ds)
        np.testing.assert_array_equal(
            ds["position_datetime"].values, np.array(["1988-03-07T12:00"], dtype="datetime64[ns]")
        )

    def test_position_and_sensor_times_are_parsed_separately(self):
        row = self.make_row(1, 3, 7.5, 1988, sensor_time=(4, 9.25, 1989))
        result, _ = self._process(self._chunk(row))
        ds = result[1]
        np.testing.assert_array_equal(
            ds["position_datetime"].values, np.array(["1988-03-07T12:00"], dtype="datetime64[ns]")
        )
        np.testing.assert_array_equal(
            ds["sensor_datetime"].values, np.array(["1989-04-09T06:00"], dtype="datetime64[ns]")
        )

    def test_invalid_position_or_sensor_date_alone_removes_row(self):
        good = self.make_row(1, 3, 7.5, 1988)
        invalid_dates = {
            "month 13": (13, 7.5, 1988),
            "February 30": (2, 30.5, 1988),
            "negative month": (-89, 7.5, 1988),
            "day 107": (3, 107.5, 1988),
            "future year": (3, 7.5, 3000),
        }
        for name, (month, day, year) in invalid_dates.items():
            for which in ("position", "sensor"):
                with self.subTest(date=name, invalid=which):
                    if which == "position":
                        row = self.make_row(1, month, day, year, sensor_time=(3, 7.6, 1988))
                    else:
                        row = self.make_row(1, 3, 7.6, 1988, sensor_time=(month, day, year))
                    result, messages = self._process(self._chunk(good, row))
                    self.assertEqual(self._kept(result), [0])
                    self.assertIn("Filters removed 1 rows from chunk", messages)


class gdp_datasets_cache_name_tests(unittest.TestCase):
    def test_cache_names_depend_on_fill_values(self):
        for func, name in ((datasets.gdp_source, "gdpsource"), (datasets.gdp_sensor, "gdpsensor")):
            with self.subTest(dataset=name):
                filecache = Mock(return_value=xr.Dataset())
                with patch("clouddrift.datasets._dataset_filecache", filecache):
                    func()
                    func(max=1, use_fill_values=False)
                self.assertEqual(filecache.call_args_list[0].args[0], f"{name}_agg_all.zarr")
                self.assertEqual(
                    filecache.call_args_list[1].args[0], f"{name}_agg_first-1_nofill.zarr"
                )
