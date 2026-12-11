import asyncio
import gzip
import io
import os
import tempfile
import unittest
import warnings
from concurrent.futures import wait
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pandas as pd
import xarray as xr

from clouddrift import datasets
from clouddrift.adapters.gdp import gdp_position
from clouddrift.raggedarray import RaggedArray


def _make_drifter_ds(id_: int, obs_indices: list[int], start_date: str, lat_offset: float = 0.0):
    """Build a synthetic per-drifter xr.Dataset matching the structure returned by _parallel_get."""
    n_obs = len(obs_indices)
    return xr.Dataset(
        {
            "rowsize": (["traj"], np.array([n_obs], dtype=np.int64)),
            "wmo_number": (["traj"], np.array([id_ * 10], dtype=np.int64)),
            "program_number": (["traj"], np.array([1], dtype=np.int64)),
            "buoys_type": (["traj"], np.array(["SVPB"])),
            "start_date": (["traj"], np.array([start_date], dtype="datetime64[ns]")),
            "start_lat": (["traj"], np.array([lat_offset], dtype=np.float64)),
            "start_lon": (["traj"], np.array([0.0], dtype=np.float64)),
            "end_date": (["traj"], np.array([start_date], dtype="datetime64[ns]")),
            "end_lat": (["traj"], np.array([lat_offset], dtype=np.float64)),
            "end_lon": (["traj"], np.array([0.0], dtype=np.float64)),
            "drogue_off_date": (["traj"], np.array(["1970-01-01"], dtype="datetime64[ns]")),
            "death_code": (["traj"], np.array([0], dtype=np.int64)),
            "position_datetime": (
                ["obs"],
                np.array(["2020-01-01"] * n_obs, dtype="datetime64[ns]"),
            ),
            "latitude": (["obs"], np.full(n_obs, lat_offset, dtype=np.float32)),
            "longitude": (["obs"], np.full(n_obs, 274.888, dtype=np.float32)),
            "quality_index": (["obs"], np.full(n_obs, 2.0, dtype=np.float32)),
        },
        coords={
            "id": (["traj"], np.array([id_], dtype=np.int64)),
            "obs_index": (["obs"], np.array(obs_indices, dtype=np.int32)),
        },
    )


# Deliberately out of start-date order to check the sorting.
_MOCK_DRIFTER_DATASETS = [
    _make_drifter_ds(1002, [3, 4], "2020-06-01", lat_offset=20.0),
    _make_drifter_ds(1001, [0, 1, 2], "2020-01-01", lat_offset=10.0),
]


def _metadata_df(ids: list[int]) -> pd.DataFrame:
    """GDP directory-file metadata, as returned by get_gdp_metadata, for the given ids."""
    n = len(ids)
    return pd.DataFrame(
        {
            "ID": np.array(ids, dtype=np.int64),
            "WMO_number": np.arange(n, dtype=np.int64),
            "program_number": np.ones(n, dtype=np.int64),
            "buoys_type": ["SVP"] * n,
            "Start_date": pd.to_datetime(["1988-03-07"] * n),
            "Start_lat": np.zeros(n),
            "Start_lon": np.zeros(n),
            "End_date": pd.to_datetime(["1988-04-07"] * n),
            "End_lat": np.zeros(n),
            "End_lon": np.zeros(n),
            "Drogue_off_date": pd.to_datetime(["1988-04-01"] * n),
            "death_code": np.full(n, 3, dtype=np.int64),
        }
    )


def _raw_chunk(rows: list[list]) -> pd.DataFrame:
    """Rows as read by pandas from a p-file: id, month, day.dd, year, lat, lon, quality index."""
    return pd.DataFrame(rows, columns=gdp_position._INPUT_COLS)


class gdp_position_to_raggedarray_tests(unittest.TestCase):
    def _call_to_raggedarray(self, **kwargs):
        with (
            patch("clouddrift.adapters.gdp.gdp_position.download_with_progress"),
            patch("clouddrift.adapters.gdp.gdp_position.get_gdp_metadata"),
            patch(
                "clouddrift.adapters.gdp.gdp_position._parallel_get",
                new=AsyncMock(return_value=_MOCK_DRIFTER_DATASETS),
            ),
        ):
            return gdp_position.to_raggedarray(skip_download=True, **kwargs)

    def test_returns_raggedarray(self):
        self.assertIsInstance(self._call_to_raggedarray(), RaggedArray)

    def test_counts_and_rowsize(self):
        ra = self._call_to_raggedarray()
        self.assertEqual(len(ra.coords["id"]), 2)
        self.assertEqual(len(ra.coords["obs_index"]), 5)
        np.testing.assert_array_equal(ra.metadata["rowsize"], [3, 2])

    def test_sorted_by_start_date(self):
        ra = self._call_to_raggedarray()
        np.testing.assert_array_equal(ra.coords["id"], [1001, 1002])
        np.testing.assert_array_equal(ra.data["latitude"], [10, 10, 10, 20, 20])

    def test_variables_present(self):
        ra = self._call_to_raggedarray()
        for var in gdp_position._DATA_VARS:
            self.assertIn(var, ra.data)
        for var in gdp_position._METADATA_VARS:
            self.assertIn(var, ra.metadata)
        self.assertEqual(
            sorted(gdp_position._DATA_VARS),
            ["latitude", "longitude", "position_datetime", "quality_index"],
        )

    def test_attributes(self):
        ds = self._call_to_raggedarray().to_xarray()
        self.assertEqual(ds.attrs["processing_level"], "edited p-files")
        self.assertEqual(ds["latitude"].attrs["units"], "degrees_north")
        self.assertEqual(ds["longitude"].attrs["units"], "degrees_east")
        self.assertIn("0 to 360", ds["longitude"].attrs["comments"])
        self.assertIn("-180 to 180", ds["longitude"].attrs["comments"])
        self.assertIn("Argos", ds["quality_index"].attrs["comments"])
        # Drifter metadata attributes are shared with the sensor adapter.
        self.assertEqual(ds["death_code"].attrs["long_name"], "Type of death")

    def test_download_list_uses_pfiles(self):
        requests = gdp_position._get_download_list("/tmp/x")
        self.assertEqual(len(requests), 4)
        for src, dst in requests:
            self.assertTrue(src.endswith("_edited_pfiles.dat.gz"))
            self.assertTrue(dst.startswith(os.path.join("/tmp/x", "buoydata_")))


class gdp_position_process_chunk_tests(unittest.TestCase):
    def test_parses_raw_rows(self):
        chunk = _raw_chunk(
            [
                [7702986, 3, 7.854, 1988, -1.378, 274.888, 0.0],
                [7702986, 3, 7.92334, 1988, -1.35, 274.87, 3.0],
            ]
        )
        result = gdp_position._process_chunk(chunk, 10, 12, _metadata_df([7702986]), True)

        ds = result[7702986]
        np.testing.assert_array_equal(ds["obs_index"].values, [10, 11])
        np.testing.assert_array_equal(
            ds["latitude"].values, np.array([-1.378, -1.35], dtype=np.float32)
        )
        # Longitude is kept as in the file (here 0 to 360).
        np.testing.assert_array_equal(
            ds["longitude"].values, np.array([274.888, 274.87], dtype=np.float32)
        )
        np.testing.assert_array_equal(ds["quality_index"].values, [0.0, 3.0])
        self.assertEqual(ds["latitude"].dtype, np.float32)
        # Day fraction with 5 decimals: 0.92334 day = 22:09:36.576
        expected = np.array(
            ["1988-03-07T20:29:45.600", "1988-03-07T22:09:36.576"], dtype="datetime64[ns]"
        )
        diff = np.abs(ds["position_datetime"].values - expected).astype(np.int64)
        self.assertTrue(np.all(diff < 1_000), diff)  # within 1 microsecond
        self.assertEqual(ds["wmo_number"].values[0], 0)

    def test_filters_invalid_dates_but_keeps_positions_as_written(self):
        chunk = _raw_chunk(
            [
                [7702986, 3, 7.854, 1988, -1.378, 274.888, 0.0],
                [7702986, 3, 7.9, 3000, -1.0, 274.0, 0.0],  # year in the future
                [7702986, 3, 8.0, 1988, 95.0, 274.0, 0.0],  # latitude out of range
                [7702986, 3, 8.1, 1988, -1.0, 400.0, 0.0],  # longitude out of range
            ]
        )
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = gdp_position._process_chunk(chunk, 0, 4, _metadata_df([7702986]), True)

        # Only the row with an invalid date is removed; positions are kept as written.
        ds = result[7702986]
        np.testing.assert_array_equal(ds["obs_index"].values, [0, 2, 3])
        np.testing.assert_allclose(ds["latitude"].values, [-1.378, 95.0, -1.0], rtol=1e-6)
        np.testing.assert_allclose(ds["longitude"].values, [274.888, 274.0, 400.0], rtol=1e-6)
        self.assertTrue(any("Filters removed 1 rows" in str(x.message) for x in w))

    def test_rows_without_position_are_kept(self):
        # As written by the DAC in the newest p-file: hourly rows with NaN positions and a
        # quality index.
        raw = (
            "300234011934590    6 27.95833 2012   10.00000  200.00000      2.0000\n"
            "300234011934590    6 28.00000 2012        NaN        NaN      1.0000\n"
            "300234011934590    6 28.04199 2012        NaN        NaN      9.1000\n"
            "300234011934590    6 28.08300 2012   10.10000  200.10000      2.0000\n"
        )
        chunk = pd.read_csv(
            io.StringIO(raw), sep=r"\s+", header=None, names=gdp_position._INPUT_COLS
        )
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = gdp_position._process_chunk(chunk, 0, 4, _metadata_df([300234011934590]), True)

        self.assertFalse(any("Filters removed" in str(x.message) for x in w))
        ds = result[300234011934590]
        np.testing.assert_array_equal(ds["obs_index"].values, [0, 1, 2, 3])
        np.testing.assert_allclose(ds["latitude"].values, [10.0, np.nan, np.nan, 10.1], rtol=1e-6)
        np.testing.assert_allclose(
            ds["longitude"].values, [200.0, np.nan, np.nan, 200.1], rtol=1e-6
        )
        np.testing.assert_allclose(ds["quality_index"].values, [2.0, 1.0, 9.1, 2.0], rtol=1e-6)
        self.assertEqual(
            str(ds["position_datetime"].values[1].astype("datetime64[s]")), "2012-06-28T00:00:00"
        )

    def test_missing_metadata_uses_fill_values(self):
        chunk = _raw_chunk(
            [
                [7702986, 3, 7.854, 1988, -1.378, 274.888, 0.0],
                [9999999, 3, 7.854, 1988, 10.0, 200.0, 1.0],  # no metadata
            ]
        )
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = gdp_position._process_chunk(chunk, 0, 2, _metadata_df([7702986]), True)

        self.assertEqual(set(result), {7702986, 9999999})
        self.assertEqual(result[9999999]["wmo_number"].values[0], -999)
        self.assertEqual(result[9999999]["latitude"].values[0], 10.0)
        message = next(str(x.message) for x in w if "not found in the metadata" in str(x.message))
        self.assertIn("Using fill values", message)
        self.assertIn("9999999", message)

    def test_missing_metadata_ignored_without_fill_values(self):
        chunk = _raw_chunk(
            [
                [7702986, 3, 7.854, 1988, -1.378, 274.888, 0.0],
                [9999999, 3, 7.854, 1988, 10.0, 200.0, 1.0],  # no metadata
            ]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = gdp_position._process_chunk(chunk, 0, 2, _metadata_df([7702986]), False)

        self.assertEqual(set(result), {7702986})

    def test_missing_metadata_only_without_fill_values(self):
        chunk = _raw_chunk([[9999999, 3, 7.854, 1988, 10.0, 200.0, 1.0]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = gdp_position._process_chunk(chunk, 0, 1, _metadata_df([7702986]), False)

        self.assertEqual(result, {})

    def test_invalid_dates_are_filtered(self):
        chunk = _raw_chunk(
            [
                [7702986, 3, 7.854, 1988, -1.378, 274.888, 0.0],
                [7702986, 13, 7.5, 1988, -1.0, 274.0, 0.0],  # month 13
                [7702986, 2, 30.5, 1988, -1.0, 274.0, 0.0],  # February 30
                [7702986, 3, 0.5, 1988, -1.0, 274.0, 0.0],  # day 0
                # Values that pandas would turn into a valid date
                [7702986, -89, 7.5, 1988, -1.0, 274.0, 0.0],  # negative month
                [7702986, 3, 107.5, 1988, -1.0, 274.0, 0.0],  # day 107
            ]
        )
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = gdp_position._process_chunk(chunk, 0, 6, _metadata_df([7702986]), True)

        np.testing.assert_array_equal(result[7702986]["obs_index"].values, [0])
        self.assertTrue(any("Filters removed 5 rows" in str(x.message) for x in w))

    def test_truncated_row_only_removes_that_row(self):
        # A truncated row makes pandas read the month column as float (3.0, 3.0, NaN).
        raw = "1 3 7.5 1988 1.0 200.0 0\n1 3 7.75 1988 1.1 200.1 1\n1\n"
        chunk = pd.read_csv(
            io.StringIO(raw), sep=r"\s+", header=None, names=gdp_position._INPUT_COLS
        )
        self.assertEqual(chunk["posObsMonth"].dtype, np.float64)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = gdp_position._process_chunk(chunk, 0, 3, _metadata_df([1]), True)

        np.testing.assert_array_equal(result[1]["obs_index"].values, [0, 1])
        self.assertTrue(any("Filters removed 1 rows" in str(x.message) for x in w))

    def test_non_integer_months_are_filtered(self):
        chunk = _raw_chunk(
            [
                [1, 3, 7.5, 1988, 1.0, 200.0, 0.0],
                [1, 3.5, 7.5, 1988, 1.0, 200.0, 0.0],
                [1, "3a", 7.5, 1988, 1.0, 200.0, 0.0],
            ]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = gdp_position._process_chunk(chunk, 0, 3, _metadata_df([1]), True)

        np.testing.assert_array_equal(result[1]["obs_index"].values, [0])

    def test_malformed_tokens_only_remove_their_row(self):
        """A malformed token makes pandas read the column as text; valid rows must survive."""
        good = "1 3 7.5 1988 1.0 200.0 0\n"
        cases = {
            "month": ("1 3.0 7.6 1988 1.0 200.0 0\n1 3a 7.7 1988 1.0 200.0 0\n", [0, 1]),
            "year": ("1 3 7.6 1988.0 1.0 200.0 0\n1 3 7.7 19x8 1.0 200.0 0\n", [0, 1]),
            "id": ("x1 3 7.6 1988 1.0 200.0 0\n", [0]),
            "day": ("1 3 7.x 1988 1.0 200.0 0\n", [0]),
            # An unreadable quality index keeps the (valid) position, with a NaN quality index.
            "quality_index": ("1 3 7.6 1988 1.0 200.0 q\n", [0, 1]),
            # An unreadable position keeps the row, with NaN for that value.
            "latitude": ("1 3 7.6 1988 1.x 200.0 0\n", [0, 1]),
            "longitude": ("1 3 7.6 1988 1.0 2o0.0 0\n", [0, 1]),
        }
        for name, (rows, kept) in cases.items():
            with self.subTest(column=name):
                chunk = pd.read_csv(
                    io.StringIO(good + rows),
                    sep=r"\s+",
                    header=None,
                    names=gdp_position._INPUT_COLS,
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    result = gdp_position._process_chunk(
                        chunk, 0, len(chunk), _metadata_df([1]), True
                    )
                np.testing.assert_array_equal(result[1]["obs_index"].values, kept)
                if name in ("quality_index", "latitude", "longitude"):
                    self.assertTrue(np.isnan(result[1][name].values[1]))

    def test_buoys_type_not_truncated(self):
        md = _metadata_df([1, 2, 3])
        md["buoys_type"] = ["SVP", "SVPB", "SVPBW"]
        chunk = _raw_chunk(
            [
                [1, 3, 7.5, 1988, 1.0, 200.0, 0.0],
                [2, 3, 7.5, 1988, 1.0, 200.0, 0.0],
                [3, 3, 7.5, 1988, 1.0, 200.0, 0.0],
                [4, 3, 7.5, 1988, 1.0, 200.0, 0.0],  # no metadata: fill value "N/A"
            ]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = gdp_position._process_chunk(chunk, 0, 4, md, True)

        types = {id_: str(ds["buoys_type"].values[0]) for id_, ds in result.items()}
        self.assertEqual(types, {1: "SVP", 2: "SVPB", 3: "SVPBW", 4: "N/A"})


class gdp_position_parallel_get_tests(unittest.TestCase):
    def test_reads_file_in_bounded_chunks(self):
        rows = [
            "1 3 7.50000 1988 1.000 200.000 0",
            "1 3 7.75000 1988 1.100 200.100 1",
            "2 3 8.00000 1988 2.000 201.000 2",
            "1 3 8.25000 1988 1.200 200.200 3",
            "2 3 8.50000 1988 2.100 201.100 9",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            fp = os.path.join(tmp, "buoydata_test_edited_pfiles.dat.gz")
            with gzip.open(fp, "wt") as f:
                f.write("\n".join(rows) + "\n")

            # One worker, so at most 2 chunks in flight; record the in-flight count at each wait.
            in_flight = []

            def recording_wait(fs, **kwargs):
                in_flight.append(len(fs))
                return wait(fs, **kwargs)

            with (
                warnings.catch_warnings(),
                patch.object(gdp_position.os, "cpu_count", return_value=2),
                patch.object(gdp_position, "wait", recording_wait),
            ):
                warnings.simplefilter("ignore")
                datasets_ = asyncio.run(
                    gdp_position._parallel_get(
                        [fp],
                        _metadata_df([1, 2]),
                        chunk_size=1,
                        use_fill_values=True,
                        max_chunks=None,
                    )
                )

        # 5 chunks of 1 row: the reader waits for a result each time 2 chunks are in flight.
        self.assertGreaterEqual(len(in_flight), 3)
        self.assertLessEqual(max(in_flight), 2)

        by_id = {int(ds["id"].values[0]): ds for ds in datasets_}
        self.assertEqual(set(by_id), {1, 2})
        np.testing.assert_array_equal(by_id[1]["obs_index"].values, [0, 1, 3])
        np.testing.assert_array_equal(by_id[2]["obs_index"].values, [2, 4])
        np.testing.assert_array_equal(by_id[1]["rowsize"].values, [3])
        np.testing.assert_allclose(by_id[2]["quality_index"].values, [2, 9])


class gdp_position_combine_tests(unittest.TestCase):
    def test_combines_chunks_in_row_order(self):
        part_b = _make_drifter_ds(1001, [5, 6], "2020-01-01", lat_offset=2.0)
        part_a = _make_drifter_ds(1001, [3, 4], "2020-01-01", lat_offset=1.0)
        ds = gdp_position._combine_chunked_drifter_datasets([part_b, part_a])

        np.testing.assert_array_equal(ds["obs_index"].values, [3, 4, 5, 6])
        np.testing.assert_array_equal(ds["latitude"].values, [1, 1, 2, 2])
        np.testing.assert_array_equal(ds["rowsize"].values, [4])


class gdp_position_dataset_tests(unittest.TestCase):
    def test_uses_expected_cache_file(self):
        expected = xr.Dataset()
        filecache = Mock(return_value=expected)

        with patch("clouddrift.datasets._dataset_filecache", filecache):
            ds = datasets.gdp_position(decode_times=False)
            datasets.gdp_position(max=1)
            datasets.gdp_position(use_fill_values=False)

        self.assertIs(ds, expected)
        self.assertEqual(filecache.call_args_list[0].args[0], "gdpposition_agg_all.zarr")
        self.assertFalse(filecache.call_args_list[0].args[1])
        self.assertEqual(filecache.call_args_list[1].args[0], "gdpposition_agg_first-1.zarr")
        self.assertEqual(filecache.call_args_list[2].args[0], "gdpposition_agg_all_nofill.zarr")
