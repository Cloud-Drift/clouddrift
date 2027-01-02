import unittest

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from clouddrift import datasets, pairs, ragged, sphere

if __name__ == "__main__":
    unittest.main()


@pytest.mark.network
class pairs_chance_pairs_from_ragged_tests(unittest.TestCase):
    def setUp(self) -> None:
        num_trajectories = 10
        ids = ["CARTHE_%3.3i" % (i + 1) for i in range(num_trajectories)]
        ds = ragged.subset(datasets.glad(), {"id": ids}, id_var_name="id", row_dim_name="traj")
        self.lon = ds["longitude"]
        self.lat = ds["latitude"]
        self.time = ds["time"]
        self.rowsize = ds["rowsize"]

    def test_chance_pairs_from_ragged(self):
        space_distance = 10000
        time_distance = np.timedelta64(0)
        chance_pairs = pairs.chance_pairs_from_ragged(
            self.lon,
            self.lat,
            self.rowsize,
            space_distance,
            self.time,
            time_distance,
        )
        for pair in chance_pairs:
            rows = pair[0]
            i1, i2 = pair[1]
            lon1 = ragged.unpack(self.lon, self.rowsize, rows=rows[0]).pop()
            lat1 = ragged.unpack(self.lat, self.rowsize, rows=rows[0]).pop()
            time1 = ragged.unpack(self.time, self.rowsize, rows=rows[0]).pop()
            lon2 = ragged.unpack(self.lon, self.rowsize, rows=rows[1]).pop()
            lat2 = ragged.unpack(self.lat, self.rowsize, rows=rows[1]).pop()
            time2 = ragged.unpack(self.time, self.rowsize, rows=rows[1]).pop()
            self.assertTrue(
                np.all(sphere.distance(lon1[i1], lat1[i1], lon2[i2], lat2[i2]) <= space_distance)
            )
            self.assertTrue(np.all(time1[i1] == time2[i2]))


@pytest.mark.network
class pairs_chance_pair_tests(unittest.TestCase):
    def setUp(self) -> None:
        ds = datasets.glad()
        self.lon1 = ragged.unpack(ds["longitude"], ds["rowsize"], rows=0).pop()
        self.lat1 = ragged.unpack(ds["latitude"], ds["rowsize"], rows=0).pop()
        self.time1 = ragged.unpack(ds["time"], ds["rowsize"], rows=0).pop()
        self.lon2 = ragged.unpack(ds["longitude"], ds["rowsize"], rows=1).pop()
        self.lat2 = ragged.unpack(ds["latitude"], ds["rowsize"], rows=1).pop()
        self.time2 = ragged.unpack(ds["time"], ds["rowsize"], rows=1).pop()

    def test_chance_pair(self):
        space_distance = 6000
        time_distance = np.timedelta64(0)
        i1, i2 = pairs.chance_pair(
            self.lon1,
            self.lat1,
            self.lon2,
            self.lat2,
            self.time1,
            self.time2,
            space_distance,
            time_distance,
        )
        self.assertTrue(
            np.all(
                sphere.distance(self.lon1[i1], self.lat1[i1], self.lon2[i2], self.lat2[i2])
                <= space_distance
            )
        )
        self.assertTrue(np.all(self.time1[i1] == self.time2[i2]))


class pairs_chance_pair_local_tests(unittest.TestCase):
    def test_without_timestamps_considers_all_pairs(self):
        coords = np.zeros(2)
        i1, i2 = pairs.chance_pair(coords, coords, coords, coords)
        np.testing.assert_array_equal(i1, [0, 1, 0, 1])
        np.testing.assert_array_equal(i2, [0, 0, 1, 1])

    def test_overlapping_time_windows(self):
        # Two observations can match the same point, but each pair of indices
        # should occur only once. The other time matches are too far apart.
        for array in (np.array, pd.Series, xr.DataArray):
            with self.subTest(array=array.__name__):
                i1, i2 = pairs.chance_pair(
                    array([0, 0.005, 0.02]),
                    array([0, 0, 0]),
                    array([0, 0.02]),
                    array([0, 0]),
                    array([0, 1, 2]),
                    array([1, 2]),
                    space_distance=600,
                    time_distance=1,
                )
                np.testing.assert_array_equal(i1, [0, 1, 2])
                np.testing.assert_array_equal(i2, [0, 0, 1])

    def test_no_samples_in_shared_time_range(self):
        coords = np.zeros(2)
        i1, i2 = pairs.chance_pair(
            coords, coords, coords, coords, np.array([0, 10]), np.array([3, 4])
        )
        self.assertEqual(i1.size, 0)
        self.assertEqual(i2.size, 0)

    def test_ragged_skips_disjoint_trajectories(self):
        coords = np.zeros(6)
        times = np.datetime64("2020-01-01") + np.array([0, 1, 0, 1, 3, 4])
        result = pairs.chance_pairs_from_ragged(
            coords, coords, np.array([2, 2, 2]), time=times, time_distance=np.timedelta64(0, "D")
        )
        self.assertEqual(len(result), 1)
        (first, second), (i1, i2) = result[0]
        self.assertEqual((first, second), (0, 1))
        np.testing.assert_array_equal(i1, [0, 1])
        np.testing.assert_array_equal(i2, [0, 1])

    def test_nearby_longitudes_at_high_latitude(self):
        for latitude in (80.0, -80.0):
            with self.subTest(latitude=latitude):
                left = np.array([0.0])
                right = np.array([0.04, 0.3])
                i, j = pairs.chance_pair(
                    left,
                    np.array([latitude]),
                    right,
                    np.full(2, latitude),
                    np.array([1]),
                    np.array([1, 1]),
                    space_distance=1000,
                )
                np.testing.assert_array_equal(i, [0])
                np.testing.assert_array_equal(j, [0])

    def test_nearby_points_on_opposite_sides_of_the_dateline(self):
        i, j = pairs.chance_pair(
            np.array([179.99, -179.97]),
            np.zeros(2),
            np.array([-179.99, 179.95]),
            np.zeros(2),
            space_distance=3000,
        )
        np.testing.assert_array_equal(i, [0, 1])
        np.testing.assert_array_equal(j, [0, 0])

    def test_nearby_points_across_the_pole(self):
        i, j = pairs.chance_pair(
            np.array([0.0]),
            np.array([89.99]),
            np.array([180.0]),
            np.array([89.99]),
            space_distance=3000,
        )
        np.testing.assert_array_equal(i, [0])
        np.testing.assert_array_equal(j, [0])

    def test_bounding_box_keeps_exact_cutoff_without_expanding_result(self):
        # The input precision is lower than that of the bounding box.
        lon1 = pd.Series([-179.867], dtype="Float32")
        lat1 = pd.Series([-89.914], dtype="Float32")
        lon2 = pd.Series([-179.997], dtype="Float32")
        lat2 = pd.Series([-89.991], dtype="Float32")
        coords = (lon1, lat1, lon2, lat2)
        limit = pairs.pair_space_distance(*coords)[0, 0]
        for cutoff, expected in [(limit, [0]), (limit - 1, [])]:
            with self.subTest(cutoff=cutoff):
                i, j = pairs.chance_pair(*coords, space_distance=cutoff)
                np.testing.assert_array_equal(i, expected)
                np.testing.assert_array_equal(j, expected)


class pairs_bounding_box_overlap_tests(unittest.TestCase):
    def setUp(self) -> None:
        self.lon1 = np.arange(4)
        self.lat1 = np.arange(4)
        self.lon2 = np.arange(2, 6)
        self.lat2 = np.arange(2, 6)
        self.lon3 = np.arange(2, 7)
        self.lat3 = np.arange(2, 7)

    def test_list(self):
        mask1, mask2 = pairs.pair_bounding_box_overlap(
            self.lon1,
            self.lat1,
            self.lon2,
            self.lat2,
        )
        self.assertTrue(np.all(mask1 == [2, 3]))
        self.assertTrue(np.all(mask2 == [0, 1]))

    def test_ndarray(self):
        mask1, mask2 = pairs.pair_bounding_box_overlap(
            np.array(self.lon1),
            np.array(self.lat1),
            np.array(self.lon2),
            np.array(self.lat2),
        )
        self.assertTrue(np.all(mask1 == [2, 3]))
        self.assertTrue(np.all(mask2 == [0, 1]))

    def test_xarray(self):
        mask1, mask2 = pairs.pair_bounding_box_overlap(
            xr.DataArray(data=self.lon1),
            xr.DataArray(data=self.lat1),
            xr.DataArray(data=self.lon2),
            xr.DataArray(data=self.lat2),
        )
        self.assertTrue(np.all(mask1 == [2, 3]))
        self.assertTrue(np.all(mask2 == [0, 1]))

    def test_pandas(self):
        mask1, mask2 = pairs.pair_bounding_box_overlap(
            pd.Series(self.lon1),
            pd.Series(self.lat1),
            pd.Series(self.lon2),
            pd.Series(self.lat2),
        )
        self.assertTrue(np.all(mask1 == [2, 3]))
        self.assertTrue(np.all(mask2 == [0, 1]))

    def test_distance(self):
        mask1, mask2 = pairs.pair_bounding_box_overlap(
            self.lon1, self.lat1, self.lon2, self.lat2, 1
        )
        self.assertTrue(np.all(mask1 == [1, 2, 3]))
        self.assertTrue(np.all(mask2 == [0, 1, 2]))

    def test_different_length_inputs(self):
        mask1, mask2 = pairs.pair_bounding_box_overlap(
            self.lon1,
            self.lat1,
            self.lon3,
            self.lat3,
        )
        self.assertTrue(np.all(mask1 == [2, 3]))
        self.assertTrue(np.all(mask2 == [0, 1]))

    def test_no_overlap(self):
        mask1, mask2 = pairs.pair_bounding_box_overlap(
            np.array([0, 0]),
            np.array([0, 0]),
            np.array([1, 1]),
            np.array([1, 1]),
        )
        self.assertTrue(np.all(mask1 == []))
        self.assertTrue(np.all(mask2 == []))

    def test_antimeridian(self):
        mask1, mask2 = pairs.pair_bounding_box_overlap([179, -179], [0, 2], [0, 2], [0, 2])
        self.assertTrue(mask1.size == mask2.size == 0)

    def test_overlapping_boxes_on_different_sides_of_the_antimeridian(self):
        i, j = pairs.pair_bounding_box_overlap([179, -179], [0, 0], [-180, -178], [0, 0])
        np.testing.assert_array_equal(i, [1])
        np.testing.assert_array_equal(j, [0])

    def test_box_covering_all_longitudes_keeps_the_latitude_filter(self):
        _, j = pairs.pair_bounding_box_overlap(
            [0, 120, 240, 0], [0, 0, 0, 0], [-20, 35, 177], [0, 1, 0]
        )
        np.testing.assert_array_equal(j, [0, 2])


class pairs_time_overlap_tests(unittest.TestCase):
    def setUp(self) -> None:
        self.a = [0, 1, 2]
        self.b = [2, 3, 4]
        self.c = [2, 3, 4, 5]

    def test_list(self):
        mask1, mask2 = pairs.pair_time_overlap(self.a, self.b)
        self.assertTrue(np.all(mask1 == [2]))
        self.assertTrue(np.all(mask2 == [0]))

    def test_ndarray(self):
        mask1, mask2 = pairs.pair_time_overlap(np.array(self.a), np.array(self.b))
        self.assertTrue(np.all(mask1 == [2]))
        self.assertTrue(np.all(mask2 == [0]))

    def test_xarray(self):
        mask1, mask2 = pairs.pair_time_overlap(
            xr.DataArray(data=self.a),
            xr.DataArray(data=self.b),
        )
        self.assertTrue(np.all(mask1 == [2]))
        self.assertTrue(np.all(mask2 == [0]))

    def test_pandas(self):
        mask1, mask2 = pairs.pair_time_overlap(
            pd.Series(self.a),
            pd.Series(self.b),
        )
        self.assertTrue(np.all(mask1 == [2]))
        self.assertTrue(np.all(mask2 == [0]))

    def test_distance(self):
        mask1, mask2 = pairs.pair_time_overlap(self.a, self.b, 1)
        self.assertTrue(np.all(mask1 == [1, 2]))
        self.assertTrue(np.all(mask2 == [0, 1]))

    def test_different_length_inputs(self):
        mask1, mask2 = pairs.pair_time_overlap(self.a, self.c, 1)
        self.assertTrue(np.all(mask1 == [1, 2]))
        self.assertTrue(np.all(mask2 == [0, 1]))
