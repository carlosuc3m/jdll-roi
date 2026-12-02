from pathlib import Path

import numpy as np
import pytest

from jdll_roi import RoiIndex, open_index


FIXTURES = Path(__file__).parent / "fixtures"


def test_rle_crops_statistics_and_nested_memberships():
    a = np.zeros((31, 43), bool)
    a[5:25, 3:33] = True
    b = np.zeros_like(a)
    b[10:14, 12:19] = True
    idx = open_index(FIXTURES / "nested.jroi")
    assert idx.source.name == "nested.xml"
    with pytest.raises(ValueError, match="overlapping ROIs"):
        idx.check_exclusive()
    values = np.array([0, 1, 1], np.int32)
    idx.check_exclusive(values)
    assert idx.statistics(lookup=values).objects[1].count == a.sum()
    np.testing.assert_array_equal(idx.read((slice(9, 19), slice(11, 21)), only=1), a[9:19, 11:21])
    points = idx.patch_memberships(np.indices(a.shape), np.ones_like(a))
    for i, mask in enumerate((a, b), 1):
        np.testing.assert_array_equal(np.sort(points[i]), np.flatnonzero(mask))
    np.testing.assert_array_equal(idx.covariances(False)[2], np.cov(np.array(np.nonzero(b))))


def test_3d_reads_one_patch_and_counts_one_volume():
    a = np.zeros((4, 27, 35), bool)
    a[1:4, 4:16, 8:18] = True
    idx = open_index(FIXTURES / "volume.jroi")
    region = ((2, 4), (0, 10), (10, 18))
    selection = tuple(slice(a, b) for a, b in region)
    np.testing.assert_array_equal(idx.read(selection), a[selection])
    stats = idx.statistics(region)
    assert len(stats.objects) == 1
    assert stats.objects[1].count == np.count_nonzero(a[selection])
    np.testing.assert_array_equal(np.sort(stats.foreground_indices), np.flatnonzero(a[selection]))


@pytest.mark.parametrize("filename", ["nested.jroi", "volume.jroi"])
def test_window_counts_on_actual_sample_grid(filename):
    path = FIXTURES / filename
    disk = open_index(path)
    resident = RoiIndex.from_buffer(path.read_bytes())
    values = np.ones_like(disk.default)
    values[0] = 0
    dense = disk.read(lookup=values)
    rng = np.random.default_rng(128)
    for _ in range(32):
        axes = [np.sort(rng.integers(-4, n + 4, size=rng.integers(1, n + 10))) for n in disk.shape]
        real = [a[(a >= 0) & (a < n)] for a, n in zip(axes, disk.shape)]
        count = np.count_nonzero(dense[np.ix_(*real)])
        expected = {1: count} if count else {}
        assert disk.window_counts(axes, values) == resident.window_counts(axes, values) == expected
        for obj in disk.default[1:]:
            mask = disk.read(only=obj)
            assert resident.window_counts(axes).get(obj, 0) == np.count_nonzero(mask[np.ix_(*real)])
