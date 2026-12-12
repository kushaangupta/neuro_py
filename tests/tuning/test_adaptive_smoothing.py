import itertools
import os

import numpy as np
import pytest

from neuro_py.tuning.smoothing import AdaptiveSmoothResult, adaptive_smooth

DATA = os.path.join(os.path.dirname(__file__), "fixtures", "adaptive_smooth_matlab_reference.npz")


def _assert_same(a, b, rtol=1e-12, atol=1e-12):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    assert a.shape == b.shape
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
    np.testing.assert_allclose(a[~np.isnan(a)], b[~np.isnan(b)], rtol=rtol, atol=atol)


def brute_force(spk, occ, alpha, max_radius=None, fallback="zero", circular=False):
    """Deliberately simple reference: loop over bins and radii, sum over disks.

    A bin is in the disk of radius r if its distance from the centre bin,
    measured the short way round along circular axes, is at most r. Each bin
    is counted once.
    """
    occ = np.asarray(occ, float)
    spk = np.asarray(spk, float)
    shape = occ.shape
    if max_radius is None:
        max_radius = max(max(shape) / 2, 1)
    n_radii = int(np.floor(max_radius))
    circ = [circular] * occ.ndim if np.isscalar(circular) else list(circular)
    rate = np.full(shape, np.nan)
    radius = np.full(shape, np.nan)
    if spk.sum() == 0:
        return np.where(occ > 0, 0.0, np.nan), radius
    bins = list(itertools.product(*[range(n) for n in shape]))

    def dist2(a, b):
        total = 0
        for ax, (i, j) in enumerate(zip(a, b)):
            d = abs(i - j)
            if circ[ax]:
                d = min(d, shape[ax] - d)
            total += d * d
        return total

    for idx in bins:
        if occ[idx] <= 0:
            continue
        passed = False
        for r in range(1, n_radii + 1):
            inside = [j for j in bins if dist2(idx, j) <= r * r]
            s = sum(spk[j] for j in inside)
            n = sum(occ[j] for j in inside)
            if s > 0 and n > 0 and alpha / (np.sqrt(s) * n) <= r:
                rate[idx], radius[idx], passed = s / n, r, True
                break
        if not passed:
            if fallback == "zero":
                rate[idx] = 0.0
            elif fallback == "max_radius" and n > 0:
                rate[idx], radius[idx] = s / n, n_radii
    return rate, radius


@pytest.fixture(scope="module")
def ref():
    return np.load(DATA)


# --------------------------------------------------------------- MATLAB reference
def test_matches_scanpix_2d(ref):
    """scanpix.maps.adaptiveSmooth (github.com/LaurenzMuessig/scaNpix), alpha=200, occupancy in s."""
    occ = ref["occ2d_samples"] / ref["fs"]
    res = adaptive_smooth(ref["spk2d"], occ, alpha=200, return_details=True)
    _assert_same(res.rate, ref["scanpix_rate2d"])
    _assert_same(res.smoothed_spikes, ref["scanpix_spk2d"])
    _assert_same(res.smoothed_occupancy, ref["scanpix_occ2d"])


def test_matches_scan_nan_fallback_2d(ref):
    """rates_adaptivesmooth.m (github.com/isavars/IV_phd) leaves bins that never pass as NaN."""
    occ = ref["occ2d_samples"] / ref["fs"]
    _assert_same(adaptive_smooth(ref["spk2d"], occ, alpha=200, fallback="nan"), ref["scan_rate2d"])


def test_matches_scanpix_1d(ref):
    occ = ref["occ1d_samples"] / ref["fs"]
    # column-vector input in MATLAB = circular boxcar ("direction" mode)
    _assert_same(adaptive_smooth(ref["spk1d"], occ, 200, circular=True), ref["scanpix_rate1d_circular"])
    # row-vector input in MATLAB = 1-row image, i.e. non-circular
    _assert_same(adaptive_smooth(ref["spk1d"], occ, 200), ref["scanpix_rate1d_row"])


# --------------------------------------------------------------- brute force
def _random_maps(shape, seed, n_units=3, frac_unvisited=0.2):
    rng = np.random.default_rng(seed)
    occ = rng.exponential(0.5, size=shape)
    occ[rng.random(shape) < frac_unvisited] = 0
    rates = rng.uniform(0, 5, size=(n_units,) + shape)
    spk = rng.poisson(rates * occ)
    return spk, occ


@pytest.mark.parametrize("fallback", ["zero", "nan", "max_radius"])
@pytest.mark.parametrize(
    "shape,circular,alpha",
    [((30,), False, 5.0), ((30,), True, 20.0), ((9, 7), False, 10.0),
     ((8, 8), (True, False), 30.0), ((5, 4, 6), False, 10.0)],
)
def test_matches_brute_force(shape, circular, alpha, fallback):
    spk, occ = _random_maps(shape, seed=len(shape) * 7 + int(alpha))
    res = adaptive_smooth(spk, occ, alpha=alpha, fallback=fallback, circular=circular,
                          return_details=True)
    for u in range(spk.shape[0]):
        rate, radius = brute_force(spk[u], occ, alpha, fallback=fallback, circular=circular)
        _assert_same(res.rate[u], rate)
        _assert_same(res.radius[u], radius)


def test_max_radius_argument():
    spk, occ = _random_maps((12, 12), seed=3)
    out = adaptive_smooth(spk, occ, alpha=50, max_radius=2.5, fallback="nan")
    for u in range(spk.shape[0]):
        _assert_same(out[u], brute_force(spk[u], occ, 50, max_radius=2.5, fallback="nan")[0])


def test_matches_brute_force_with_wide_disks_on_small_circles():
    # Disks reach past half of each circular axis, where offsets wrap onto
    # bins already counted; mix circular and non-circular axes.
    rng = np.random.default_rng(11)
    for shape, circular in [((4,), True), ((5,), True), ((6, 4), (False, True)),
                            ((3, 5, 4), (True, False, True))]:
        occ = rng.uniform(0.2, 1.0, size=shape)
        spk = rng.poisson(0.5 * occ, size=(2,) + shape)
        res = adaptive_smooth(spk, occ, alpha=1e4, max_radius=6, fallback="max_radius",
                              circular=circular, return_details=True)
        for u in range(2):
            rate, radius = brute_force(spk[u], occ, 1e4, max_radius=6,
                                       fallback="max_radius", circular=circular)
            _assert_same(res.rate[u], rate)
            _assert_same(res.radius[u], radius)


# --------------------------------------------------------------- behaviour
def test_circular_disk_counts_each_bin_once():
    # four bins on a ring: the radius-2 disk around bin 0 covers every bin once
    spk = np.array([0.0, 0.0, 10.0, 0.0])
    rate = adaptive_smooth(spk, np.ones(4), alpha=1e9, max_radius=2,
                           fallback="max_radius", circular=True)
    assert rate[0] == pytest.approx(2.5)


def test_spikes_in_unvisited_bins_are_pooled_as_in_scanpix():
    # the standalone function pools supplied counts; SpatialMap removes them
    rate = adaptive_smooth(np.array([0.0, 4.0, 0.0]), np.array([0.1, 0.0, 0.1]), alpha=0.1)
    np.testing.assert_array_equal(rate, [40.0, np.nan, 40.0])


@pytest.mark.parametrize("circular", [True, False])
def test_radius_keeps_growing_after_disk_covers_map(circular):
    # After radius 2 the disk holds every bin (10 spikes, 4 s), so the rate is
    # fixed, but the criterion alpha / (sqrt(10) * 4) <= r first holds at r = 5.
    spk = np.array([0.0, 0.0, 10.0, 0.0])
    alpha = 5 * 4 * np.sqrt(10.0) - 1e-9
    res = adaptive_smooth(spk, np.ones(4), alpha=alpha, max_radius=6,
                          circular=circular, return_details=True)
    np.testing.assert_allclose(res.rate, 2.5)
    np.testing.assert_array_equal(res.radius, 5)
    rate, radius = brute_force(spk, np.ones(4), alpha, max_radius=6, circular=circular)
    _assert_same(res.rate, rate)
    _assert_same(res.radius, radius)


def test_single_bin_uses_radius_one():
    # the default radius of a one-bin map is 1, not 0
    assert adaptive_smooth(np.array([5.0]), np.array([2.0]), alpha=1) == pytest.approx(2.5)
    out = adaptive_smooth(np.array([[5.0]]), np.array([[2.0]]), alpha=1, circular=True)
    assert out == pytest.approx(2.5)
    assert adaptive_smooth(np.array([5.0]), np.array([2.0])) == 0  # fails at alpha=200


def test_offsets_bounded_by_map_size():
    from neuro_py.tuning.smoothing import _disk_offsets

    offsets, cut = _disk_offsets((400, 20, 10), (False, False, False), 200)
    i, j, k = np.meshgrid(np.arange(-200, 201), np.arange(-19, 20), np.arange(-9, 10),
                          indexing="ij")
    assert offsets.shape[0] == np.count_nonzero(i**2 + j**2 + k**2 <= 200**2)
    assert offsets.shape[0] < 300_000  # vs 64 million for the unbounded cube
    assert cut[-1] == offsets.shape[0]
    # a circle of n bins has exactly n distinct offsets
    for n in (4, 5):
        offsets, _ = _disk_offsets((1, 1, n), (False, False, True), 10)
        assert sorted(offsets[:, 2] % n) == list(range(n))


def test_huge_disk_is_refused_before_allocating():
    from neuro_py.tuning.smoothing import _disk_offsets

    # sizes are counted before any table is built
    with pytest.raises(ValueError, match="MiB"):
        _disk_offsets((1000, 1000, 1000), (False, False, False), 500)
    # the cube at its default radius passed the earlier guard; ~14M offsets
    with pytest.raises(ValueError, match="14,137,637 bin offsets"):
        _disk_offsets((300, 300, 300), (False, False, False), 150)


def test_offset_table_stops_where_disk_covers_map():
    from neuro_py.tuning.smoothing import _disk_offsets

    offsets, cut = _disk_offsets((1, 1, 1), (False, False, False), 10**8)
    assert offsets.shape[0] == 1 and cut.tolist() == [1]
    offsets, cut = _disk_offsets((1, 1, 4), (False, False, False), 50)
    assert cut.size == 3  # offset 3 is the farthest bin
    assert offsets.dtype == np.int32


def test_long_1d_map_squares_offsets_without_overflow():
    from neuro_py.tuning.smoothing import _disk_offsets

    # offsets beyond 46,341 overflow int32 when squared
    offsets, cut = _disk_offsets((1, 1, 120_001), (False, False, False), 60_000)
    assert offsets.shape[0] == 120_001
    assert cut[-1] == 120_001
    assert np.all(np.diff(np.abs(offsets[:, 2].astype(np.int64))) >= 0)


@pytest.mark.parametrize("circular", [False, True])
def test_closed_form_radius_exact_integer_threshold(circular):
    # 16 spikes, 4 s: sqrt is exact and alpha / (4 * 4) = 5 exactly. The disk
    # covers the map by radius 3 (2 on the ring), so 5 comes from the closed form.
    spk = np.array([0.0, 16.0, 0.0, 0.0])
    res = adaptive_smooth(spk, np.ones(4), alpha=80.0, max_radius=6, circular=circular,
                          return_details=True)
    np.testing.assert_array_equal(res.radius, 5)
    np.testing.assert_allclose(res.rate, 4.0)
    rate, radius = brute_force(spk, np.ones(4), 80.0, max_radius=6, circular=circular)
    _assert_same(res.rate, rate)
    _assert_same(res.radius, radius)


@pytest.mark.parametrize("fallback", ["zero", "max_radius"])
def test_closed_form_radius_just_beyond_max_radius(fallback):
    spk = np.array([0.0, 16.0, 0.0, 0.0])
    alpha = np.nextafter(96.0, np.inf)  # needs a radius just over 6
    res = adaptive_smooth(spk, np.ones(4), alpha=alpha, max_radius=6, fallback=fallback,
                          return_details=True)
    rate, radius = brute_force(spk, np.ones(4), alpha, max_radius=6, fallback=fallback)
    _assert_same(res.rate, rate)
    _assert_same(res.radius, radius)
    if fallback == "max_radius":
        np.testing.assert_array_equal(res.radius, 6)


def test_singleton_map_with_huge_radius():
    res = adaptive_smooth(np.array([16.0]), np.array([4.0]), alpha=16.0 * 1_234_567,
                          max_radius=1e8, return_details=True)
    assert res.radius[0] == 1_234_567
    assert res.rate[0] == 4.0


def test_single_map_and_stack_consistent():
    spk, occ = _random_maps((10, 10), seed=1)
    stacked = adaptive_smooth(spk, occ)
    for u in range(spk.shape[0]):
        _assert_same(adaptive_smooth(spk[u], occ), stacked[u])
    assert adaptive_smooth(spk[0], occ).shape == (10, 10)


def test_unvisited_nan_and_silent_unit_zero():
    spk, occ = _random_maps((10, 10), seed=2)
    spk[1] = 0
    res = adaptive_smooth(spk, occ, return_details=True)
    assert np.all(np.isnan(res.rate[:, occ == 0]))
    assert np.all(res.rate[1][occ > 0] == 0)
    assert np.all(np.isnan(res.radius[1]))


def test_all_unvisited():
    out = adaptive_smooth(np.zeros((5, 5)), np.zeros((5, 5)))
    assert np.all(np.isnan(out))


def test_alpha_unit_conversion():
    """alpha with occupancy in samples == alpha / fs with occupancy in seconds."""
    spk, occ_samples = _random_maps((15, 15), seed=4)
    occ_samples = np.round(occ_samples * 50)
    fs = 50.0
    a = adaptive_smooth(spk, occ_samples, alpha=10000) * fs
    b = adaptive_smooth(spk, occ_samples / fs, alpha=200)
    _assert_same(a, b, rtol=1e-9)


def test_larger_alpha_never_shrinks_radius():
    spk, occ = _random_maps((20, 20), seed=5)
    r_small = adaptive_smooth(spk, occ, alpha=20, return_details=True).radius
    r_big = adaptive_smooth(spk, occ, alpha=200, return_details=True).radius
    both = ~np.isnan(r_small) & ~np.isnan(r_big)
    assert np.all(r_big[both] >= r_small[both])


def test_rate_recovers_uniform_rate():
    rng = np.random.default_rng(6)
    occ = rng.uniform(0.5, 2.0, size=(30, 30))
    spk = rng.poisson(4.0 * occ)
    rate = adaptive_smooth(spk, occ, alpha=200)
    assert abs(np.nanmean(rate) - 4.0) < 0.3


def test_nan_inputs_treated_as_unvisited():
    spk, occ = _random_maps((10, 10), seed=7)
    occ_nan = np.where(occ == 0, np.nan, occ)
    _assert_same(adaptive_smooth(spk, occ_nan), adaptive_smooth(spk, occ))


def test_inputs_not_modified():
    spk, occ = _random_maps((10, 10), seed=8)
    spk_c, occ_c = spk.copy(), occ.copy()
    adaptive_smooth(spk, occ)
    np.testing.assert_array_equal(spk, spk_c)
    np.testing.assert_array_equal(occ, occ_c)


def test_serial_matches_parallel():
    spk, occ = _random_maps((25, 25), seed=9, n_units=6)
    _assert_same(adaptive_smooth(spk, occ, parallel=False), adaptive_smooth(spk, occ))


def test_return_details_type():
    spk, occ = _random_maps((6, 6), seed=10)
    res = adaptive_smooth(spk, occ, return_details=True)
    assert isinstance(res, AdaptiveSmoothResult)
    assert all(a.shape == spk.shape for a in res)


@pytest.mark.parametrize(
    "kwargs,err",
    [
        (dict(spike_counts=np.zeros((3, 4)), occupancy=np.ones((4, 3))), "shape"),
        (dict(spike_counts=np.zeros((2,) * 4), occupancy=np.ones((2,) * 4)), "dimensions"),
        (dict(spike_counts=np.zeros(5), occupancy=np.ones(5), alpha=0), "alpha"),
        (dict(spike_counts=np.zeros(5), occupancy=np.ones(5), fallback="bad"), "fallback"),
        (dict(spike_counts=-np.ones(5), occupancy=np.ones(5)), "non-negative"),
        (dict(spike_counts=np.zeros(5), occupancy=np.ones(5), max_radius=0.5), "max_radius"),
        (dict(spike_counts=np.zeros((3, 3)), occupancy=np.ones((3, 3)), circular=[True]), "circular"),
    ],
)
def test_invalid_inputs(kwargs, err):
    with pytest.raises(ValueError, match=err):
        adaptive_smooth(**kwargs)


def _peak_bytes(fn, raises=None):
    """Peak traced allocation of ``fn()``, which may be expected to raise."""
    import tracemalloc

    tracemalloc.start()
    try:
        if raises is None:
            fn()
        else:
            with pytest.raises(ValueError, match=raises):
                fn()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("shape", [(1, 4000, 4000), (4000, 4000, 1), (4000, 1, 4000)])
def test_offset_build_stays_within_budget_in_any_orientation(shape, monkeypatch):
    from neuro_py.tuning import smoothing

    budget = 64 * 2**20
    monkeypatch.setattr(smoothing, "_OFFSET_BUILD_BYTES", budget)
    monkeypatch.setattr(smoothing, "_OFFSET_CHUNK_ENTRIES", 2**16)
    monkeypatch.setattr(smoothing, "_offset_cache", smoothing.OrderedDict())
    circ = (False, False, False)
    # radius 400 holds ~503k offsets: built within the budget
    peak = _peak_bytes(lambda: smoothing._disk_offsets(shape, circ, 400))
    assert peak <= budget
    offsets, cut = smoothing._disk_offsets(shape, circ, 400)
    flat = [a for a in range(3) if shape[a] > 1]
    ref, ref_cut = smoothing._disk_offsets((1, 4000, 4000), circ, 400)
    np.testing.assert_array_equal(offsets[:, flat], ref[:, [1, 2]])
    np.testing.assert_array_equal(cut, ref_cut)
    # the default radius (2000) holds ~12.6M offsets: refused before building
    peak = _peak_bytes(lambda: smoothing._disk_offsets(shape, circ, 2000), raises="MiB")
    assert peak <= budget


def test_sample_radius_table_is_bounded():
    from neuro_py.tuning.smoothing import adaptive_smooth_from_samples

    def call():
        adaptive_smooth_from_samples(np.array([0.5, 1e8]), np.array([0.5]), fs=1,
                                     edges=np.array([0.0, 1.0]), alpha=1, max_radius=1e8)

    assert _peak_bytes(call, raises="positions span") < 64 * 2**20


def test_silent_units_skip_the_disk_search(monkeypatch):
    from neuro_py.tuning import smoothing

    seen = []
    kernel = smoothing._kernel

    def spy(spk, units, *args):
        seen.append(units.tolist())
        return kernel(spk, units, *args)

    monkeypatch.setattr(smoothing, "_kernel", spy)
    occ = np.ones((6, 6))
    spk = np.zeros((3, 6, 6))
    spk[1, 2, 3] = 5
    res = adaptive_smooth(spk, occ, alpha=1, return_details=True)
    assert seen == [[1]]
    np.testing.assert_array_equal(res.rate[[0, 2]], 0)
    assert np.isnan(res.radius[[0, 2]]).all()
    np.testing.assert_allclose(res.rate[1], adaptive_smooth(spk[1], occ, alpha=1))
    seen.clear()
    adaptive_smooth(np.zeros((2, 6, 6)), occ)
    assert seen == []


@pytest.mark.parametrize(
    "shape, radius, built",
    [
        ((1, 1, 10_000_000), 10_000_000, False),  # refused before the axis exists
        ((1, 1, 3_000_000), 400_000, True),  # one run of 800k offsets
        ((3_000_000, 1, 1), 400_000, True),
        ((5, 1, 600_000), 300_000, False),
    ],
)
def test_long_single_axis_maps_stay_within_budget(shape, radius, built, monkeypatch):
    from neuro_py.tuning import smoothing

    budget = 64 * 2**20
    monkeypatch.setattr(smoothing, "_OFFSET_BUILD_BYTES", budget)
    monkeypatch.setattr(smoothing, "_OFFSET_CHUNK_ENTRIES", 2**16)
    monkeypatch.setattr(smoothing, "_offset_cache", smoothing.OrderedDict())
    circ = (False, False, False)
    call = lambda: smoothing._disk_offsets(shape, circ, radius)  # noqa: E731
    if built:
        assert _peak_bytes(call) <= budget
        offsets, cut = call()
        long_axis = int(np.argmax(shape))
        expected = np.arange(-radius, radius + 1)
        expected = expected[np.argsort(np.abs(expected), kind="stable")]
        # sorted by distance, ties (-k, +k) in increasing order
        np.testing.assert_array_equal(offsets[:, long_axis], expected)
        np.testing.assert_array_equal(cut, 1 + 2 * np.arange(1, radius + 1))
    else:
        assert _peak_bytes(call, raises="MiB") < 2**20


def test_active_units_are_smoothed_in_place():
    """No second set of output arrays, nor a copy of the active units' counts."""
    rng = np.random.default_rng(0)
    occ = rng.uniform(0.1, 1, (100, 100))
    spk = rng.poisson(1, (100, 100, 100)).astype(float)
    spk[5] = 0
    adaptive_smooth(spk[:2], occ, return_details=True)  # compile, cache offsets
    # a float64 copy of the counts and four outputs
    peak = _peak_bytes(lambda: adaptive_smooth(spk, occ, return_details=True))
    assert peak < 5.5 * spk.nbytes
    rate = adaptive_smooth(spk, occ)
    np.testing.assert_array_equal(rate[[0, 7]], adaptive_smooth(spk[[0, 7]], occ))
    np.testing.assert_array_equal(rate[5], 0)
