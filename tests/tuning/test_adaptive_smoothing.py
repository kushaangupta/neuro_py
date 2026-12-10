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
    """Deliberately simple reference: loop over bins and radii, sum over disks."""
    spk = np.asarray(spk, float)
    occ = np.asarray(occ, float)
    shape = occ.shape
    if max_radius is None:
        max_radius = max(shape) / 2
    n_radii = int(np.floor(max_radius))
    circ = [circular] * occ.ndim if np.isscalar(circular) else list(circular)
    rate = np.full(shape, np.nan)
    radius = np.full(shape, np.nan)
    if spk.sum() == 0:
        return np.where(occ > 0, 0.0, np.nan), radius
    rng = range(-n_radii, n_radii + 1)
    for idx in itertools.product(*[range(n) for n in shape]):
        if occ[idx] <= 0:
            continue
        passed = False
        for r in range(1, n_radii + 1):
            s = n = 0.0
            for off in itertools.product(*[rng] * occ.ndim):
                if sum(o * o for o in off) > r * r:
                    continue
                j = []
                for ax, (i, o) in enumerate(zip(idx, off)):
                    jj = i + o
                    if circ[ax]:
                        jj %= shape[ax]
                    elif jj < 0 or jj >= shape[ax]:
                        break
                    j.append(jj)
                else:
                    s += spk[tuple(j)]
                    n += occ[tuple(j)]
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


# --------------------------------------------------------------- behaviour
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
