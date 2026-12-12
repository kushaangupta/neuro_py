import numpy as np
import pytest

from neuro_py.tuning.smoothing import (
    SampleAdaptiveSmoothResult,
    adaptive_smooth_from_samples,
)

FS = 50.0


def bnt_reference(pos, spk, w, dt, alpha_samples, min_time=0.0, edges=None, n_radii=None):
    """Line-by-line port of BNT analyses.mapAdaptiveSmoothing (square box),
    generalised to any number of dimensions. Returns rate and posPdf (unnormalised)."""
    pos = pos[~np.isnan(pos).any(axis=1)]
    spk = spk[~np.isnan(spk).any(axis=1)]
    if edges is None:
        axes = []
        for a in range(pos.shape[1]):
            start = np.nanmin(pos[:, a])
            n = int(np.ceil((np.nanmax(pos[:, a]) - start) / w))
            axes.append(start + (w / 2 + w * np.arange(n)))
    else:
        axes = [e[0] + (w / 2 + w * np.arange(e.size - 1)) for e in edges]
    shape = tuple(len(a) for a in axes)
    max_bins = n_radii or max(shape)
    radsqs = (np.arange(1, max_bins + 1) * w) ** 2
    rate = np.zeros(shape)
    pdf = np.zeros(shape)
    for idx in np.ndindex(*shape):
        c = np.array([axes[a][i] for a, i in enumerate(idx)])
        dist_sample = ((pos - c) ** 2).sum(axis=1)
        dist_spike = ((spk - c) ** 2).sum(axis=1)
        found = 0
        for r in range(1, max_bins + 1):
            n = np.count_nonzero(dist_sample <= radsqs[r - 1])
            s = np.count_nonzero(dist_spike <= radsqs[r - 1])
            with np.errstate(divide="ignore"):
                if r >= alpha_samples / (n * np.sqrt(s)):
                    found = 1
                    break
        rate[idx] = s / (n * dt) if found else 0.0
        pdf[idx] = found * n * dt
    rate[pdf < min_time] = np.nan
    return rate, pdf


def _assert_same(a, b):
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
    np.testing.assert_allclose(a[~np.isnan(a)], b[~np.isnan(b)], rtol=1e-12, atol=1e-12)


def _session(n_dims, n=4000, seed=0, size=60.0):
    rng = np.random.default_rng(seed)
    pos = np.cumsum(rng.normal(0, 1.5, size=(n, n_dims)), axis=0)
    pos = np.abs((pos + size / 2) % (2 * size) - size)  # reflect into [0, size]
    # one place-like unit, one uniform low-rate unit, one sparse unit
    d2 = ((pos - size / 3) ** 2).sum(axis=1)
    p = [0.3 * np.exp(-d2 / (2 * 8**2)), np.full(n, 0.02), np.full(n, 0.002)]
    spikes = [pos[rng.random(n) < pi] for pi in p]
    return pos, spikes


@pytest.fixture(scope="module")
def session2d():
    return _session(2)


@pytest.mark.parametrize("min_time", [0.0, 2.0])
def test_matches_bnt_2d(session2d, min_time):
    pos, spikes = session2d
    res = adaptive_smooth_from_samples(pos, spikes, fs=FS, bin_size=5, alpha=200, min_time=min_time)
    assert isinstance(res, SampleAdaptiveSmoothResult)
    for u, spk in enumerate(spikes):
        ref, pdf = bnt_reference(pos, spk, 5, 1 / FS, 200 * FS, min_time=min_time)
        _assert_same(res.rate[u], ref)
        np.testing.assert_allclose(res.occupancy[u], pdf, rtol=1e-12)


@pytest.mark.parametrize("n_dims,bin_size", [(1, 2.0), (3, 10.0)])
def test_matches_bnt_other_dims(n_dims, bin_size):
    pos, spikes = _session(n_dims, n=2000, seed=n_dims)
    res = adaptive_smooth_from_samples(pos, spikes, fs=FS, bin_size=bin_size, alpha=50)
    for u, spk in enumerate(spikes):
        _assert_same(res.rate[u], bnt_reference(pos, spk, bin_size, 1 / FS, 50 * FS)[0])


def test_explicit_edges_and_max_radius(session2d):
    pos, spikes = session2d
    edges = [np.arange(-10, 75, 5.0), np.arange(0, 65, 5.0)]
    res = adaptive_smooth_from_samples(pos, spikes[0], fs=FS, edges=edges, alpha=200, max_radius=4)
    assert res.rate.shape == (16, 12)
    ref = bnt_reference(pos, spikes[0], 5, 1 / FS, 200 * FS, edges=edges, n_radii=4)[0]
    _assert_same(res.rate, ref)
    assert np.nanmax(res.radius) <= 4


def test_default_grid_edges(session2d):
    pos, spikes = session2d
    res = adaptive_smooth_from_samples(pos, spikes, fs=FS, bin_size=5)
    for a, e in enumerate(res.edges):
        assert e[0] == pos[:, a].min()
        assert e[-1] >= pos[:, a].max()
        np.testing.assert_allclose(np.diff(e), 5)
    # passing the returned edges reproduces the result
    again = adaptive_smooth_from_samples(pos, spikes, fs=FS, edges=res.edges)
    _assert_same(again.rate, res.rate)


def test_fallbacks(session2d):
    pos, spikes = session2d
    kw = dict(fs=FS, bin_size=5, alpha=2000)  # large alpha: many bins never pass
    zero = adaptive_smooth_from_samples(pos, spikes, fallback="zero", **kw)
    nan = adaptive_smooth_from_samples(pos, spikes, fallback="nan", **kw)
    mx = adaptive_smooth_from_samples(pos, spikes, fallback="max_radius", **kw)
    failed = np.isnan(zero.radius)
    assert failed.any() and (~failed).any()
    assert np.all(zero.rate[failed] == 0)
    assert np.all(np.isnan(nan.rate[failed]))
    np.testing.assert_array_equal(zero.rate[~failed], nan.rate[~failed])
    np.testing.assert_array_equal(zero.rate[~failed], mx.rate[~failed])
    n_radii = max(zero.rate.shape[1:])
    assert np.all(mx.radius[failed] == n_radii)
    expected = mx.spike_count[failed] / mx.occupancy[failed]
    np.testing.assert_allclose(mx.rate[failed], expected)


def test_silent_unit_gets_fallback(session2d):
    pos, _ = session2d
    res = adaptive_smooth_from_samples(pos, [np.empty((0, 2))], fs=FS, bin_size=5)
    assert np.all(res.rate == 0)
    res = adaptive_smooth_from_samples(pos, [np.empty((0, 2))], fs=FS, bin_size=5, fallback="nan")
    assert np.all(np.isnan(res.rate))


def test_single_unit_and_list_consistent(session2d):
    pos, spikes = session2d
    stacked = adaptive_smooth_from_samples(pos, spikes, fs=FS, bin_size=5)
    single = adaptive_smooth_from_samples(pos, spikes[0], fs=FS, bin_size=5)
    assert single.rate.shape == stacked.rate.shape[1:]
    _assert_same(single.rate, stacked.rate[0])


def test_1d_inputs_as_vectors():
    pos, spikes = _session(1, n=2000, seed=11)
    a = adaptive_smooth_from_samples(pos[:, 0], [s[:, 0] for s in spikes], fs=FS, bin_size=2)
    b = adaptive_smooth_from_samples(pos, spikes, fs=FS, bin_size=2)
    _assert_same(a.rate, b.rate)
    c = adaptive_smooth_from_samples(pos[:, 0], spikes[0][:, 0], fs=FS, bin_size=2)
    _assert_same(c.rate, b.rate[0])


def test_nan_samples_ignored(session2d):
    pos, spikes = session2d
    pos_nan = pos.copy()
    pos_nan[::17] = np.nan
    spk_nan = np.vstack([spikes[0], [[np.nan, np.nan]]])
    edges = [np.arange(0, 65, 5.0)] * 2
    a = adaptive_smooth_from_samples(pos_nan, spk_nan, fs=FS, edges=edges)
    b = adaptive_smooth_from_samples(pos[np.arange(len(pos)) % 17 != 0], spikes[0], fs=FS, edges=edges)
    _assert_same(a.rate, b.rate)


def test_alpha_matches_bnt_sample_units(session2d):
    """alpha (s) * fs = BNT alphaValue (samples); rate does not depend on fs otherwise."""
    pos, spikes = session2d
    a = adaptive_smooth_from_samples(pos, spikes, fs=FS, bin_size=5, alpha=200)
    b = adaptive_smooth_from_samples(pos, spikes, fs=2 * FS, bin_size=5, alpha=100)
    _assert_same(a.rate * 2, b.rate)


def test_uniform_rate_recovered():
    rng = np.random.default_rng(3)
    pos = rng.uniform(0, 100, size=(50000, 2))
    spk = pos[rng.random(len(pos)) < 0.1]  # 0.1 spikes/sample = 5 Hz at 50 Hz
    rate = adaptive_smooth_from_samples(pos, spk, fs=FS, bin_size=5).rate
    assert abs(rate.mean() - 5.0) < 0.3


@pytest.mark.parametrize(
    "kwargs,err",
    [
        (dict(fs=0, bin_size=5), "fs"),
        (dict(fs=FS, bin_size=5, alpha=-1), "alpha"),
        (dict(fs=FS, bin_size=5, fallback="bad"), "fallback"),
        (dict(fs=FS), "exactly one"),
        (dict(fs=FS, bin_size=5, edges=[np.arange(3.0)] * 2), "exactly one"),
        (dict(fs=FS, edges=[np.array([0, 1, 3.0])] * 2), "same width"),
        (dict(fs=FS, edges=[np.array([0, 1e-9, 1e-9])] * 2), "strictly increasing"),
        (dict(fs=FS, edges=[np.array([0, np.inf, np.inf])] * 2), "finite"),
        (dict(fs=FS, edges=[np.arange(5.0)]), "one 1D array"),
        (dict(fs=FS, bin_size=5, max_radius=0.5), "max_radius"),
    ],
)
def test_invalid_arguments(session2d, kwargs, err):
    pos, spikes = session2d
    with pytest.raises(ValueError, match=err):
        adaptive_smooth_from_samples(pos, spikes, **kwargs)


def test_shape_errors(session2d):
    pos, spikes = session2d
    with pytest.raises(ValueError, match="transpose"):
        adaptive_smooth_from_samples(pos.T, spikes, fs=FS, bin_size=5)
    with pytest.raises(ValueError, match="column"):
        adaptive_smooth_from_samples(pos, [s[:, :1] for s in spikes], fs=FS, bin_size=5)
    with pytest.raises(ValueError, match="no valid"):
        adaptive_smooth_from_samples(np.full((10, 2), np.nan), spikes, fs=FS, bin_size=5)


def test_chunked_matches_reference(session2d, monkeypatch):
    import neuro_py.tuning.smoothing as smoothing

    pos, spikes = session2d
    whole = adaptive_smooth_from_samples(pos, spikes, fs=FS, bin_size=5, alpha=200)
    # force chunks of a few bin centres, including a short last chunk
    n_radii = max(whole.rate.shape[1:])  # default radius: the largest bin count
    monkeypatch.setattr(smoothing, "_SAMPLE_CHUNK_BYTES",
                        7 * smoothing._SAMPLE_BYTES_PER_ELEMENT * n_radii)
    chunked = adaptive_smooth_from_samples(pos, spikes, fs=FS, bin_size=5, alpha=200)
    for u, spk in enumerate(spikes):
        ref, pdf = bnt_reference(pos, spk, 5, 1 / FS, 200 * FS)
        _assert_same(chunked.rate[u], ref)
        np.testing.assert_allclose(chunked.occupancy[u], pdf, rtol=1e-12)
    for a, b in zip(chunked[2:], whole[2:]):
        _assert_same(a, b)


def test_radii_beyond_full_coverage(session2d):
    pos, spikes = session2d
    # a large alpha makes bins pass only after their disk holds every sample
    kw = dict(fs=FS, bin_size=5, alpha=5e4)
    res = adaptive_smooth_from_samples(pos, spikes[:1], max_radius=200, **kw)
    ref = bnt_reference(pos, spikes[0], 5, 1 / FS, 5e4 * FS, n_radii=200)[0]
    _assert_same(res.rate[0], ref)
    late = np.nanmax(res.radius)
    assert late > 17  # beyond the ~17-bin diagonal of the 12 x 12 map
    # a huge maximum radius costs nothing extra and finds the same radii
    huge = adaptive_smooth_from_samples(pos, spikes[:1], max_radius=1e8, **kw)
    _assert_same(huge.rate[0], ref)
    _assert_same(huge.radius[0], res.radius[0])


def test_spikes_beyond_the_samples_count_towards_coverage():
    # both spikes are inside the disk of radius 3, which meets the criterion
    res = adaptive_smooth_from_samples(np.array([0.5]), np.array([0.5, 3.5]), fs=1,
                                       edges=np.array([0.0, 1.0]), alpha=4, max_radius=5)
    np.testing.assert_allclose(res.rate, [2.0])
    np.testing.assert_allclose(res.radius, [3.0])


def test_float32_edges_are_accepted(session2d):
    pos, spikes = session2d
    edges64 = [np.linspace(-5, 105, 34)] * 2  # steps of 10/3, inexact in float32
    edges32 = [e.astype(np.float32) for e in edges64]
    a = adaptive_smooth_from_samples(pos, spikes[:1], fs=FS, edges=edges64)
    b = adaptive_smooth_from_samples(pos, spikes[:1], fs=FS, edges=edges32)
    np.testing.assert_allclose(b.rate, a.rate, rtol=1e-5)
    with pytest.raises(ValueError, match="same width"):
        adaptive_smooth_from_samples(pos, spikes[:1], fs=FS,
                                     edges=[np.r_[edges32[0][:-1], np.float32(107)]] * 2)


def test_float32_grid_does_not_drift_with_the_origin():
    """Bin centres come from the whole span, not from the first bin's width."""
    rng = np.random.default_rng(0)
    rel = rng.uniform(0, 100, (3000, 1))
    spk = rng.normal(80, 2, (300, 1))
    grid = np.linspace(0, 100, 1001)
    ref = adaptive_smooth_from_samples(rel, spk, fs=50, edges=[grid], alpha=20)
    origin = 1000.0
    res = adaptive_smooth_from_samples(origin + rel, origin + spk, fs=50, alpha=20,
                                       edges=[(origin + grid).astype(np.float32)])
    np.testing.assert_array_equal(res.rate, ref.rate)
    np.testing.assert_array_equal(res.radius, ref.radius)


def test_edges_too_coarse_for_their_bins_are_rejected():
    pos = np.array([[1e5 + 50.0]])
    edges32 = (1e5 + np.linspace(0, 100, 1001)).astype(np.float32)
    with pytest.raises(ValueError, match="float64 edges"):
        adaptive_smooth_from_samples(pos, pos, fs=50, edges=[edges32])
    # unequal bins far from the origin are not mistaken for rounding
    for dtype in (np.float64, np.float32):
        edges = np.array([1e5, 1e5 + 0.25, 1e5 + 1.25], dtype=dtype)
        with pytest.raises(ValueError, match="same width|float64 edges"):
            adaptive_smooth_from_samples(pos, pos, fs=50, edges=[edges])
