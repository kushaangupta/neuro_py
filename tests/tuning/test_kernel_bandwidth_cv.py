"""Tests for kernel rate maps with cross-validated smoothing widths."""

import os

import nelpy as nel
import numpy as np
import pytest
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter

from neuro_py.tuning import maps
from neuro_py.tuning.maps import SpatialMap
from neuro_py.tuning.smoothing import kernel_bandwidth_cv, kernel_ratemap

FS = 50.0


# --------------------------------------------------------------- kernel_ratemap
def test_kernel_ratemap_without_smoothing_divides():
    counts = np.array([[0.0, 2.0, 3.0, 1.0], [4.0, 0.0, 0.0, 5.0]])
    occ = np.array([1.0, 2.0, 0.5, 0.0])
    rate = kernel_ratemap(counts, occ, sigma=[0.0, np.nan])
    # counts in a bin without dwell time are ignored
    np.testing.assert_allclose(rate, [[0, 1, 6, 0], [4, 0, 0, 0]])


def test_kernel_ratemap_recovers_constant_rate_under_uneven_sampling():
    rng = np.random.default_rng(0)
    occ = rng.exponential(1.0, size=(15, 12))
    occ[3:6, 4:9] = 0  # an unvisited hole
    rate = kernel_ratemap(2.5 * occ, occ, sigma=3.0, bin_size=1.5)
    reached = gaussian_filter(occ, 2.0) > 0
    np.testing.assert_allclose(rate[reached], 2.5)


def test_kernel_ratemap_matches_smoothing_counts_and_occupancy():
    rng = np.random.default_rng(1)
    occ = rng.uniform(0.5, 2.0, size=(9, 11))
    counts = rng.poisson(3.0, size=(2, 9, 11)).astype(float)
    sigma_bins = np.array([1.0, 0.5])  # sigma 2 with bins of 2 and 4
    expected = gaussian_filter(counts[1], sigma_bins) / gaussian_filter(occ, sigma_bins)
    rate = kernel_ratemap(counts, occ, sigma=[1.0, 2.0], bin_size=[2.0, 4.0])
    np.testing.assert_allclose(rate[1], expected)
    np.testing.assert_allclose(
        rate[0], kernel_ratemap(counts[0], occ, sigma=1.0, bin_size=[2.0, 4.0])
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(spike_counts=np.ones((2, 4)), occupancy=np.ones(5), sigma=1.0),
        dict(spike_counts=np.ones(4), occupancy=np.ones(4), sigma=-1.0),
        dict(spike_counts=np.ones(4), occupancy=np.ones(4), sigma=1.0, bin_size=0),
    ],
)
def test_kernel_ratemap_rejects_bad_input(kwargs):
    with pytest.raises(ValueError):
        kernel_ratemap(**kwargs)


# ---------------------------------------------------------- kernel_bandwidth_cv
def _folds_1d(rate, n_folds=10, seconds_per_bin=1.0, seed=0):
    rng = np.random.default_rng(seed)
    occ = np.full((n_folds, rate.size), seconds_per_bin)
    counts = rng.poisson(rate * occ)[:, None, :].astype(float)
    return counts, occ


def _naive_score(counts, occ, candidates, bin_size):
    """Literal leave-one-fold-out squared error, one unit, one candidate at a time."""
    score = np.zeros(len(candidates))
    for i, s in enumerate(candidates):
        for k in range(occ.shape[0]):
            train_occ = occ.sum(0) - occ[k]
            train_spk = counts.sum(0)[0] - counts[k, 0]
            lam = gaussian_filter(train_spk, s / bin_size) / gaussian_filter(
                train_occ, s / bin_size
            )
            seen = occ[k] > 0
            score[i] += np.sum(
                (lam[seen] * occ[k][seen] - counts[k, 0][seen]) ** 2 / occ[k][seen]
            )
    return score / occ.sum()


def test_cv_score_matches_naive_computation():
    x = np.arange(40)
    counts, occ = _folds_1d(1 + 8 * np.exp(-((x - 15) ** 2) / 18.0), n_folds=4)
    occ[1, 30:] = 0  # a fold that never visits part of the track
    counts[1, :, 30:] = 0
    candidates = [0.5, 2.0, 6.0]
    result = kernel_bandwidth_cv(counts, occ, bin_size=2.0, candidates=candidates)
    np.testing.assert_allclose(
        result.score[0], _naive_score(counts, occ, candidates, 2.0), rtol=1e-10
    )
    assert result.sigma[0] == candidates[int(np.argmin(result.score[0]))]


def test_cv_prefers_heavy_smoothing_for_flat_rate_and_light_for_narrow_field():
    x = np.arange(100)
    flat, occ = _folds_1d(np.full(100, 2.0))
    narrow, _ = _folds_1d(0.1 + 30 * np.exp(-((x - 50) ** 2) / (2 * 2.0**2)), seed=1)
    result = kernel_bandwidth_cv(np.concatenate([flat, narrow], axis=1), occ)
    assert result.sigma[0] > 20
    assert result.sigma[1] < 4


def test_cv_width_is_close_to_best_possible():
    # A field of known shape: the selected width's map error should be near the
    # smallest error over all candidate widths.
    x = np.arange(80)
    truth = 0.5 + 6 * np.exp(-((x - 40) ** 2) / (2 * 6.0**2))
    ratios = []
    for seed in range(10):
        counts, occ = _folds_1d(truth, seconds_per_bin=0.5, seed=seed)
        result = kernel_bandwidth_cv(counts, occ)
        total_counts, total_occ = counts.sum(0), occ.sum(0)
        errors = [
            np.mean((kernel_ratemap(total_counts, total_occ, s)[0] - truth) ** 2)
            for s in result.candidates
        ]
        chosen = np.mean(
            (kernel_ratemap(total_counts, total_occ, result.sigma)[0] - truth) ** 2
        )
        ratios.append(chosen / min(errors))
    assert np.median(ratios) < 1.3


def test_cv_silent_units_get_nan():
    counts, occ = _folds_1d(np.full(20, 1.0))
    counts = np.concatenate([counts, np.zeros_like(counts)], axis=1)
    sigma = kernel_bandwidth_cv(counts, occ).sigma
    assert np.isfinite(sigma[0]) and np.isnan(sigma[1])


def test_cv_default_candidates_span_bin_to_extent():
    counts, occ = _folds_1d(np.full(20, 1.0))
    cand = kernel_bandwidth_cv(counts, occ, bin_size=3.0).candidates
    assert cand[0] == pytest.approx(1.5) and cand[-1] == pytest.approx(60.0)


@pytest.mark.parametrize(
    "counts_shape, occ_shape",
    [((1, 1, 5), (1, 5)), ((3, 1, 5), (3, 6)), ((3, 5), (3, 5)), ((2, 1, 5), (3, 5))],
)
def test_cv_rejects_bad_shapes(counts_shape, occ_shape):
    with pytest.raises(ValueError):
        kernel_bandwidth_cv(np.ones(counts_shape), np.ones(occ_shape))


def test_cv_rejects_negative_occupancy():
    with pytest.raises(ValueError):
        kernel_bandwidth_cv(np.ones((2, 1, 3)), -np.ones((2, 3)))


# ------------------------------------------------------------------ SpatialMap
def _data(n_dims, n=30000, seed=0):
    rng = np.random.default_rng(seed)
    pos = np.empty((n_dims, n))
    p = np.full(n_dims, 50.0)
    for i, step in enumerate(rng.normal(0, 1.2, size=(n, n_dims))):
        p = np.abs(p + step)
        p = np.where(p > 100, 200 - p, p)
        pos[:, i] = p
    t = np.arange(n) / FS
    centre = np.full((n_dims, 1), 30.0)
    rates = [
        0.1 + 10 * np.exp(-((pos - centre) ** 2).sum(0) / (2 * 6**2)),
        np.full(n, 0.4),
        np.zeros(n),
    ]
    trains = []
    for r in rates:
        idx = np.repeat(np.arange(n), rng.poisson(r / FS))
        trains.append(np.sort(t[idx] + rng.uniform(0, 1 / FS, idx.size)))
    pos_asa = nel.AnalogSignalArray(data=pos, timestamps=t, fs=FS)
    return t, pos, pos_asa, nel.SpikeTrainArray(timestamps=trains, fs=20000)


@pytest.fixture(scope="module")
def data2d():
    return _data(2)


def _cv_map(pos_asa, st, **kwargs):
    kwargs = {"speed_thres": 0, "s_binsize": 4, "smooth_method": "gaussian_cv", **kwargs}
    return SpatialMap(pos_asa, st, **kwargs)


def test_spatialmap_cv_matches_functions(data2d):
    t, pos, pos_asa, st = data2d
    sm = _cv_map(pos_asa, st, dim_minmax=[[0, 100], [0, 100]], min_duration=0)
    sigma = sm.cv_sigma
    assert sigma is not None and sm.cv_result is not None
    assert sigma.shape == (3,)
    assert sigma[0] < sigma[1]  # place field is sharper than the flat unit
    assert np.isnan(sigma[2])
    edges = [sm.x_edges, sm.y_edges]
    counts = np.stack(
        [
            np.histogramdd(np.vstack([np.interp(s, t, p) for p in pos]).T, bins=edges)[0]
            for s in sm.st_run.data
        ]
    )
    expected = kernel_ratemap(counts, sm.tc.occupancy, sigma, bin_size=4)
    np.testing.assert_allclose(sm.tc.ratemap, expected, rtol=1e-10, atol=1e-12)


def test_spatialmap_cv_uses_given_folds_and_candidates(data2d):
    _, _, pos_asa, st = data2d
    sm = _cv_map(pos_asa, st, cv_folds=4, cv_sigmas=[3.0, 8.0, 30.0])
    assert sm.cv_result is not None
    np.testing.assert_array_equal(sm.cv_result.candidates, [3.0, 8.0, 30.0])
    assert set(sm.cv_result.sigma[:2]) <= {3.0, 8.0, 30.0}


@pytest.mark.parametrize("n_dims", [1, 2])
def test_spatialmap_cv_base_class_matches(n_dims, data2d):
    _, _, pos_asa, st = data2d if n_dims == 2 else _data(1)
    sm = _cv_map(pos_asa, st)
    mapper = sm.map_2d if n_dims == 2 else sm.map_1d
    tc, _ = mapper(use_base_class=True)
    np.testing.assert_allclose(tc.ratemap, sm.tc.ratemap)


def test_spatialmap_cv_3d_and_interpolated_dwell():
    _, _, pos_asa, st = _data(3, n=6000)
    sm = _cv_map(pos_asa, st, s_binsize=10, dim_minmax=[[0, 100]] * 3)
    assert sm.tc.ratemap.shape == (3, 10, 10, 10)
    assert np.isfinite(sm.cv_sigma[:2]).all()
    _, _, pos_asa, st = _data(2, n=6000)
    sm = _cv_map(pos_asa, st, interpolate_dwell=True)
    assert np.isfinite(sm.cv_sigma[:2]).all()


def test_spatialmap_cv_needs_spike_trains(data2d):
    t, _, pos_asa, _ = data2d
    signal = nel.AnalogSignalArray(data=np.ones((1, t.size)), timestamps=t, fs=FS)
    with pytest.raises(ValueError, match="gaussian_cv"):
        _cv_map(pos_asa, signal)


@pytest.mark.parametrize("folds", [1, 2.5, True])
def test_spatialmap_cv_rejects_bad_folds(folds, data2d):
    _, _, pos_asa, st = data2d
    with pytest.raises(ValueError, match="cv_folds"):
        _cv_map(pos_asa, st, cv_folds=folds)


def test_shuffles_reuse_observed_widths(data2d, monkeypatch):
    _, _, pos_asa, st = _data(2, n=6000)
    sm = _cv_map(pos_asa, st, n_shuff=3, parallel_shuff=False)
    observed = sm.cv_result
    assert observed is not None
    seen = []
    original = maps.SpatialMap._cv_spike_map

    def spy(self, *args, **kwargs):
        seen.append(args[-1]["sigma"])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(maps.SpatialMap, "_cv_spike_map", spy)
    sm.shuffle_spatial_information()
    assert len(seen) == 3
    for sigma in seen:
        np.testing.assert_array_equal(sigma, observed.sigma)
    assert sm.cv_result is observed
    assert sm._cv_sigma_fixed is None


def test_time_folds_split_running_time_evenly():
    support = nel.EpochArray([[0, 3], [10, 11], [20, 26]])
    folds = maps._time_folds(support, 5)
    np.testing.assert_allclose([f.duration for f in folds], 2.0)
    np.testing.assert_allclose(folds[1].data, [[2, 3], [10, 11]])
    np.testing.assert_allclose(folds[2].data, [[20, 22]])


def test_save_mat_file_records_cv_widths(tmp_path, data2d):
    _, _, pos_asa, st = data2d
    sm = _cv_map(pos_asa, st, speed_thres=1, place_field_min_size=10,
                 place_field_max_size=200)
    sm.find_fields()  # save_mat_file needs field masks
    basepath = str(tmp_path / "session")
    os.makedirs(basepath)
    sm.save_mat_file(basepath)
    out = loadmat(os.path.join(basepath, "session.ratemap.firingRateMap.mat"))
    frm = out["firingRateMap"]
    assert frm["smooth_method"][0, 0][0] == "gaussian_cv"
    np.testing.assert_allclose(np.ravel(frm["cv_sigma"][0, 0]), sm.cv_sigma)
