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


def _score_with_kernel_ratemap(counts, occ, candidates):
    """The CV score computed with kernel_ratemap of the pooled training folds."""
    n_folds = occ.shape[0]
    score = np.zeros((counts.shape[1], len(candidates)))
    for k in range(n_folds):
        train = np.arange(n_folds) != k
        seen = occ[k] > 0
        for i, s in enumerate(candidates):
            lam = kernel_ratemap(counts[train].sum(0), occ[train].sum(0), s)
            score[:, i] += np.sum(
                (lam[:, seen] * occ[k][seen] - counts[k][:, seen]) ** 2 / occ[k][seen],
                axis=1,
            )
    return score / occ.sum()


def test_cv_training_map_is_kernel_ratemap_of_pooled_folds():
    rng = np.random.default_rng(1)
    occ = rng.uniform(0.5, 1, (3, 12))
    occ[0, 5] = 0  # fold 0 never sampled bin 5 ...
    counts = rng.poisson(3 * occ)[:, None, :].astype(float)
    counts[0, 0, 5] = 9  # ... but has spikes there; folds 1 and 2 visited it
    cand = [0.0, 0.5, 1.0, 3.0]
    res = kernel_bandwidth_cv(counts, occ, candidates=cand)
    np.testing.assert_allclose(res.score, _score_with_kernel_ratemap(counts, occ, cand))


def test_cv_predicts_mean_rate_where_training_dwell_is_out_of_reach():
    occ = np.ones((2, 8))
    occ[0, 6:] = 0  # bins 6-7 visited only in fold 1
    counts = np.ones((2, 1, 8))
    counts[1, 0, 6:] = 4.0
    res = kernel_bandwidth_cv(counts, occ, candidates=[0.0])
    # held-out fold 1: bins 6-7 get fold 0's mean rate (1 Hz), not 0
    fold1 = np.sum((1.0 - counts[1, 0, :6]) ** 2) + 2 * (1.0 - 4.0) ** 2
    fold0 = 0.0  # fold 1 predicts fold 0's bins 0-5 exactly
    np.testing.assert_allclose(res.score[0, 0], (fold0 + fold1) / occ.sum())
    as_zero = _score_with_kernel_ratemap(counts, occ, [0.0])[0, 0]
    assert as_zero > res.score[0, 0]


def test_cv_ignores_spikes_in_bins_without_dwell():
    rng = np.random.default_rng(2)
    occ = rng.uniform(0.5, 1, (4, 10))
    occ[:, 3] = 0  # no fold sampled bin 3
    counts = rng.poisson(2 * occ)[:, None, :].astype(float)
    base = kernel_bandwidth_cv(counts, occ, candidates=[0.5, 1, 3]).score
    counts[2, 0, 3] = 7  # e.g. a spike placed there by interpolation
    np.testing.assert_array_equal(
        kernel_bandwidth_cv(counts, occ, candidates=[0.5, 1, 3]).score, base
    )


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


def _spy_on_shuffle_widths(monkeypatch):
    seen = []
    original = maps.SpatialMap._cv_spike_map

    def spy(self, *args, **kwargs):
        seen.append(args[-1]["sigma"])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(maps.SpatialMap, "_cv_spike_map", spy)
    return seen


def test_shuffles_refit_widths_by_default(monkeypatch):
    _, _, pos_asa, st = _data(2, n=6000)
    sm = _cv_map(pos_asa, st, n_shuff=3, parallel_shuff=False)
    observed = sm.cv_result
    assert observed is not None and sm.cv_shuffle == "refit"
    seen = _spy_on_shuffle_widths(monkeypatch)
    sm.shuffle_spatial_information()
    assert seen == [None, None, None]  # every shuffle cross-validates again
    np.testing.assert_array_equal(sm.cv_result.sigma, observed.sigma)


def test_shuffles_can_reuse_observed_widths(monkeypatch):
    _, _, pos_asa, st = _data(2, n=6000)
    sm = _cv_map(pos_asa, st, n_shuff=3, parallel_shuff=False, cv_shuffle="fixed")
    observed = sm.cv_result
    assert observed is not None
    seen = _spy_on_shuffle_widths(monkeypatch)
    sm.shuffle_spatial_information()
    assert len(seen) == 3
    for sigma in seen:
        np.testing.assert_array_equal(sigma, observed.sigma)
    np.testing.assert_array_equal(sm.cv_result.sigma, observed.sigma)
    assert sm._cv_sigma_fixed is None


def test_rejects_unknown_cv_shuffle(data2d):
    _, _, pos_asa, st = data2d
    with pytest.raises(ValueError, match="cv_shuffle"):
        _cv_map(pos_asa, st, cv_shuffle="frozen")


@pytest.mark.parametrize("n_dims", [1, 2])
def test_remap_keeps_widths_with_their_map(n_dims, tmp_path, monkeypatch):
    t, pos, pos_asa, st = _data(n_dims, n=6000)
    sm = _cv_map(pos_asa, st, n_shuff=2, parallel_shuff=False, cv_shuffle="fixed",
                 speed_thres=1, place_field_min_size=10, place_field_max_size=200)
    observed, stored = sm.cv_result, sm.tc.ratemap.copy()
    assert observed is not None
    # the same path with its samples rolled: a different map with different widths
    other = nel.AnalogSignalArray(data=np.roll(pos, 2500, axis=1), timestamps=t, fs=FS)
    mapper = sm.map_2d if n_dims == 2 else sm.map_1d
    tc_other, _ = mapper(pos=other)
    other_result = maps.cv_result_of(tc_other)
    assert other_result is not None
    assert not np.array_equal(
        np.nan_to_num(other_result.sigma), np.nan_to_num(observed.sigma)
    )
    # the stored map keeps its own widths for shuffles and export
    np.testing.assert_array_equal(sm.tc.ratemap, stored)
    np.testing.assert_array_equal(sm.cv_result.sigma, observed.sigma)
    seen = _spy_on_shuffle_widths(monkeypatch)
    sm.shuffle_spatial_information()
    for sigma in seen:
        np.testing.assert_array_equal(sigma, observed.sigma)
    if n_dims == 1:
        return  # save_mat_file supports 2D maps only
    sm.find_fields()
    basepath = str(tmp_path / "session")
    os.makedirs(basepath)
    sm.save_mat_file(basepath)
    frm = loadmat(os.path.join(basepath, "session.ratemap.firingRateMap.mat"))[
        "firingRateMap"
    ]
    np.testing.assert_array_equal(np.ravel(frm["cv_sigma"][0, 0]), observed.sigma)
    assert frm["cv_shuffle"][0, 0][0] == "fixed"


def test_binner_keeps_latest_cv_result(data2d):
    _, _, pos_asa, st = data2d
    binner = maps.NDimensionalBinner()
    edges = [np.arange(0, 104, 4.0)] * 2
    tc, _, _ = binner.create_nd_tuning_curve(
        st, pos_asa, edges, smooth_method="gaussian_cv"
    )
    assert binner.cv_result is not None
    np.testing.assert_array_equal(maps.cv_result_of(tc).sigma, binner.cv_result.sigma)


def test_fold_cuts_split_running_time_evenly():
    support = nel.EpochArray([[0, 3], [10, 11], [20, 26]])
    cuts = maps._fold_cuts(support, 5)
    # 2 s of running time per fold; a cut on an interval boundary moves to
    # the start of the next interval
    np.testing.assert_allclose(cuts, [2, 20, 22, 24])
    times = np.array([0, 1.999, 2.0, 3.0, 10.5, 11.0, 20.0, 25.9])
    np.testing.assert_array_equal(maps._fold_of(times, cuts), [0, 0, 1, 1, 1, 1, 2, 4])


def _boundary_session():
    """A 1D session with a tracking gap, a gap in the support and spikes on cuts."""
    t = np.arange(0, 20, 1 / FS)
    x = 50 + 40 * np.sin(2 * np.pi * t / 7)
    x[(t > 6) & (t < 6.5)] = np.nan  # tracking gap inside an epoch
    pos = nel.AnalogSignalArray(data=x[None], timestamps=t, fs=FS)
    pos = pos[nel.EpochArray([[0, 11.0], [12.0, 20.0]])]
    rng = np.random.default_rng(3)
    # cuts mid-segment, in the tracking gap, on a sample, twice in the support
    # gap (an empty fold) and on a sample
    cuts = np.array([4.01, 6.25, 10.0, 11.2, 11.8, 15.0])
    trains = [
        np.sort(np.r_[rng.uniform(0, 20, 400), 4.01, 10.0, 15.0]),
        np.array([4.01, 15.0]),
    ]
    st = nel.SpikeTrainArray(timestamps=trains, fs=20000, support=pos.support)
    return pos, st[pos.support], cuts


@pytest.mark.parametrize("interpolate_dwell", [False, True])
def test_folds_add_up_to_full_map_per_bin(interpolate_dwell):
    pos, st, cuts = _boundary_session()
    binner = maps.NDimensionalBinner()
    edges = [np.arange(0, 102, 2.0)]
    occ, counts = binner._occupancy_and_counts(st, pos, edges, interpolate_dwell)
    fold_occ, fold_counts = binner._fold_occupancy_and_counts(
        st, pos, edges, interpolate_dwell, cuts
    )
    assert fold_occ.shape == (7, 50) and fold_counts.shape == (7, 2, 50)
    np.testing.assert_allclose(fold_occ.sum(axis=0), occ, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(fold_counts.sum(axis=0), counts)
    # spikes exactly on a cut go to the later fold
    np.testing.assert_array_equal(fold_counts[:, 1].sum(axis=1), [0, 1, 0, 0, 0, 0, 1])
    # the fold inside the support gap is empty
    assert fold_occ[4].sum() == 0 and fold_counts[4].sum() == 0


@pytest.mark.parametrize("interpolate_dwell", [False, True])
def test_spatialmap_folds_keep_every_spike(interpolate_dwell, monkeypatch):
    _, _, pos_asa, st = _data(2, n=6000)
    captured = {}
    original = maps.kernel_bandwidth_cv

    def spy(counts, occ, *args, **kwargs):
        captured["counts"], captured["occ"] = counts, occ
        return original(counts, occ, *args, **kwargs)

    monkeypatch.setattr(maps, "kernel_bandwidth_cv", spy)
    sm = _cv_map(pos_asa, st, interpolate_dwell=interpolate_dwell)
    occ, counts = sm._occupancy_and_counts(
        sm.st_run, sm.pos[sm.run_epochs], [sm.x_edges, sm.y_edges], interpolate_dwell
    )
    np.testing.assert_allclose(captured["occ"].sum(axis=0), occ, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(captured["counts"].sum(axis=0), counts)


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


# ------------------------------------------------------------ unit identity
def _with_unit_ids(st, ids):
    return nel.SpikeTrainArray(timestamps=list(st.data), fs=st.fs, unit_ids=ids,
                               support=st.support)


@pytest.mark.parametrize("n_dims", [1, 2, 3])
@pytest.mark.parametrize("smooth_method", ["gaussian", "gaussian_cv"])
def test_tuning_curves_keep_spike_train_unit_ids(n_dims, smooth_method):
    _, _, pos_asa, st = _data(n_dims, n=3000)
    st = _with_unit_ids(st, [42, 7, 103])
    sm = _cv_map(pos_asa, st, smooth_method=smooth_method, s_binsize=10,
                 dim_minmax=[[0, 100]] * n_dims)
    assert list(sm.tc.unit_ids) == [42, 7, 103]


def test_cv_widths_follow_unit_selection_and_order():
    _, _, pos_asa, st = _data(1, n=3000)
    st = _with_unit_ids(st, [42, 7, 103])
    sm = _cv_map(pos_asa, st, cv_sigmas=[1.0, 5.0, 20.0], s_binsize=10)
    sigma, score = sm.cv_sigma, sm.cv_result.score
    assert sigma[0] != sigma[1]  # distinguishable widths
    reordered = sm._unit_subset([7, 42, 103])
    np.testing.assert_array_equal(reordered.cv_sigma, sigma[[1, 0, 2]])
    np.testing.assert_array_equal(reordered.cv_result.score, score[[1, 0, 2]])
    np.testing.assert_array_equal(reordered.cv_result.candidates, [1.0, 5.0, 20.0])
    single = sm._unit_subset([7])
    np.testing.assert_array_equal(single.cv_sigma, sigma[[1]])


def test_reordering_units_keeps_fixed_width_shuffle_pvalues():
    _, _, pos_asa, st = _data(1, n=3000)
    st = _with_unit_ids(st, [42, 7, 103])
    sm = _cv_map(pos_asa, st, cv_sigmas=[1.0, 5.0, 20.0], s_binsize=10,
                 cv_shuffle="fixed", n_shuff=30, parallel_shuff=False)
    np.random.seed(3)
    p = sm.shuffle_spatial_information()
    reordered = sm._unit_subset([7, 42, 103])
    np.random.seed(3)
    np.testing.assert_array_equal(reordered.shuffle_spatial_information(), p[[1, 0, 2]])
    single = sm._unit_subset([7])
    np.random.seed(3)
    np.testing.assert_array_equal(single.shuffle_spatial_information(), p[[1]])


# ---------------------------------------------------------------- empty data
@pytest.mark.parametrize("n_dims", [1, 2, 3])
@pytest.mark.parametrize("case", ["no running", "no spikes while running"])
def test_cv_handles_empty_running_data(case, n_dims):
    t, _, pos_asa, st = _data(n_dims, n=3000)
    kw = dict(s_binsize=10, dim_minmax=[[0, 100]] * n_dims)
    if case == "no running":
        kw["speed_thres"] = 1e9
    else:
        st = nel.SpikeTrainArray(timestamps=[np.array([t[-1] + 5.0])] * 2, fs=20000)
    sm = _cv_map(pos_asa, st, **kw)
    gauss = _cv_map(pos_asa, st, smooth_method="gaussian", **kw)
    np.testing.assert_array_equal(sm.tc.ratemap, 0)
    assert sm.tc.ratemap.shape == gauss.tc.ratemap.shape
    assert np.isnan(sm.cv_sigma).all()


def test_cv_with_some_silent_units_keeps_the_others():
    _, _, pos_asa, st = _data(2, n=3000)
    sm = _cv_map(pos_asa, st)  # unit 3 is silent
    assert np.isfinite(sm.cv_sigma[:2]).all() and np.isnan(sm.cv_sigma[2])
    np.testing.assert_array_equal(sm.tc.ratemap[2], 0)


# ------------------------------------------------------ degenerate CV inputs
def test_cv_needs_two_folds_with_dwell():
    with pytest.raises(ValueError, match="at least 2"):
        kernel_bandwidth_cv([[[1, 3]], [[0, 0]]], [[1, 1], [0, 0]], candidates=[0.5, 1, 2])
    # nothing to choose when no unit fired: NaN widths, no error
    res = kernel_bandwidth_cv(np.zeros((2, 1, 2)), [[1, 1], [0, 0]], candidates=[1, 2])
    assert np.isnan(res.sigma).all()


def test_spatialmap_cv_with_dwell_in_one_block_raises():
    t, pos, pos_asa, st = _data(1, n=3000)
    # the map's extent is only visited in the first block of time
    x = np.where(t < t[-1] / 10, 5.0, 500.0)
    pos_asa = nel.AnalogSignalArray(data=x[None], timestamps=t, fs=FS)
    with pytest.raises(ValueError, match="at least 2"):
        _cv_map(pos_asa, st, s_binsize=2, dim_minmax=[[0, 10]])


@pytest.mark.parametrize(
    "counts, occupancy, match",
    [
        ([1, 0, 1], [1, np.nan, 1], "occupancy"),
        ([1, 0, 1], [1, -0.5, 1], "occupancy"),
        ([1, np.nan, 1], [1, 1, 1], "spike_counts"),
        ([1, -1, 1], [1, 1, 1], "spike_counts"),
    ],
)
def test_kernel_ratemap_rejects_invalid_numbers(counts, occupancy, match):
    with pytest.raises(ValueError, match=match):
        kernel_ratemap(counts, occupancy, sigma=1)


@pytest.mark.parametrize(
    "counts, occupancy, match",
    [
        ([[[1, np.nan]], [[1, 2]]], [[1, 1], [1, 1]], "fold_spike_counts"),
        ([[[1, -2]], [[1, 2]]], [[1, 1], [1, 1]], "fold_spike_counts"),
        ([[[1, 2]], [[1, 2]]], [[1, np.inf], [1, 1]], "fold_occupancy"),
    ],
)
def test_cv_rejects_invalid_numbers(counts, occupancy, match):
    with pytest.raises(ValueError, match=match):
        kernel_bandwidth_cv(counts, occupancy, candidates=[1, 2])


# ------------------------------------------- matches counts-first Gaussian maps
@pytest.mark.parametrize("n_dims", [1, 2])
@pytest.mark.parametrize("interpolate_dwell", [False, True])
def test_cv_with_one_width_matches_counts_first_gaussian(n_dims, interpolate_dwell):
    _, _, pos_asa, st = _data(n_dims, n=6000)
    kw = dict(s_binsize=4, interpolate_dwell=interpolate_dwell, minbgrate=0.2,
              min_duration=0.05, dim_minmax=[[0, 100]] * n_dims)
    cv = _cv_map(pos_asa, st, cv_sigmas=[6.0], **kw)
    gauss = _cv_map(pos_asa, st, smooth_method="gaussian", tuning_curve_sigma=6.0,
                    smooth_before_division=True, **kw)
    np.testing.assert_array_equal(cv.cv_sigma[:2], 6.0)
    np.testing.assert_allclose(cv.tc.ratemap, gauss.tc.ratemap, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("cv_shuffle", ["fixed", "refit"])
def test_reordering_the_curve_in_place_keeps_shuffles_with_their_neuron(cv_shuffle):
    _, _, pos_asa, st = _data(1, n=3000)
    st = _with_unit_ids(st, [42, 7, 103])
    sm = _cv_map(pos_asa, st, cv_sigmas=[1.0, 5.0, 20.0], s_binsize=10,
                 cv_shuffle=cv_shuffle, n_shuff=30, parallel_shuff=False)
    np.random.seed(3)
    p = sm.shuffle_spatial_information()
    z = sm.spatial_information_zscore
    sm.tc.reorder_units_by_ids([7, 42, 103], inplace=True)
    # stored results follow the curve's new order
    np.testing.assert_array_equal(sm.spatial_information_pvalues, p[[1, 0, 2]])
    np.testing.assert_array_equal(sm.spatial_information_zscore, z[[1, 0, 2]])
    np.random.seed(3)
    np.testing.assert_array_equal(sm.shuffle_spatial_information(), p[[1, 0, 2]])


@pytest.mark.parametrize("n_dims", [1, 2, 3])
def test_unit_selection_keeps_every_per_unit_result(n_dims):
    _, _, pos_asa, st = _data(n_dims, n=3000)
    st = _with_unit_ids(st, [42, 7, 103])
    sm = _cv_map(pos_asa, st, s_binsize=10, dim_minmax=[[0, 100]] * n_dims,
                 n_shuff=20, parallel_shuff=False)
    np.random.seed(1)
    p = sm.shuffle_spatial_information()
    sub = sm._unit_subset([103, 42])
    assert list(sub.tc.unit_ids) == [103, 42]
    assert list(sub.st.unit_ids) == [103, 42]
    np.testing.assert_array_equal(sub.tc.ratemap, sm.tc.ratemap[[2, 0]])
    np.testing.assert_array_equal(sub.cv_sigma, sm.cv_sigma[[2, 0]])
    np.testing.assert_array_equal(sub.spatial_information_pvalues, p[[2, 0]])
    np.testing.assert_array_equal(
        sub.spatial_information_zscore, sm.spatial_information_zscore[[2, 0]]
    )
    np.random.seed(1)
    np.testing.assert_array_equal(sub.shuffle_spatial_information(), p[[2, 0]])
    with pytest.raises(ValueError, match="not in the map"):
        sm._unit_subset([5])


def test_unit_selection_keeps_field_results():
    _, _, pos_asa, st = _data(1, n=3000)
    sm = _cv_map(pos_asa, st, s_binsize=2, place_field_min_size=4)
    sm.find_fields()
    assert len(sm.tc.field_width) == 3
    sub = sm._unit_subset([2])
    np.testing.assert_array_equal(sub.tc.field_width, sm.tc.field_width[[1]])
    np.testing.assert_array_equal(sub.tc.field_mask, sm.tc.field_mask[[1]])


@pytest.mark.parametrize("n_dims", [1, 2])
def test_cv_results_while_iterating_units(n_dims):
    _, _, pos_asa, st = _data(n_dims, n=3000)
    sm = _cv_map(pos_asa, st, s_binsize=10, dim_minmax=[[0, 100]] * n_dims)
    sigma = [maps.cv_result_of(tc).sigma for tc in sm]
    np.testing.assert_array_equal(np.concatenate(sigma), sm.cv_sigma)


def test_shuffles_refuse_a_map_whose_units_left_the_spike_train():
    _, _, pos_asa, st = _data(1, n=3000)
    sm = _cv_map(pos_asa, st, s_binsize=10, n_shuff=5, parallel_shuff=False)
    sm.st = _with_unit_ids(st, [11, 12, 13])
    with pytest.raises(ValueError, match="not in the spike train"):
        sm.shuffle_spatial_information()


def test_cv_raises_when_scores_overflow():
    counts = np.array([[[1e200, 0.0]], [[0.0, 1e200]]])
    with pytest.raises(FloatingPointError, match="not finite"):
        kernel_bandwidth_cv(counts, [[1, 1], [1, 1]], candidates=[0.5, 1])
