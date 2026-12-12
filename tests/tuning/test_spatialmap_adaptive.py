import os
import warnings

import nelpy as nel
import numpy as np
import pytest
from scipy.io import loadmat

from neuro_py.tuning import maps
from neuro_py.tuning.maps import SpatialMap
from neuro_py.tuning.smoothing import adaptive_smooth

FS = 50.0


def _walk(n_dims, n=30000, size=100.0, seed=0):
    """Smooth random walk inside a box, no gaps."""
    rng = np.random.default_rng(seed)
    steps = rng.normal(0, 1.2, size=(n_dims, n))
    pos = np.empty((n_dims, n))
    p = np.full(n_dims, size / 2)
    for i in range(n):
        p = p + steps[:, i]
        p = np.where(p < 0, -p, p)
        p = np.where(p > size, 2 * size - p, p)
        pos[:, i] = p
    return np.arange(n) / FS, pos


def _spikes(t, pos, seed=1):
    """Place-like units, one uniform low-rate unit, one silent unit."""
    rng = np.random.default_rng(seed)
    centres = [np.full(pos.shape[0], 30.0), np.full(pos.shape[0], 70.0)]
    rates = [0.1 + 10 * np.exp(-((pos - c[:, None]) ** 2).sum(0) / (2 * 10**2)) for c in centres]
    rates += [np.full(t.size, 0.3), np.zeros(t.size)]
    trains = []
    for r in rates:
        idx = np.repeat(np.arange(t.size), rng.poisson(r / FS))
        trains.append(np.sort(t[idx] + rng.uniform(0, 1 / FS, idx.size)))
    return trains


def _data(n_dims, seed=0):
    t, pos = _walk(n_dims, seed=seed)
    pos_asa = nel.AnalogSignalArray(data=pos, timestamps=t, fs=FS)
    st = nel.SpikeTrainArray(timestamps=_spikes(t, pos), fs=20000)
    return t, pos, pos_asa, st


def _expected(sm, t, pos, alpha=200.0, fallback="zero"):
    """Independent recomputation: histogram spike positions, then adaptive_smooth."""
    edges = [sm.x_edges] + ([sm.y_edges] if pos.shape[0] > 1 else [])
    if pos.shape[0] == 3:
        edges = [np.arange(0, 100 + 5.0, 5.0)] * 3
    counts = []
    for spk in sm.st_run.data:
        sp = np.vstack([np.interp(spk, t, p) for p in pos]).T
        counts.append(np.histogramdd(sp, bins=edges)[0])
    occ = sm.tc.occupancy
    # spikes in bins without sampled dwell are dropped; unvisited bins -> 0;
    # min_duration is not applied in adaptive mode
    counts = np.where(occ > 0, np.stack(counts), 0)
    return np.nan_to_num(adaptive_smooth(counts, occ, alpha=alpha, fallback=fallback))


@pytest.fixture(scope="module")
def data2d():
    return _data(2)


def test_adaptive_2d_matches_function(data2d):
    t, pos, pos_asa, st = data2d
    sm = SpatialMap(pos_asa, st, speed_thres=0, s_binsize=5, dim_minmax=[[0, 100], [0, 100]],
                    smooth_method="adaptive")
    np.testing.assert_allclose(sm.tc.ratemap, _expected(sm, t, pos), rtol=1e-12, atol=1e-12)


def test_adaptive_1d_matches_function():
    t, pos, pos_asa, st = _data(1)
    sm = SpatialMap(pos_asa, st, speed_thres=0, s_binsize=2, dim_minmax=[[0, 100]],
                    smooth_method="adaptive", adaptive_alpha=50, adaptive_fallback="max_radius")
    np.testing.assert_allclose(sm.tc.ratemap,
                               _expected(sm, t, pos, alpha=50, fallback="max_radius"),
                               rtol=1e-12, atol=1e-12)


def test_adaptive_3d_matches_function():
    t, pos, pos_asa, st = _data(3)
    sm = SpatialMap(pos_asa, st, speed_thres=0, s_binsize=5,
                    dim_minmax=[[0, 100], [0, 100], [0, 100]], smooth_method="adaptive")
    np.testing.assert_allclose(sm.tc.ratemap, _expected(sm, t, pos), rtol=1e-12, atol=1e-12)


def test_base_class_path_matches_original_path(data2d):
    _, _, pos_asa, st = data2d
    sm = SpatialMap(pos_asa, st, speed_thres=0, s_binsize=5, dim_minmax=[[0, 100], [0, 100]],
                    smooth_method="adaptive")
    tc_base, _ = sm.map_2d(use_base_class=True)
    np.testing.assert_allclose(tc_base.ratemap, sm.tc.ratemap, rtol=1e-12, atol=1e-12)


def test_gaussian_default_unchanged(data2d):
    _, _, pos_asa, st = data2d
    kw = dict(speed_thres=0, s_binsize=5, dim_minmax=[[0, 100], [0, 100]])
    default = SpatialMap(pos_asa, st, **kw)
    gauss = SpatialMap(pos_asa, st, smooth_method="gaussian", **kw)
    adaptive = SpatialMap(pos_asa, st, smooth_method="adaptive", **kw)
    np.testing.assert_array_equal(default.tc.ratemap, gauss.tc.ratemap)
    assert not np.allclose(default.tc.ratemap, adaptive.tc.ratemap)


def test_adaptive_ignores_min_duration(data2d):
    """Low-occupancy visited bins keep their pooled estimate instead of becoming holes."""
    _, _, pos_asa, st = data2d
    kw = dict(speed_thres=0, s_binsize=2.5, dim_minmax=[[0, 100], [0, 100]], smooth_method="adaptive")
    a = SpatialMap(pos_asa, st, min_duration=0.1, **kw)
    b = SpatialMap(pos_asa, st, min_duration=0, **kw)
    np.testing.assert_array_equal(a.tc.ratemap, b.tc.ratemap)
    low = (a.tc.occupancy > 0) & (a.tc.occupancy < 0.1)
    assert low.any()
    assert np.all(a.tc.ratemap[0][low] > 0)  # place-like unit has background rate > 0


def test_adaptive_ignores_tuning_curve_sigma(data2d):
    _, _, pos_asa, st = data2d
    kw = dict(speed_thres=0, s_binsize=5, dim_minmax=[[0, 100], [0, 100]], smooth_method="adaptive")
    a = SpatialMap(pos_asa, st, tuning_curve_sigma=0, **kw)
    b = SpatialMap(pos_asa, st, tuning_curve_sigma=10, **kw)
    np.testing.assert_array_equal(a.tc.ratemap, b.tc.ratemap)


def test_adaptive_reduces_information_of_uniform_unit(data2d):
    _, _, pos_asa, st = data2d
    kw = dict(speed_thres=0, s_binsize=2.5, dim_minmax=[[0, 100], [0, 100]])
    gauss = SpatialMap(pos_asa, st, tuning_curve_sigma=2.5, **kw).tc.spatial_information()
    adaptive = SpatialMap(pos_asa, st, smooth_method="adaptive", **kw).tc.spatial_information()
    assert adaptive[2] < gauss[2]  # uniform 0.3 Hz unit: less spurious information
    assert adaptive[3] == pytest.approx(0, abs=1e-9)  # silent unit


def test_shuffle_runs_and_disables_nested_threading(data2d, monkeypatch):
    _, _, pos_asa, st = data2d
    sm = SpatialMap(pos_asa, st, speed_thres=0, s_binsize=5, dim_minmax=[[0, 100], [0, 100]],
                    smooth_method="adaptive", n_shuff=10, parallel_shuff=False)
    pvals = sm.shuffle_spatial_information()
    assert pvals.shape == (st.n_units,)
    assert sm._adaptive_parallel is True

    # record the adaptive threading flag seen by each shuffled map; run the
    # joblib branch in-process so the spy sees the worker-side state
    seen = []
    original = SpatialMap.map_2d

    def spy(self, *args, **kwargs):
        seen.append(self._adaptive_parallel)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(SpatialMap, "map_2d", spy)
    monkeypatch.setattr(
        maps, "Parallel", lambda n_jobs: lambda calls: [f(*a, **k) for f, a, k in calls]
    )
    sm.n_shuff = 2
    sm.shuffle_spatial_information()
    sm.parallel_shuff = True
    sm.shuffle_spatial_information()
    assert seen == [True, True, False, False]
    assert sm._adaptive_parallel is True


@pytest.mark.parametrize("max_radius", [None, 6])
def test_save_mat_file_records_smoothing(data2d, tmp_path, max_radius):
    _, _, pos_asa, st = data2d
    sm = SpatialMap(pos_asa, st, speed_thres=1, s_binsize=5, dim_minmax=[[0, 100], [0, 100]],
                    smooth_method="adaptive", adaptive_alpha=100,
                    adaptive_max_radius=max_radius, adaptive_fallback="max_radius",
                    place_field_min_size=10, place_field_max_size=200)
    sm.find_fields()  # save_mat_file needs field masks
    basepath = str(tmp_path / "session")
    os.makedirs(basepath)
    sm.save_mat_file(basepath)
    out = loadmat(os.path.join(basepath, "session.ratemap.firingRateMap.mat"))["firingRateMap"]
    assert out["smooth_method"][0, 0][0] == "adaptive"
    assert np.asarray(out["adaptive_alpha"][0, 0]).item() == 100
    assert out["adaptive_fallback"][0, 0][0] == "max_radius"
    saved_radius = np.asarray(out["adaptive_max_radius"][0, 0]).item()
    if max_radius is None:
        assert np.isnan(saved_radius)  # MATLAB has no None; NaN means the default
    else:
        assert saved_radius == max_radius


def test_invalid_options(data2d):
    _, _, pos_asa, st = data2d
    with pytest.raises(ValueError, match="smooth_method"):
        SpatialMap(pos_asa, st, speed_thres=0, smooth_method="boxcar")
    analog = nel.AnalogSignalArray(data=np.random.rand(1, pos_asa.n_samples),
                                   timestamps=pos_asa.abscissa_vals, fs=FS)
    with pytest.raises(ValueError, match="spike trains"):
        SpatialMap(pos_asa, analog, speed_thres=0, smooth_method="adaptive")


def test_unequal_bins_warn(data2d):
    _, _, pos_asa, st = data2d
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        SpatialMap(pos_asa, st, speed_thres=0, s_binsize=[5, 2.5],
                   dim_minmax=[[0, 100], [0, 100]], smooth_method="adaptive")
    assert any("unequal bin sizes" in str(x.message) for x in w)


def test_adaptive_rejects_smooth_before_division(data2d):
    _, _, pos_asa, st = data2d
    with pytest.raises(ValueError, match="smooth_before_division"):
        SpatialMap(pos_asa, st, speed_thres=0, smooth_method="adaptive",
                   smooth_before_division=True)


def test_adaptive_with_interpolated_dwell(data2d):
    """interpolate_dwell feeds the path-based counts and dwell to adaptive_smooth."""
    _, _, pos_asa, st = data2d
    kw = dict(speed_thres=0, s_binsize=5, dim_minmax=[[0, 100], [0, 100]],
              smooth_method="adaptive", interpolate_dwell=True)
    sm = SpatialMap(pos_asa, st, **kw)
    occ, counts = maps._interpolated_spike_counts(
        sm.st_run, sm.pos[sm.run_epochs], [sm.x_edges, sm.y_edges]
    )
    np.testing.assert_allclose(sm.tc.occupancy, occ)
    np.testing.assert_allclose(
        sm.tc.ratemap, np.nan_to_num(adaptive_smooth(counts, occ)), rtol=1e-12, atol=1e-12
    )
    tc_base, _ = sm.map_2d(use_base_class=True)
    np.testing.assert_allclose(tc_base.ratemap, sm.tc.ratemap, rtol=1e-12, atol=1e-12)


# --------------------------------------------------------------- review fixes
def _jump_session():
    """Position samples that jump over the bin [10, 20) at every crossing.

    Samples alternate between x = 5 and x = 25 on a 1D track with 10 cm bins,
    so the middle bin never holds a position sample. Spikes are placed exactly
    halfway between samples, at interpolated x = 15.
    """
    n = 2000
    t = np.arange(n) / FS
    x = np.where(np.arange(n) % 2 == 0, 5.0, 25.0)
    pos = nel.AnalogSignalArray(data=x[None], timestamps=t, fs=FS)
    on_samples = t[::7] + 0.0
    midway = t[:-1][::5] + 0.5 / FS
    st = nel.SpikeTrainArray(timestamps=[np.sort(np.r_[on_samples, midway])], fs=20000)
    return pos, st, on_samples, midway


def test_spikes_without_sampled_dwell_are_dropped():
    pos, st, on_samples, _ = _jump_session()
    kw = dict(speed_thres=0, s_binsize=10, dim_minmax=[[0, 30]], smooth_method="adaptive",
              adaptive_alpha=1)
    sm = SpatialMap(pos, st, **kw)
    occ = sm.tc.occupancy
    assert occ[1] == 0
    only_sampled = SpatialMap(pos, nel.SpikeTrainArray(timestamps=[on_samples], fs=20000), **kw)
    np.testing.assert_allclose(sm.tc.ratemap, only_sampled.tc.ratemap)
    assert sm.tc.ratemap[0, 1] == 0


@pytest.mark.parametrize("n_dims", [1, 2])
@pytest.mark.parametrize(
    "kw",
    [
        dict(tuning_curve_sigma=0),
        dict(tuning_curve_sigma=10),
        dict(tuning_curve_sigma=10, smooth_before_division=True),
    ],
)
def test_gaussian_maps_drop_spikes_without_sampled_dwell(kw, n_dims):
    pos, st, on_samples, _ = _jump_session()
    if n_dims == 2:  # the same jumps on a 2D map one bin tall
        pos = nel.AnalogSignalArray(data=np.vstack([pos.data, np.full(pos.n_samples, 5.0)]),
                                    timestamps=pos.abscissa_vals, fs=FS)
    common = dict(speed_thres=0, s_binsize=10, min_duration=0,
                  dim_minmax=[[0, 30]] + [[0, 10]] * (n_dims - 1), **kw)
    sm = SpatialMap(pos, st, **common)
    assert np.ravel(sm.tc.occupancy)[1] == 0
    only_sampled = SpatialMap(pos, nel.SpikeTrainArray(timestamps=[on_samples], fs=20000),
                              **common)
    np.testing.assert_allclose(sm.tc.ratemap, only_sampled.tc.ratemap)
    for use_base_class in (False, True):
        mapper = sm.map_2d if n_dims == 2 else sm.map_1d
        tc, _ = mapper(use_base_class=use_base_class)
        np.testing.assert_allclose(tc.ratemap, only_sampled.tc.ratemap)


def test_interpolated_dwell_keeps_spikes_with_their_path_dwell():
    pos, st, on_samples, midway = _jump_session()
    sm = SpatialMap(pos, st, speed_thres=0, s_binsize=10, dim_minmax=[[0, 30]],
                    smooth_method="adaptive", adaptive_alpha=1, interpolate_dwell=True)
    occ = sm.tc.occupancy
    assert occ[1] > 0
    # alpha=1 stops every bin at radius 1, which pools the bin and its neighbours
    counts, _ = np.histogram(np.r_[np.interp(np.r_[on_samples, midway], pos.abscissa_vals,
                                             pos.data[0])], bins=[0, 10, 20, 30])
    assert counts[1] == midway.size
    expected = adaptive_smooth(counts.astype(float), occ, alpha=1)
    np.testing.assert_allclose(sm.tc.ratemap[0], expected, rtol=1e-9)


def test_nan_fallback_rejected_early(data2d):
    _, _, pos_asa, st = data2d
    with pytest.raises(ValueError, match="adaptive_smooth"):
        SpatialMap(pos_asa, st, speed_thres=0, smooth_method="adaptive", adaptive_fallback="nan")


def test_background_rate_floors_visited_bins_only(data2d):
    _, _, pos_asa, st = data2d
    kw = dict(speed_thres=0, s_binsize=5, dim_minmax=[[0, 120], [0, 120]],
              smooth_method="adaptive", adaptive_alpha=1e5)  # most bins fail
    plain = SpatialMap(pos_asa, st, **kw)
    floored = SpatialMap(pos_asa, st, minbgrate=0.5, **kw)
    occ = floored.tc.occupancy
    assert (occ == 0).any()
    # unvisited bins stay 0
    assert np.all(floored.tc.ratemap[:, occ == 0] == 0)
    # visited bins, including those that failed the criterion (0), get the floor
    failed = (plain.tc.ratemap == 0) & (occ > 0)
    assert failed.any()
    assert np.all(floored.tc.ratemap[failed] == 0.5)
    np.testing.assert_allclose(floored.tc.ratemap[:, occ > 0],
                               np.maximum(plain.tc.ratemap[:, occ > 0], 0.5))


def test_single_bin_map(data2d):
    _, _, pos_asa, st = data2d
    sm = SpatialMap(pos_asa, st, speed_thres=0, s_binsize=200, dim_minmax=[[0, 100], [0, 100]],
                    smooth_method="adaptive", adaptive_alpha=1)
    assert sm.tc.ratemap.shape == (4, 1, 1)
    rates = [s.size / sm.tc.occupancy.sum() for s in sm.st_run.data]
    np.testing.assert_allclose(sm.tc.ratemap[:, 0, 0], rates, rtol=1e-9)


# --------------------------------------------------- significance of flat maps
def _line_session(spike_trains, **kw):
    t = np.arange(101) / 50
    pos = nel.AnalogSignalArray(data=[np.linspace(0.1, 2.9, 101)], timestamps=t, fs=50)
    st = nel.SpikeTrainArray(timestamps=spike_trains, fs=20000)
    kw = {"s_binsize": 1, "dim_minmax": [[0, 3]], "speed_thres": 0, "n_shuff": 100,
          "parallel_shuff": False, **kw}
    return SpatialMap(pos, st, **kw)


def test_all_zero_adaptive_map_is_not_significant():
    # two spikes never meet the criterion, so the map is zero everywhere
    sm = _line_session([np.array([0.1, 0.2])], smooth_method="adaptive")
    np.testing.assert_array_equal(sm.ratemap, 0)
    np.random.seed(17)
    np.testing.assert_array_equal(sm.shuffle_spatial_information(), [1.0])
    assert np.isnan(sm.spatial_information_zscore).all()
    np.testing.assert_array_equal(sm.spatial_information(), [0.0])


@pytest.mark.parametrize("smooth_method", ["gaussian", "adaptive"])
def test_silent_unit_is_not_significant(smooth_method):
    active = np.sort(np.r_[np.linspace(0.1, 0.6, 40), np.linspace(1.5, 1.9, 5)])
    sm = _line_session([active, np.array([])], smooth_method=smooth_method,
                       s_binsize=0.5, adaptive_alpha=10)
    np.random.seed(1)
    p = sm.shuffle_spatial_information()
    assert p[1] == 1.0 and np.isnan(sm.spatial_information_zscore[1])
    assert p[0] < 1.0  # the active unit is still tested


def test_constant_nonzero_map_is_not_significant():
    # a single bin wide map: every visited bin has the same rate
    sm = _line_session([np.linspace(0.05, 1.95, 30)], s_binsize=3)
    np.random.seed(0)
    np.testing.assert_array_equal(sm.shuffle_spatial_information(), [1.0])


def test_map_metrics_and_shuffles_leave_occupancy_unchanged():
    _, _, pos_asa, st = _data(2)
    sm = SpatialMap(pos_asa, st, s_binsize=3, speed_thres=0, n_shuff=3,
                    parallel_shuff=False, dim_minmax=[[-10, 110], [-10, 110]])
    occupancy = sm.tc.occupancy.copy()
    assert (occupancy == 0).any()  # unvisited bins nelpy would overwrite
    for metric in (sm.spatial_information, sm.spatial_sparsity, sm.information_rate,
                   sm.spatial_selectivity):
        metric()
    sm.shuffle_spatial_information()
    np.testing.assert_array_equal(sm.tc.occupancy, occupancy)
    # same values as nelpy's own metric on a copy
    expected = nel.utils.spatial_information(sm.tc.ratemap.copy(), Pi=occupancy.copy())
    np.testing.assert_allclose(sm.spatial_information(), expected)


@pytest.mark.parametrize("n_dims", [1, 2])
@pytest.mark.parametrize(
    "kw",
    [
        dict(tuning_curve_sigma=3),
        dict(tuning_curve_sigma=3, smooth_before_division=True),
        dict(smooth_method="adaptive"),
    ],
)
def test_mapping_paths_agree_with_background_rate_and_dwell_mask(kw, n_dims):
    _, _, pos_asa, st = _data(n_dims)
    sm = SpatialMap(pos_asa, st, s_binsize=4, speed_thres=0, minbgrate=0.5,
                    min_duration=0.1, dim_minmax=[[-10, 110]] * n_dims, **kw)
    mapper = sm.map_2d if n_dims == 2 else sm.map_1d
    base, _ = mapper(use_base_class=True)
    np.testing.assert_allclose(sm.tc.ratemap, base.ratemap, rtol=1e-12, atol=1e-12)
    unvisited = np.broadcast_to(sm.tc.occupancy == 0, sm.tc.ratemap.shape)
    assert unvisited.any()
    if kw.get("tuning_curve_sigma") and not kw.get("smooth_before_division"):
        return  # smoothing after division spreads rates past the dwell mask
    np.testing.assert_array_equal(sm.tc.ratemap[unvisited], 0)  # floor, then mask


@pytest.mark.parametrize(
    "kw",
    [
        dict(tuning_curve_sigma=0),
        dict(tuning_curve_sigma=0.5),
        dict(tuning_curve_sigma=0.5, smooth_before_division=True),
        dict(smooth_method="adaptive"),
    ],
)
def test_silent_unit_with_background_rate_and_dwell_mask_is_not_significant(kw):
    """The background rate and dwell mask make a silent unit's map vary."""
    t = np.arange(0, 2.0, 1 / 300)
    # mostly in bin 0; a visit to bin 1 shorter than min_duration
    x = np.where((t > 1.0) & (t < 1.04), 1.5, 0.5)
    pos = nel.AnalogSignalArray(data=x[None], timestamps=t, fs=300)
    st = nel.SpikeTrainArray(
        timestamps=[np.array([0.3, 0.7, 1.3]), np.array([])], fs=20000
    )
    sm = SpatialMap(pos, st, s_binsize=1, dim_minmax=[[0, 2]], speed_thres=0,
                    minbgrate=0.1, min_duration=0.05, interpolate_dwell=True,
                    n_shuff=50, parallel_shuff=False, **kw)
    if "smooth_method" not in kw:  # the dwell mask makes the map vary
        assert np.ptp(sm.tc.ratemap[1][sm.tc.occupancy > 0]) > 0
    np.random.seed(0)
    p = sm.shuffle_spatial_information()
    assert p[1] == 1.0 and np.isnan(sm.spatial_information_zscore[1])
    assert sm.spatial_information()[1] == 0.0
    # the base-class path marks silent units too
    tc_base, _ = sm.map_1d(use_base_class=True)
    assert maps._spatial_information(tc_base)[1] == 0.0
