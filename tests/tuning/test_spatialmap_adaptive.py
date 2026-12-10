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
    # unvisited bins -> 0; min_duration is not applied in adaptive mode
    return np.nan_to_num(adaptive_smooth(np.stack(counts), occ, alpha=alpha, fallback=fallback))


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
                    smooth_method="adaptive", adaptive_alpha=50, adaptive_fallback="nan")
    np.testing.assert_allclose(sm.tc.ratemap, _expected(sm, t, pos, alpha=50, fallback="nan"),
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


def test_save_mat_file_records_smoothing(data2d, tmp_path):
    _, _, pos_asa, st = data2d
    sm = SpatialMap(pos_asa, st, speed_thres=1, s_binsize=5, dim_minmax=[[0, 100], [0, 100]],
                    smooth_method="adaptive", adaptive_alpha=100,
                    place_field_min_size=10, place_field_max_size=200)
    sm.find_fields()  # save_mat_file needs field masks
    basepath = str(tmp_path / "session")
    os.makedirs(basepath)
    sm.save_mat_file(basepath)
    out = loadmat(os.path.join(basepath, "session.ratemap.firingRateMap.mat"))["firingRateMap"]
    assert out["smooth_method"][0, 0][0] == "adaptive"
    assert np.asarray(out["adaptive_alpha"][0, 0]).item() == 100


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
