import copy
import logging
import multiprocessing
import os
import warnings
from typing import Any, List, Optional, Union

import nelpy as nel
import numpy as np
from joblib import Parallel, delayed
from numpy.typing import NDArray
from scipy.io import savemat
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import pdist
from scipy.stats import binned_statistic_dd
from typing_extensions import override

from neuro_py.stats.stats import get_significant_events
from neuro_py.tuning import fields
from neuro_py.tuning.smoothing import (
    KernelBandwidthCVResult,
    adaptive_smooth,
    kernel_bandwidth_cv,
    kernel_ratemap,
)


_DEFAULT_MIN_DURATION_S = 0.05


def _mask_low_dwell(
    ratemap: NDArray[Any], occupancy: NDArray[Any], min_duration: float
) -> None:
    # A sampling rate inferred from timestamps can put an equal dwell time
    # just below the cutoff due to floating-point roundoff.
    ratemap[:, occupancy < min_duration * (1 - 1e-9)] = 0


def _map_metric(tc: Any, name: str) -> NDArray[np.float64]:
    """A nelpy map metric (e.g. ``"spatial_information"``) computed on copies.

    nelpy's metrics replace zero occupancy with machine epsilon in the array
    they are given, which is the tuning curve's own occupancy.
    """
    ratemap = np.array(tc.ratemap, dtype=np.float64, copy=True)
    occupancy = np.array(tc.occupancy, dtype=np.float64, copy=True)
    return getattr(nel.utils, name)(ratemap=ratemap, Pi=occupancy)


def _constant_maps(tc: Any) -> NDArray[np.bool_]:
    """Units whose rate is the same in every visited bin, including all-zero maps."""
    rate = np.asarray(tc.ratemap, dtype=np.float64)
    rate = rate.reshape(rate.shape[0], -1)
    visited = np.asarray(tc.occupancy).reshape(-1) > 0
    rate = rate[:, visited]
    if rate.shape[1] == 0:
        return np.ones(rate.shape[0], dtype=bool)
    return np.all(rate == rate[:, :1], axis=1)


def _unit_ids_of(tc: Any) -> List[Any]:
    """A tuning curve's unit IDs as a list.

    nelpy stores a scalar ID on the single-unit curves it yields while
    iterating, and its ``unit_ids`` property then fails.
    """
    ids = tc._unit_ids if hasattr(tc, "_unit_ids") else tc.unit_ids
    return np.atleast_1d(ids).tolist()


def _mark_silent_units(tc: Any, silent: NDArray[np.bool_]) -> None:
    """Record which units had no spikes in their map, by unit ID."""
    ids = np.array(_unit_ids_of(tc))
    setattr(tc, "_silent_unit_ids", tuple(ids[silent].tolist()))


def _silent_units(tc: Any) -> NDArray[np.bool_]:
    """Units recorded by ``_mark_silent_units``, in ``tc``'s current order."""
    ids = getattr(tc, "_silent_unit_ids", ())
    return np.isin(_unit_ids_of(tc), ids)


def _uninformative_maps(tc: Any) -> NDArray[np.bool_]:
    """Units whose map cannot carry spatial information.

    Either no spike entered the map (a background rate and dwell mask can
    still make such a map vary), or the rate is the same in every visited
    bin.
    """
    return _silent_units(tc) | _constant_maps(tc)


def _spatial_information(tc: Any) -> NDArray[np.float64]:
    """Spatial information (bits/spike) without changing ``tc``.

    Maps without spikes or constant over the visited bins carry no
    information; they get exactly 0 rather than what nelpy computes from the
    background rate, the dwell mask or rounding error.
    """
    info = _map_metric(tc, "spatial_information")
    info[_uninformative_maps(tc)] = 0.0
    return info


def _flat_spatial_bins(
    positions: NDArray[np.float64],
    bin_edges: List[NDArray[Any]],
    shape: tuple[int, ...],
) -> NDArray[np.intp]:
    """Find flat bin indices, using -1 for out-of-bounds positions."""
    indices = []
    in_bounds = np.ones(positions.shape[0], dtype=bool)
    for values, edges in zip(positions.T, bin_edges):
        index = np.searchsorted(edges, values, side="right") - 1
        index[values == edges[-1]] = len(edges) - 2
        indices.append(index)
        in_bounds &= (index >= 0) & (index < len(edges) - 1)
    flat = np.ravel_multi_index(indices, shape, mode="clip")
    flat[~in_bounds] = -1
    return flat


def _interpolated_spike_counts(
    st: nel.SpikeTrainArray,
    pos: Union[nel.AnalogSignalArray, nel.PositionArray],
    bin_edges: List[NDArray[Any]],
    fold_cuts: Optional[NDArray[np.float64]] = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Bin dwell times and spikes along the same piecewise-linear path.

    With ``fold_cuts`` (increasing times), the path is also split at each cut
    and the maps are returned per fold, with a leading fold axis: fold ``k``
    holds time from ``fold_cuts[k - 1]`` to ``fold_cuts[k]``. A spike exactly
    on a cut belongs to the later fold. The folds add up to the full maps.
    """
    shape = tuple(len(edges) - 1 for edges in bin_edges)
    cuts = np.empty(0) if fold_cuts is None else np.asarray(fold_cuts, float)
    n_folds = cuts.size + 1
    occupancy = np.zeros((n_folds, *shape))
    counts = np.zeros((n_folds, st.data.shape[0], *shape))

    def result() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        if fold_cuts is None:
            return occupancy[0], counts[0]
        return occupancy, counts

    if pos.isempty or occupancy.size == 0:
        return result()

    valid = np.isfinite(pos.data).all(axis=0)
    times = pos.abscissa_vals[valid]
    coordinates = pos.data[:, valid].T.astype(np.float64, copy=False)
    epoch_starts, epoch_stops = pos.support.merge().data.T
    starts = np.searchsorted(times, epoch_starts)
    # Nelpy can retain the position sample at an epoch's right endpoint.
    stops = np.searchsorted(times, epoch_stops, side="right")
    # Both dwell time and spikes require two samples within the same epoch.
    epochs = stops - starts >= 2
    starts, stops = starts[epochs], stops[epochs]
    if not starts.size:
        return result()

    pairs = np.arange(times.size - 1)
    epoch = np.searchsorted(starts, pairs, side="right") - 1
    inside_epoch = (epoch >= 0) & (pairs + 1 < stops[epoch])
    segments = np.flatnonzero(inside_epoch & (np.diff(times) > 0))
    if not segments.size:
        return result()
    begin = coordinates[segments]
    end = coordinates[segments + 1]
    delta = end - begin

    # Split each segment at its bin-edge crossings, measured as fractions of
    # the segment's elapsed time. Binning subsegment midpoints assigns each
    # subsegment's entire duration to the bin it traverses.
    segment_ids = np.arange(segments.size)
    ids = [segment_ids, segment_ids]
    fractions = [np.zeros(segments.size), np.ones(segments.size)]
    fraction_tol = 4 * np.finfo(np.float64).eps
    for axis, edges in enumerate(bin_edges):
        low = np.minimum(begin[:, axis], end[:, axis])
        high = np.maximum(begin[:, axis], end[:, axis])
        first_edge = np.searchsorted(edges, low, side="right")
        last_edge = np.searchsorted(edges, high, side="left")
        n_crossings = np.maximum(last_edge - first_edge, 0)
        crossed = np.repeat(segment_ids, n_crossings)
        offsets = np.cumsum(n_crossings) - n_crossings
        edge_ids = first_edge[crossed] + np.arange(crossed.size) - offsets[crossed]
        crossing = (edges[edge_ids] - begin[crossed, axis]) / delta[crossed, axis]
        interior = (crossing > fraction_tol) & (crossing < 1 - fraction_tol)
        ids.append(crossed[interior])
        fractions.append(crossing[interior])
    if cuts.size:
        # split segments where they cross a fold boundary
        t0, t1 = times[segments], times[segments + 1]
        first_cut = np.searchsorted(cuts, t0, side="right")
        n_cuts = np.searchsorted(cuts, t1, side="left") - first_cut
        n_cuts = np.maximum(n_cuts, 0)
        crossed = np.repeat(segment_ids, n_cuts)
        offsets = np.cumsum(n_cuts) - n_cuts
        cut_ids = first_cut[crossed] + np.arange(crossed.size) - offsets[crossed]
        crossing = (cuts[cut_ids] - t0[crossed]) / (t1 - t0)[crossed]
        ids.append(crossed)
        fractions.append(crossing)

    ids_flat = np.concatenate(ids)
    fractions_flat = np.concatenate(fractions)
    order = np.lexsort((fractions_flat, ids_flat))
    ids_flat, fractions_flat = ids_flat[order], fractions_flat[order]
    # Separate axes can yield slightly different fractions for the same
    # corner crossing. Merge them to avoid assigning dwell to a sliver bin.
    distinct = np.r_[
        True,
        (ids_flat[1:] != ids_flat[:-1]) | (np.diff(fractions_flat) > fraction_tol),
    ]
    ids_flat, fractions_flat = ids_flat[distinct], fractions_flat[distinct]
    within_segment = ids_flat[1:] == ids_flat[:-1]
    subsegments = ids_flat[:-1][within_segment]
    left = fractions_flat[:-1][within_segment]
    right = fractions_flat[1:][within_segment]
    midpoints = left + (right - left) / 2
    bins = _flat_spatial_bins(
        begin[subsegments] + delta[subsegments] * midpoints[:, None], bin_edges, shape
    )
    first_times = times[segments[subsegments]]
    last_times = times[segments[subsegments] + 1]
    elapsed = last_times - first_times
    n_bins = int(np.prod(shape))
    fold_bins = bins
    if cuts.size:
        middle = first_times + midpoints * elapsed
        fold_bins = np.where(bins >= 0, _fold_of(middle, cuts) * n_bins + bins, -1)
    in_bounds = fold_bins >= 0
    occupancy = (
        np.bincount(
            fold_bins[in_bounds],
            weights=((right - left) * elapsed)[in_bounds],
            minlength=occupancy.size,
        )
        .astype(np.float64, copy=False)
        .reshape(occupancy.shape)
    )

    if not st.isempty:
        # Use the dwell partition for spikes too. At an exact crossing a
        # spike belongs to the following interval, or to the preceding one
        # at the end of the observed path.
        subsegment_starts = first_times + left * elapsed
        subsegment_stops = np.where(
            right == 1, last_times, first_times + right * elapsed
        )
        for unit, spikes in enumerate(st.data):
            interval = np.searchsorted(subsegment_starts, spikes, side="right") - 1
            on_path = (interval >= 0) & (spikes <= subsegment_stops[interval])
            spike_bins = bins[interval[on_path]]
            if cuts.size:
                # fold by the spike's own time, so a spike on a cut is in the later fold
                folds = _fold_of(spikes[on_path], cuts)
                spike_bins = np.where(spike_bins >= 0, folds * n_bins + spike_bins, -1)
            counts[:, unit] = np.bincount(
                spike_bins[spike_bins >= 0], minlength=occupancy.size
            ).reshape(occupancy.shape)

    return result()


def _spike_counts_to_rates(
    counts: NDArray[np.float64],
    occupancy: NDArray[np.float64],
    bin_edges: List[NDArray[Any]],
    sigma: NDArray[Any] | None,
    mode: str,
) -> None:
    # A spike can interpolate into a bin with no sampled dwell. Drop such
    # counts: their time is missing from the occupancy, and smoothing would
    # spread them into bins with measured dwell.
    counts[:, occupancy == 0] = 0
    denominator = occupancy
    if occupancy.size and sigma is not None and np.any(sigma > 0):
        bin_widths = [(edges[-1] - edges[0]) / (len(edges) - 1) for edges in bin_edges]
        sigma_bins = tuple(sigma / bin_widths)
        denominator = gaussian_filter(occupancy, sigma=sigma_bins, mode=mode)
        gaussian_filter(counts, sigma=(0, *sigma_bins), mode=mode, output=counts)
        counts[:, denominator == 0] = 0
    np.divide(counts, denominator, where=denominator != 0, out=counts)


def _apply_background_rate(
    ratemap: NDArray[Any],
    occupancy: NDArray[Any],
    minbgrate: Union[int, float],
    smooth_method: str,
) -> None:
    """Raise rates below ``minbgrate`` to it, in place.

    Adaptive maps have no estimate in unvisited bins, which stay 0.
    """
    low = ratemap < minbgrate
    if smooth_method == "adaptive":
        low &= occupancy > 0
    ratemap[low] = minbgrate


def _finish_ratemap(
    ratemap: NDArray[Any],
    occupancy: NDArray[Any],
    minbgrate: Union[int, float],
    min_duration: float,
    smooth_method: str,
) -> NDArray[np.bool_]:
    """Apply the background rate, then the minimum dwell time, in place.

    Every mapping path uses this, so they agree. Adaptive maps pool data over
    a disk, so low-occupancy bins keep their estimate (unvisited bins are
    already 0) and ``min_duration`` is not applied.

    Returns the units whose map was all zero before the background rate,
    i.e. no spike entered the map.
    """
    silent = ~ratemap.reshape(ratemap.shape[0], -1).any(axis=1)
    _apply_background_rate(ratemap, occupancy, minbgrate, smooth_method)
    if smooth_method != "adaptive":
        _mask_low_dwell(ratemap, occupancy, min_duration)
    return silent


_SPATIALMAP_FALLBACKS = ("zero", "max_radius")


def _check_adaptive_fallback(fallback: Any) -> None:
    if fallback not in _SPATIALMAP_FALLBACKS:
        raise ValueError(
            "adaptive_fallback must be 'zero' or 'max_radius' in SpatialMap, got "
            f"{fallback!r}; use neuro_py.tuning.smoothing.adaptive_smooth "
            "directly to keep NaN in bins that never meet the criterion"
        )


_SMOOTH_METHODS = ("gaussian", "adaptive", "gaussian_cv")


def _check_smooth_method(smooth_method: str, smooth_before_division: bool) -> None:
    """Validate the smoothing method and its combination with other options."""
    if smooth_method not in _SMOOTH_METHODS:
        raise ValueError(
            "smooth_method must be 'gaussian', 'adaptive' or 'gaussian_cv', "
            f"got {smooth_method!r}"
        )
    if smooth_method == "adaptive" and smooth_before_division:
        raise ValueError(
            "smooth_before_division cannot be combined with smooth_method='adaptive', "
            "which already smooths spike counts and occupancy separately"
        )


def _fold_cuts(support: nel.EpochArray, n_folds: int) -> NDArray[np.float64]:
    """Times that split ``support`` into ``n_folds`` consecutive pieces of equal
    total duration (``n_folds - 1`` increasing times)."""
    intervals = None if support.isempty else support.merge().data
    if intervals is None or intervals.size == 0:
        return np.full(n_folds - 1, np.inf)
    cumulative = np.r_[0.0, np.cumsum(intervals[:, 1] - intervals[:, 0])]
    targets = cumulative[-1] * np.arange(1, n_folds) / n_folds
    # a target on an interval boundary cuts at the start of the next interval
    which = np.clip(np.searchsorted(cumulative, targets, side="right") - 1, 0,
                    len(intervals) - 1)
    return intervals[which, 0] + targets - cumulative[which]


def _fold_of(times: NDArray[Any], cuts: NDArray[np.float64]) -> NDArray[np.intp]:
    """Fold index of each time; a time exactly on a cut belongs to the later fold."""
    return np.searchsorted(cuts, times, side="right")


def _check_spike_train(st_data: Any, smooth_method: str) -> nel.SpikeTrainArray:
    if not isinstance(st_data, nel.core._eventarray.SpikeTrainArray):
        raise ValueError(
            f"smooth_method={smooth_method!r} requires spike trains "
            "(nelpy.SpikeTrainArray), not analog signals"
        )
    return st_data


def _unit_kwargs(st_data: Any, n_units: int) -> dict[str, Any]:
    """Unit IDs and labels of ``st_data``, for the tuning curve built from it."""
    ids = getattr(st_data, "unit_ids", None)
    if ids is None or len(ids) != n_units:
        return {}
    kwargs: dict[str, Any] = {"unit_ids": list(ids)}
    labels = getattr(st_data, "unit_labels", None)
    if labels is not None and len(labels) == n_units:
        kwargs["unit_labels"] = list(labels)
    return kwargs


def _attach_cv_result(tc: Any, result: Optional[KernelBandwidthCVResult]) -> None:
    """Store a cross-validation result on the tuning curve it produced.

    Rows are keyed by unit ID, so `cv_result_of` stays right after nelpy
    selects or reorders the curve's units.
    """
    ids = tuple(_unit_ids_of(tc))
    attached = None if result is None else (ids, result)
    setattr(tc, "_cv_result_by_unit", attached)


def cv_result_of(tc: Any) -> Optional[KernelBandwidthCVResult]:
    """Cross-validation result of a ``gaussian_cv`` tuning curve, in its unit order.

    Returns None for other tuning curves, or if the curve holds units that
    the result does not cover.
    """
    attached = getattr(tc, "_cv_result_by_unit", None)
    if attached is None:
        return None
    ids, result = attached
    row = {unit: i for i, unit in enumerate(ids)}
    try:
        rows = [row[unit] for unit in _unit_ids_of(tc)]
    except KeyError:
        return None
    return KernelBandwidthCVResult(
        result.sigma[rows], result.candidates, result.score[rows]
    )


class NDimensionalBinner:
    """
    Base class for N-dimensional binning of data (point process or continuous)
    over arbitrary dimensions.

    This class provides low-level functionality to create N-dimensional tuning curves
    by binning spike train or continuous data along multiple spatial or behavioral dimensions.
    """

    cv_result: Optional[KernelBandwidthCVResult] = None

    def __init__(self):
        pass

    def create_nd_tuning_curve(
        self,
        st_data: Union[nel.SpikeTrainArray, nel.AnalogSignalArray],
        pos_data: Union[nel.AnalogSignalArray, nel.PositionArray],
        bin_edges: List[NDArray[Any]],
        min_duration: float = _DEFAULT_MIN_DURATION_S,
        minbgrate: Union[int, float] = 0,
        tuning_curve_sigma: Optional[
            Union[int, float, List[Union[int, float]], NDArray[Any]]
        ] = None,
        smooth_mode: str = "reflect",
        smooth_before_division: bool = False,
        interpolate_dwell: bool = False,
        smooth_method: str = "gaussian",
        adaptive_kwargs: Optional[dict[str, Any]] = None,
        cv_kwargs: Optional[dict[str, Any]] = None,
    ) -> tuple[Any, NDArray[Any], NDArray[Any]]:
        """
        Create an N-dimensional tuning curve from spike and position data.

        Parameters
        ----------
        st_data : object
            Spike train data (nelpy.SpikeTrainArray or nelpy.AnalogSignalArray).
        pos_data : object
            Position data (nelpy.AnalogSignalArray or nelpy.PositionArray).
        bin_edges : List[np.ndarray]
            List of bin edges for each dimension.
        min_duration : float, optional
            Minimum unsmoothed occupancy per bin, in seconds. Default is 0.05.
            Not applied with ``smooth_method="adaptive"``.
        minbgrate : Union[int, float], optional
            Minimum background firing rate. Default is 0.
        tuning_curve_sigma : Optional[Union[int, float, List[Union[int, float]], np.ndarray]], optional
            Sigma for smoothing. Can be a single value (used for all dimensions)
            or an array/list with sigma values for each dimension. Default is None (no smoothing).
        smooth_mode : str, optional
            Smoothing mode. Default is "reflect".
        smooth_before_division : bool, optional
            For spike trains, smooth spike counts and occupancy separately before
            dividing to obtain firing rates. Default is False.
        interpolate_dwell : bool, optional
            For spike trains, allocate dwell time and spikes along the same
            linear path between position samples. By default, estimate occupancy
            by binning the position samples. The returned occupancy and minimum
            duration use unsmoothed dwell time for either estimate.
        smooth_method : str, optional
            "gaussian" (default) smooths with ``tuning_curve_sigma``;
            "adaptive" applies adaptive smoothing (Skaggs et al., 1996) to the spike-count
            and occupancy maps (see `neuro_py.tuning.smoothing.adaptive_smooth`)
            and ignores ``tuning_curve_sigma``. Adaptive smoothing supports up
            to 3 dimensions, needs spike trains and cannot be combined with
            ``smooth_before_division``. "gaussian_cv" smooths spike counts and
            occupancy before division with a width chosen for each unit by
            cross-validation (see `neuro_py.tuning.smoothing.kernel_bandwidth_cv`)
            and ignores ``tuning_curve_sigma``; it needs spike trains. The
            result is stored in ``cv_result`` and on the returned tuning
            curve (read it with `cv_result_of`).
        adaptive_kwargs : dict, optional
            Keyword arguments for ``adaptive_smooth`` (``alpha``, ``max_radius``,
            ``fallback``, ``parallel``) when ``smooth_method="adaptive"``.
        cv_kwargs : dict, optional
            Options for ``smooth_method="gaussian_cv"``: ``n_folds`` (default
            10 contiguous blocks of time), ``candidates`` (widths to compare, in
            position units) and ``sigma`` (use these widths, one per unit,
            instead of cross-validating).

        Notes
        -----
        max_gap is not used here; position continuity should be enforced by
        the caller (for example, SpatialMap narrows run_epochs using its
        own `max_gap` attribute).

        Returns
        -------
        tuple
            A tuple containing (tuning_curve, occupancy, ratemap)
        """
        # Determine number of dimensions
        n_dims = len(bin_edges)

        if n_dims != pos_data.n_signals:
            raise ValueError(
                f"Number of bin_edges ({n_dims}) must match position dimensions ({pos_data.n_signals})"
            )

        sigma_array = None
        if tuning_curve_sigma is not None:
            sigma_array = np.asarray(tuning_curve_sigma)
            if sigma_array.ndim != 0 and len(sigma_array) != n_dims:
                raise ValueError(
                    f"Length of tuning_curve_sigma array ({len(sigma_array)}) must match "
                    f"number of dimensions ({n_dims})"
                )

        _check_smooth_method(smooth_method, smooth_before_division)

        smooth_spikes = False
        cv_result = None
        if smooth_method == "adaptive":
            occupancy, ratemap = self._adaptive_spike_map(
                st_data, pos_data, bin_edges, interpolate_dwell, adaptive_kwargs
            )
        elif smooth_method == "gaussian_cv":
            occupancy, ratemap, cv_result = self._cv_spike_map(
                st_data, pos_data, bin_edges, interpolate_dwell, smooth_mode, cv_kwargs
            )
        elif (smooth_before_division or interpolate_dwell) and isinstance(
            st_data, nel.core._eventarray.SpikeTrainArray
        ):
            occupancy, ratemap = self._compute_spike_map(
                st_data,
                pos_data,
                bin_edges,
                interpolate_dwell,
                sigma_array if smooth_before_division else None,
                smooth_mode,
            )
            smooth_spikes = smooth_before_division
        else:
            occupancy = self._compute_occupancy_nd(pos_data, bin_edges)
            ratemap = self._compute_ratemap_nd(st_data, pos_data, occupancy, bin_edges)

        silent = _finish_ratemap(
            ratemap, occupancy, minbgrate, min_duration, smooth_method
        )

        # Create appropriate tuning curve object based on dimensions
        if n_dims == 1:
            tc = nel.TuningCurve1D(
                ratemap=ratemap,
                extmin=bin_edges[0][0],
                extmax=bin_edges[0][-1],
                **_unit_kwargs(st_data, ratemap.shape[0]),
            )
        elif n_dims == 2:
            tc = nel.TuningCurve2D(
                ratemap=ratemap,
                ext_xmin=bin_edges[0][0],
                ext_ymin=bin_edges[1][0],
                ext_xmax=bin_edges[0][-1],
                ext_ymax=bin_edges[1][-1],
                ext_ny=len(bin_edges[1]) - 1,
                ext_nx=len(bin_edges[0]) - 1,
                **_unit_kwargs(st_data, ratemap.shape[0]),
            )
        else:
            # For N-dimensional (N > 2), use nelpy's TuningCurveND class
            # Calculate extents for each dimension
            ext_min = [bin_edges[i][0] for i in range(n_dims)]
            ext_max = [bin_edges[i][-1] for i in range(n_dims)]
            tc = nel.TuningCurveND(
                ratemap=ratemap,
                ext_min=ext_min,
                ext_max=ext_max,
                **_unit_kwargs(st_data, ratemap.shape[0]),
            )

        tc._occupancy = occupancy
        _mark_silent_units(tc, silent)
        if smooth_method == "gaussian_cv":
            # the widths travel with the map they produced
            _attach_cv_result(tc, cv_result)
            self._store_cv_result(cv_result)

        # Apply smoothing if requested
        if (
            smooth_method == "gaussian"
            and not smooth_spikes
            and sigma_array is not None
            and np.any(sigma_array > 0)
            and hasattr(tc, "smooth")
        ):
            sigma = sigma_array.item() if sigma_array.ndim == 0 else sigma_array
            tc.smooth(sigma=sigma, inplace=True, mode=smooth_mode)

        return tc, occupancy, ratemap

    def _compute_occupancy_nd(
        self,
        pos_data: Union[nel.AnalogSignalArray, nel.PositionArray],
        bin_edges: List[NDArray[Any]],
    ) -> NDArray[Any]:
        """
        Compute N-dimensional occupancy.

        Parameters
        ----------
        pos_data : object
            Position data.
        bin_edges : List[np.ndarray]
            Bin edges for each dimension.

        Returns
        -------
        np.ndarray
            N-dimensional occupancy array.
        """
        n_dims = len(bin_edges)

        if n_dims == 1:
            occupancy, _ = np.histogram(pos_data.data[0, :], bins=bin_edges[0])
        elif n_dims == 2:
            occupancy, _, _ = np.histogram2d(
                pos_data.data[0, :],
                pos_data.data[1, :],
                bins=(bin_edges[0], bin_edges[1]),
            )
        else:
            # For N-dimensional histograms
            occupancy, _ = np.histogramdd(
                pos_data.data.T,  # Transpose to get (n_samples, n_dims)
                bins=bin_edges,
            )

        return occupancy / pos_data.fs

    def _compute_spike_map(
        self,
        st_data: nel.SpikeTrainArray,
        pos_data: Union[nel.AnalogSignalArray, nel.PositionArray],
        bin_edges: List[NDArray[Any]],
        interpolate_dwell: bool,
        sigma: NDArray[Any] | None,
        mode: str,
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        if interpolate_dwell:
            occupancy, ratemap = _interpolated_spike_counts(
                st_data, pos_data, bin_edges
            )
            _spike_counts_to_rates(ratemap, occupancy, bin_edges, sigma, mode)
        else:
            occupancy = self._compute_occupancy_nd(pos_data, bin_edges)
            ratemap = self._compute_ratemap_nd(
                st_data, pos_data, occupancy, bin_edges, sigma, mode
            )
        return occupancy, ratemap

    def _adaptive_spike_map(
        self,
        st_data: Union[nel.SpikeTrainArray, nel.AnalogSignalArray],
        pos_data: Union[nel.AnalogSignalArray, nel.PositionArray],
        bin_edges: List[NDArray[Any]],
        interpolate_dwell: bool,
        adaptive_kwargs: Optional[dict[str, Any]] = None,
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        """Occupancy and adaptively smoothed rates (Hz) for N-dimensional bins."""
        spikes = _check_spike_train(st_data, "adaptive")
        occupancy, counts = self._occupancy_and_counts(
            spikes, pos_data, bin_edges, interpolate_dwell
        )
        return occupancy, self._adaptive_ratemap(
            spikes, counts, occupancy, adaptive_kwargs
        )

    def _occupancy_and_counts(
        self,
        st_data: nel.SpikeTrainArray,
        pos_data: Union[nel.AnalogSignalArray, nel.PositionArray],
        bin_edges: List[NDArray[Any]],
        interpolate_dwell: bool,
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        """Unsmoothed dwell time (s) and spike counts for N-dimensional bins."""
        if interpolate_dwell:
            return _interpolated_spike_counts(st_data, pos_data, bin_edges)
        shape = tuple(len(edges) - 1 for edges in bin_edges)
        if pos_data.isempty:
            return np.zeros(shape), np.zeros((st_data.n_units, *shape))
        occupancy = self._compute_occupancy_nd(pos_data, bin_edges)
        counts = self._compute_ratemap_nd(
            st_data, pos_data, occupancy, bin_edges, normalize=False
        )
        return occupancy, counts

    def _cv_spike_map(
        self,
        st_data: Union[nel.SpikeTrainArray, nel.AnalogSignalArray],
        pos_data: Union[nel.AnalogSignalArray, nel.PositionArray],
        bin_edges: List[NDArray[Any]],
        interpolate_dwell: bool,
        mode: str,
        cv_kwargs: Optional[dict[str, Any]] = None,
    ) -> tuple[NDArray[Any], NDArray[Any], Optional[KernelBandwidthCVResult]]:
        """Occupancy, kernel rate maps (Hz) and cross-validation result.

        The widths are chosen from contiguous blocks of ``pos_data``'s support,
        unless ``cv_kwargs["sigma"]`` gives them (the result is then None).
        Position samples, spikes and interpolated path pieces are assigned to
        blocks by time after interpolating over the whole recording, so the
        blocks add up to the full maps.
        """
        spikes = _check_spike_train(st_data, "gaussian_cv")
        options = dict(cv_kwargs or {})
        n_folds = options.get("n_folds", 10)
        occupancy, counts = self._occupancy_and_counts(
            spikes, pos_data, bin_edges, interpolate_dwell
        )
        bin_size = [(edges[-1] - edges[0]) / (len(edges) - 1) for edges in bin_edges]
        sigma = options.get("sigma")
        result = None
        if sigma is None:
            fold_occupancy, fold_counts = self._fold_occupancy_and_counts(
                spikes,
                pos_data,
                bin_edges,
                interpolate_dwell,
                _fold_cuts(pos_data.support, n_folds),
            )
            result = kernel_bandwidth_cv(
                fold_counts, fold_occupancy, bin_size, options.get("candidates"), mode
            )
            sigma = result.sigma
        ratemap = kernel_ratemap(counts, occupancy, sigma, bin_size, mode)
        return occupancy, ratemap, result

    def _fold_occupancy_and_counts(
        self,
        st_data: nel.SpikeTrainArray,
        pos_data: Union[nel.AnalogSignalArray, nel.PositionArray],
        bin_edges: List[NDArray[Any]],
        interpolate_dwell: bool,
        cuts: NDArray[np.float64],
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        """Dwell time (s) and spike counts per block of time between ``cuts``.

        Shapes ``(n_folds, *shape)`` and ``(n_folds, n_units, *shape)``; summed
        over blocks they equal ``_occupancy_and_counts``.
        """
        if interpolate_dwell:
            return _interpolated_spike_counts(st_data, pos_data, bin_edges, cuts)
        shape = tuple(len(edges) - 1 for edges in bin_edges)
        n_folds, n_bins = cuts.size + 1, int(np.prod(shape))
        occupancy = np.zeros((n_folds, *shape))
        counts = np.zeros((n_folds, st_data.n_units, *shape))
        if pos_data.isempty:
            return occupancy, counts

        def binned(values: NDArray[Any], times: NDArray[Any]) -> NDArray[Any]:
            flat = _flat_spatial_bins(values, bin_edges, shape)
            keep = flat >= 0
            index = _fold_of(times[keep], cuts) * n_bins + flat[keep]
            return np.bincount(index, minlength=n_folds * n_bins)

        data = np.asarray(pos_data.data, dtype=np.float64)
        ts = pos_data.abscissa_vals
        occupancy = binned(data.T, ts).reshape(occupancy.shape) / pos_data.fs
        # spike positions interpolated over the whole recording, as in the full map
        valid = ~np.isnan(data).any(axis=0)
        if st_data.isempty:  # nelpy can hold None for units without spikes here
            return occupancy, counts
        for unit, spikes in enumerate(st_data.data):
            positions = np.column_stack(
                [
                    np.interp(spikes, ts[valid], d[valid], left=np.nan, right=np.nan)
                    for d in data
                ]
            )
            counts[:, unit] = binned(positions, spikes).reshape((n_folds, *shape))
        return occupancy, counts

    def _store_cv_result(self, result: Optional[KernelBandwidthCVResult]) -> None:
        """Keep the latest cross-validation result on the binner (``cv_result``)."""
        if result is not None:
            self.cv_result = result

    @staticmethod
    def _adaptive_ratemap(
        st_data: Union[nel.SpikeTrainArray, nel.AnalogSignalArray],
        counts: NDArray[Any],
        occupancy: NDArray[Any],
        adaptive_kwargs: Optional[dict[str, Any]] = None,
    ) -> NDArray[Any]:
        """Adaptively smooth spike counts into rates (Hz); unvisited bins -> 0."""
        _check_spike_train(st_data, "adaptive")
        kwargs = dict(adaptive_kwargs or {})
        _check_adaptive_fallback(kwargs.get("fallback", "zero"))
        # Spike positions are interpolated between position samples, so a spike
        # can land in a bin without sampled dwell. Its time is missing from the
        # occupancy, so drop it rather than let it inflate neighbouring bins
        # (interpolate_dwell=True gives such bins their dwell along the path).
        counts = np.where(occupancy > 0, counts, 0.0)
        # With fallback "zero" or "max_radius", only unvisited bins are NaN.
        rate = adaptive_smooth(counts, occupancy, **kwargs)
        return np.nan_to_num(np.asarray(rate), nan=0.0)

    def _compute_ratemap_nd(
        self,
        st_data: Union[nel.SpikeTrainArray, nel.AnalogSignalArray],
        pos_data: Union[nel.AnalogSignalArray, nel.PositionArray],
        occupancy: NDArray[Any],
        bin_edges: List[NDArray[Any]],
        sigma: NDArray[Any] | None = None,
        mode: str = "reflect",
        normalize: bool = True,
    ) -> NDArray[Any]:
        """
        Compute N-dimensional ratemap.

        Parameters
        ----------
        st_data : Union[nel.SpikeTrainArray, nel.AnalogSignalArray]
            Spike train data.
        pos_data : Union[nel.AnalogSignalArray, nel.PositionArray]
            Position data.
        occupancy : np.ndarray
            Occupancy array.
        bin_edges : List[np.ndarray]
            Bin edges for each dimension.
        sigma : np.ndarray or None, optional
            Gaussian widths in position units for smoothing before division.
        mode : str, optional
            Boundary mode for Gaussian smoothing.
        normalize : bool, optional
            If False, return spike counts per bin instead of rates (spike
            trains only). Default True.

        Notes
        -----
        This implementation assumes the caller has ensured continuity of
        position timestamps (for example by intersecting run epochs with
        contiguous position segments). Interpolation is performed with
        numpy.interp(..., left=np.nan, right=np.nan).

        Returns
        -------
        np.ndarray
            N-dimensional ratemap.
        """
        n_dims = len(bin_edges)

        # Initialize ratemap with proper shape
        ratemap_shape = [st_data.data.shape[0]] + list(occupancy.shape)
        ratemap = np.zeros(ratemap_shape)

        if st_data.isempty:
            return ratemap

        # Remove NaNs from position data for interpolation
        mask = ~np.isnan(pos_data.data).any(axis=0)
        pos_clean = pos_data.data[:, mask]
        ts_clean = pos_data.abscissa_vals[mask]

        # Handle point process data (spike trains)
        if isinstance(st_data, nel.core._eventarray.SpikeTrainArray):
            for i in range(st_data.data.shape[0]):
                # Interpolate spike positions
                spike_positions = []
                for dim in range(n_dims):
                    spike_pos_dim = np.interp(
                        st_data.data[i],
                        ts_clean,
                        pos_clean[dim],
                        left=np.nan,
                        right=np.nan,
                    )
                    spike_positions.append(spike_pos_dim)

                # Bin spikes
                if n_dims == 1:
                    counts, _ = np.histogram(spike_positions[0], bins=bin_edges[0])
                    ratemap[i] = counts
                elif n_dims == 2:
                    counts, _, _ = np.histogram2d(
                        spike_positions[0],
                        spike_positions[1],
                        bins=(bin_edges[0], bin_edges[1]),
                    )
                    ratemap[i] = counts
                else:
                    counts, _ = np.histogramdd(
                        np.array(spike_positions).T, bins=bin_edges
                    )
                    ratemap[i] = counts

        # Handle continuous data (analog signals)
        elif isinstance(st_data, nel.core._analogsignalarray.AnalogSignalArray):
            # Interpolate position at signal timestamps
            signal_positions = []
            for dim in range(n_dims):
                pos_interp = np.interp(
                    st_data.abscissa_vals,
                    ts_clean,
                    pos_clean[dim],
                    left=np.nan,
                    right=np.nan,
                )
                signal_positions.append(pos_interp)

            # Use scipy's binned_statistic_dd for efficient N-D binning.
            # Build positions array with shape (n_timepoints, n_dims)
            positions = np.vstack(signal_positions).T

            # Mask out invalid (NaN) positions
            valid_mask = ~np.isnan(positions).any(axis=1)

            if np.any(valid_mask):
                pos_valid = positions[valid_mask]
                for uu in range(st_data.data.shape[0]):
                    vals = st_data.data[uu, valid_mask]
                    # Use mean for analog signals: average value per spatial bin
                    ratemap[uu], _, _ = binned_statistic_dd(
                        pos_valid, vals, statistic="mean", bins=bin_edges
                    )

        # Normalize by occupancy only for spike-train (counts -> rates).
        # Analog signals were binned as means already and should not be divided.
        if normalize and isinstance(st_data, nel.core._eventarray.SpikeTrainArray):
            _spike_counts_to_rates(ratemap, occupancy, bin_edges, sigma, mode)

        # Remove NaNs and infs
        bad_idx = np.isnan(ratemap) | np.isinf(ratemap)
        ratemap[bad_idx] = 0

        return ratemap


class SpatialMap(NDimensionalBinner):
    """
    SpatialMap: make a spatial map tuning curve
        maps timestamps or continuous signals onto positions

    Parameters
    ----------
    pos : object
        Position data (nelpy.AnalogSignal or nel.PositionArray).
    st : object
        Spike train data (nelpy.SpikeTrain or nelpy.AnalogSignal).
    speed : Optional[object]
        Speed data (nelpy.AnalogSignal), recommended input: from non-epoched data.
    dim : Optional[int]
        Dimension of the map (1 or 2) *deprecated*.
    dir_epoch : Optional[object]
        Epochs of the running direction, for linear data (nelpy.Epoch) *deprecated*.
    speed_thres : Union[int, float], optional
        Speed threshold for running. Default is 4.
    s_binsize : Union[int, float, List[Union[int, float]], np.ndarray], optional
        Bin size for the spatial map. Can be a single value (used for all dimensions)
        or an array/list with bin sizes for each dimension. Default is 3.
    x_minmax : Optional[List[Union[int, float]]], optional
        Min and max x values for the spatial map.
    y_minmax : Optional[List[Union[int, float]]], optional
        Min and max y values for the spatial map.
    dim_minmax : Optional[List[List[Union[int, float]]]], optional
        Min and max values for each dimension. Should be a list of [min, max] pairs,
        one for each dimension. If provided, takes precedence over x_minmax and y_minmax.
        Example: [[0, 100], [-50, 50], [0, 200]] for 3D data.
    tuning_curve_sigma : Union[int, float, List[Union[int, float]], np.ndarray], optional
        Sigma for the tuning curve. Can be a single value (used for all dimensions)
        or an array/list with sigma values for each dimension. Default is 3.
    smooth_mode : str, optional
        Mode for smoothing curve (str) reflect, constant, nearest, mirror, wrap. Default is "reflect".
    min_duration : float, optional
        Minimum unsmoothed occupancy per bin, in seconds. Default is 0.05,
        equivalent to two position samples at 40 Hz. Not applied with
        ``smooth_method="adaptive"``, where every visited bin is estimated from
        the data in its disk.
    minbgrate : Union[int, float], optional
        Minimum firing rate for tuning curve; will set to this if lower. Default is 0.
    n_shuff : int, optional
        Number of position shuffles for spatial information. Default is 500.
    parallel_shuff : bool, optional
        Parallelize shuffling. Default is True.
    place_field_thres : Union[int, float], optional
        Percent of continuous region of peak firing rate. Default is 0.2.
    place_field_min_size : Optional[Union[int, float]]
        Minimum size of place field (cm).
    place_field_max_size : Optional[Union[int, float]]
        Maximum size of place field (cm).
    place_field_min_peak : Union[int, float], optional
        Minimum peak rate of place field. Default is 3.
    place_field_sigma : Union[int, float], optional
        Extra smoothing sigma to apply before field detection. Default is 2.
    max_gap : float, optional
        Maximum gap size (in seconds) to interpolate over. Default is 0.1.
    smooth_before_division : bool, optional
        If True, smooth spike counts and occupancy separately before dividing
        to obtain firing rates. Continuous signals keep their usual smoothing.
        Default is False, which smooths firing rates after division.
    interpolate_dwell : bool, optional
        For spike trains, estimate dwell time and place spikes along the same
        linear path between position samples in each running epoch. Default
        is False, which estimates occupancy by binning position samples.
        The reported occupancy and `min_duration` use unsmoothed dwell time
        in both cases. Also applies with ``smooth_method="adaptive"``.
    smooth_method : str, optional
        How to smooth the maps. "gaussian" (default) smooths with
        ``tuning_curve_sigma``. "adaptive" uses adaptive smoothing (Skaggs et
        al., 1996) of the spike-count and occupancy maps (see
        `neuro_py.tuning.smoothing.adaptive_smooth`), in which
        case ``tuning_curve_sigma`` and ``smooth_mode`` are ignored. Adaptive
        smoothing needs spike trains (not analog signals), at most 3 dimensions,
        equal bin sizes along every dimension and ``smooth_before_division=False``.
        ``min_duration`` is not applied in adaptive mode; unvisited bins are 0.
        "gaussian_cv" smooths spike counts and occupancy before division with
        a Gaussian whose width is chosen separately for each unit by
        cross-validation over ``cv_folds`` contiguous blocks of running time
        (see `neuro_py.tuning.smoothing.kernel_bandwidth_cv`); the chosen
        widths are in ``cv_sigma``. ``tuning_curve_sigma`` is ignored and spike
        trains are required.
    adaptive_alpha : float, optional
        Scaling parameter for adaptive smoothing, with occupancy in seconds
        (larger = smoother). Default 200, equal to alpha = 10000 with
        occupancy in 50 Hz position samples (Henriksen et al., 2010).
    adaptive_max_radius : Optional[float], optional
        Largest adaptive smoothing radius in bins. Default None
        (half the largest map dimension).
    adaptive_fallback : str, optional
        Rate for visited bins that never meet the adaptive criterion: "zero"
        (default) or "max_radius" (the estimate over the largest disk).
        Unvisited bins are always 0 in the map. ``minbgrate`` applies to every
        visited bin, so it also replaces the 0 of bins that fail the criterion.
        Spikes in bins without sampled dwell time are dropped, as in the
        Gaussian maps. For NaN in bins that never meet the criterion, call
        `neuro_py.tuning.smoothing.adaptive_smooth` with ``fallback="nan"``.
    cv_folds : int, optional
        Number of contiguous blocks of running time used to choose the widths
        with ``smooth_method="gaussian_cv"``. Default 10.
    cv_sigmas : array_like, optional
        Candidate widths, in position units, for ``smooth_method="gaussian_cv"``.
        Default None: 30 log-spaced widths from half the smallest bin size to
        the largest extent of the map.
    cv_shuffle : str, optional
        How ``shuffle_spatial_information`` smooths shuffled maps with
        ``smooth_method="gaussian_cv"``. "refit" (default) chooses the widths
        again for every shuffle, as for the observed map. "fixed" reuses the
        observed widths: faster, but an approximation that can favour small
        p-values (see the adaptive smoothing tutorial).

    Attributes
    ----------
    tc : nelpy.TuningCurve
        Tuning curves.
    st_run : nelpy.SpikeTrain
        Spike train restricted to running epochs.
    bst_run : nelpy.binnedSpikeTrain
        Binned spike train restricted to running epochs.
    speed : Optional[nnelpy.AnalogSignal]
        Speed data.
    run_epochs : nelpy.EpochArray
        Running epochs.
    cv_sigma : Optional[np.ndarray]
        With ``smooth_method="gaussian_cv"``, the width chosen for each unit
        (NaN for units without running spikes); otherwise None.
    cv_result : Optional[KernelBandwidthCVResult]
        With ``smooth_method="gaussian_cv"``, the widths, candidates and
        cross-validation scores behind ``tc``; otherwise None. Maps returned
        by ``map_1d``/``map_2d``/``map_nd`` for other positions carry their own
        result (read it with `neuro_py.tuning.maps.cv_result_of`) and leave
        this one unchanged. Widths follow unit IDs when units are selected or
        reordered.
    _min_allowed_gap : float
        Computed minimum allowed value for `max_gap` (seconds). This is
        calculated as (1/pos.fs) * (1 + tol) and is used when a user
        supplies a `max_gap` smaller than the sampling interval; in that
        case `self.max_gap` will be clamped to this value.

    Notes
    -----
    Place field detector (.find_fields()) is sensitive to many parameters.
    For 2D, it is highly recommended to have good environmental sampling.
    In brief testing with 300cm linear track, optimal 1D parameters were:
        place_field_min_size=15
        place_field_max_size=None
        place_field_min_peak=3
        place_field_sigma=None
        place_field_thres=.33

    TODO
    ----
    Place field detector currently collects field width and peak rate for peak place field.
    In the future, these should be stored for all sub fields.

    Examples
    --------
    >>> import nelpy as nel
    >>> from neuro_py.tuning.maps import SpatialMap
    >>> # Create synthetic position and spike data
    >>> pos = nel.AnalogSignalArray(data=np.random.rand(2, 1000)*20, timestamps=np.linspace(0, 100, 1000))
    >>> st = nel.SpikeTrainArray(time=np.sort(np.random.rand(10, 1000), axis=1), fs=1000.0)
    >>> # Create a spatial map with 3 cm bins
    >>> spatial_map = SpatialMap(pos=pos, st=st, s_binsize=3)
    >>> print(spatial_map)
    <TuningCurve2D at 0x21ea37a9110> with shape (10, 7, 7)
    """

    # Older serialized maps use these defaults on remapping.
    smooth_before_division: bool = False
    interpolate_dwell: bool = False
    smooth_method: str = "gaussian"
    adaptive_alpha: float = 200.0
    adaptive_max_radius: Optional[float] = None
    adaptive_fallback: str = "zero"
    _adaptive_parallel: bool = True
    cv_folds: int = 10
    cv_sigmas: Optional[NDArray[Any]] = None
    cv_shuffle: str = "refit"
    _cv_sigma_fixed: Optional[NDArray[Any]] = None

    def __init__(
        self,
        pos: Union[nel.AnalogSignalArray, nel.PositionArray],
        st: Union[nel.SpikeTrainArray, nel.AnalogSignalArray],
        speed: Optional[nel.AnalogSignalArray] = None,
        dim: Optional[int] = None,  # deprecated
        dir_epoch: Optional[nel.EpochArray] = None,  # deprecated
        speed_thres: Union[int, float] = 4,
        s_binsize: Union[int, float, List[Union[int, float]], NDArray[Any]] = 3,
        tuning_curve_sigma: Union[
            int, float, List[Union[int, float]], NDArray[Any]
        ] = 3,
        x_minmax: Optional[List[Union[int, float]]] = None,
        y_minmax: Optional[List[Union[int, float]]] = None,
        dim_minmax: Optional[List[List[Union[int, float]]]] = None,
        smooth_mode: str = "reflect",
        min_duration: float = _DEFAULT_MIN_DURATION_S,
        minbgrate: Union[int, float] = 0,
        n_shuff: int = 500,
        parallel_shuff: bool = True,
        place_field_thres: Union[int, float] = 0.2,
        place_field_min_size: Optional[Union[int, float]] = None,
        place_field_max_size: Optional[Union[int, float]] = None,
        place_field_min_peak: Union[int, float] = 3,
        place_field_sigma: Union[int, float] = 2,
        max_gap: float = 0.1,
        smooth_before_division: bool = False,
        interpolate_dwell: bool = False,
        smooth_method: str = "gaussian",
        adaptive_alpha: float = 200.0,
        adaptive_max_radius: Optional[float] = None,
        adaptive_fallback: str = "zero",
        cv_folds: int = 10,
        cv_sigmas: Optional[Union[List[float], NDArray[Any]]] = None,
        cv_shuffle: str = "refit",
    ) -> None:
        # Initialize the parent class
        super().__init__()

        self.pos = pos
        self.st = st
        self.speed = speed
        self.dir_epoch = dir_epoch
        self.speed_thres = speed_thres
        self.smooth_mode = smooth_mode
        self.smooth_before_division = smooth_before_division
        self.interpolate_dwell = interpolate_dwell
        self.smooth_method = smooth_method
        self.adaptive_alpha = adaptive_alpha
        self.adaptive_max_radius = adaptive_max_radius
        self.adaptive_fallback = adaptive_fallback
        self.cv_folds = cv_folds
        self.cv_sigmas = None if cv_sigmas is None else np.asarray(cv_sigmas, float)
        self.cv_shuffle = cv_shuffle
        self.min_duration = min_duration
        self.minbgrate = minbgrate
        self.n_shuff = n_shuff
        self.parallel_shuff = parallel_shuff
        self.place_field_thres = place_field_thres
        self.place_field_min_size = place_field_min_size
        self.place_field_max_size = place_field_max_size
        self.place_field_min_peak = place_field_min_peak
        self.place_field_sigma = place_field_sigma
        self.max_gap = max_gap
        self.x_minmax = x_minmax
        self.y_minmax = y_minmax

        # Handle s_binsize input: normalize to array format
        self.dim = pos.n_signals
        if np.isscalar(s_binsize):
            # Single value: use for all dimensions
            self.s_binsize_array = np.full(self.dim, s_binsize)
        else:
            # Array/list: convert to numpy array
            self.s_binsize_array = np.asarray(s_binsize)
            if len(self.s_binsize_array) != self.dim:
                raise ValueError(
                    f"Length of s_binsize array ({len(self.s_binsize_array)}) must match "
                    f"number of position dimensions ({self.dim})"
                )

        # Keep original s_binsize for backward compatibility in some methods
        if np.isscalar(s_binsize):
            self.s_binsize: Any = s_binsize
        else:
            # For backward compatibility, use the first dimension's bin size
            self.s_binsize = self.s_binsize_array[0]

        # Handle dim_minmax input: normalize min/max values for each dimension
        if dim_minmax is not None:
            # Convert to numpy array for easier handling
            self.dim_minmax_array = np.asarray(dim_minmax)
            if self.dim_minmax_array.shape != (self.dim, 2):
                raise ValueError(
                    f"dim_minmax must be a list of [min, max] pairs with shape ({self.dim}, 2), "
                    f"got shape {self.dim_minmax_array.shape}"
                )
            # Override x_minmax and y_minmax if provided
            if self.dim >= 1:
                self.x_minmax = list(self.dim_minmax_array[0])
            if self.dim >= 2:
                self.y_minmax = list(self.dim_minmax_array[1])
        else:
            # Create dim_minmax_array from existing x_minmax, y_minmax, or auto-determine
            self.dim_minmax_array = np.zeros((self.dim, 2))
            for dim_idx in range(self.dim):
                if dim_idx == 0 and self.x_minmax is not None:
                    self.dim_minmax_array[dim_idx] = self.x_minmax
                elif dim_idx == 1 and self.y_minmax is not None:
                    self.dim_minmax_array[dim_idx] = self.y_minmax
                else:
                    # Auto-determine min/max for this dimension
                    self.dim_minmax_array[dim_idx, 0] = np.floor(
                        np.nanmin(pos.data[dim_idx, :])
                    )
                    self.dim_minmax_array[dim_idx, 1] = np.ceil(
                        np.nanmax(pos.data[dim_idx, :])
                    )

        # Handle tuning_curve_sigma input: normalize to array format
        if np.isscalar(tuning_curve_sigma):
            # Single value: use for all dimensions
            self.tuning_curve_sigma_array = np.full(self.dim, tuning_curve_sigma)
        else:
            # Array/list: convert to numpy array
            self.tuning_curve_sigma_array = np.asarray(tuning_curve_sigma)
            if len(self.tuning_curve_sigma_array) != self.dim:
                raise ValueError(
                    f"Length of tuning_curve_sigma array ({len(self.tuning_curve_sigma_array)}) must match "
                    f"number of position dimensions ({self.dim})"
                )

        # Keep original tuning_curve_sigma for backward compatibility in some methods
        if np.isscalar(tuning_curve_sigma):
            self.tuning_curve_sigma: Any = tuning_curve_sigma
        else:
            # For backward compatibility, use the first dimension's sigma
            self.tuning_curve_sigma = self.tuning_curve_sigma_array[0]

        # Verify inputs: make sure pos and st are nelpy objects
        if not isinstance(
            pos, (nel.core._analogsignalarray.AnalogSignalArray, nel.core.PositionArray)
        ):
            raise TypeError("pos must be nelpy.AnalogSignal or nelpy.PositionArray")
        if not isinstance(
            st,
            (
                nel.core._eventarray.SpikeTrainArray,
                nel.core._analogsignalarray.AnalogSignalArray,
            ),
        ):
            raise TypeError(
                "st must be nelpy.SpikeTrain or nelpy.BinnedSpikeTrainArray"
            )

        # check data is not empty
        if pos.isempty or st.isempty:
            raise ValueError("pos and st must not be empty")

        # check if pos all nan
        if np.all(np.isnan(pos.data)):
            raise ValueError("Position data cannot contain all NaN values")

        # validate smoothing options
        _check_smooth_method(smooth_method, smooth_before_division)
        if smooth_method in ("adaptive", "gaussian_cv"):
            _check_spike_train(st, smooth_method)
        if smooth_method == "gaussian_cv" and (
            isinstance(cv_folds, (bool, np.bool_))
            or not isinstance(cv_folds, (int, np.integer))
            or cv_folds < 2
        ):
            raise ValueError("cv_folds must be an integer of at least 2")
        if cv_shuffle not in ("refit", "fixed"):
            raise ValueError("cv_shuffle must be 'refit' or 'fixed'")
        if smooth_method == "adaptive":
            if self.dim > 3:
                raise ValueError("smooth_method='adaptive' supports at most 3 dimensions")
            _check_adaptive_fallback(adaptive_fallback)
            if not np.allclose(self.s_binsize_array, self.s_binsize_array[0]):
                warnings.warn(
                    "Adaptive smoothing measures its radius in bins; with unequal "
                    "bin sizes the smoothing disk is stretched along some axes.",
                    UserWarning,
                )

        # Ensure max_gap is not smaller than the position sampling interval
        # (max_gap is in seconds; pos.fs is samples per second).
        # Use a small tolerance when computing the minimum allowed gap so
        # floating point rounding of pos timestamps doesn't cause spurious
        # failures. If the user provided a smaller max_gap, clamp it up and
        # warn rather than raising an exception to preserve backward
        # compatibility and avoid breaking existing tests.
        tol_for_min_gap = 1e-3
        min_gap = 1.0 / pos.fs
        min_allowed = min_gap * (1.0 + tol_for_min_gap)
        # expose the computed minimum allowed gap on the instance
        self._min_allowed_gap = float(min_allowed)
        if self.max_gap < min_allowed:
            logging.warning(
                "Provided max_gap (%s) is smaller than the position sampling interval (%s); "
                "clamping max_gap to %s",
                self.max_gap,
                min_gap,
                min_allowed,
            )
            # Mutate the value used internally so subsequent non-gap interval logic is safe
            self.max_gap = float(min_allowed)

        # get speed and running epochs (highly recommended you calculate
        #   speed before hand on non epoched data)
        if speed_thres > 0:
            if self.speed is None:
                self.speed = nel.utils.ddt_asa(
                    self.pos, smooth=True, sigma=0.1, norm=True
                )

            self.run_epochs = nel.utils.get_run_epochs(
                self.speed, v1=self.speed_thres, v2=self.speed_thres
            ).merge()
        else:
            self.run_epochs = self.pos.support.copy()

        # Narrow run_epochs to only the continuous (non-gap) segments of the
        # position trace so that later interpolation can safely use
        # np.interp without masking across large dropouts. We build epochs
        # from contiguous position timestamps (gaps <= max_gap) and then
        # intersect those with the existing run_epochs.
        # mask out NaN samples across any dimension
        mask = ~np.isnan(self.pos.data).any(axis=0)
        ts = self.pos.abscissa_vals[mask]
        if ts.size > 0:
            tol = 1e-3
            thresh = self.max_gap * (1.0 + tol)

            # find large gaps in the (clean) timestamp vector
            diffs = np.diff(ts)
            gap_idx = np.where(diffs > thresh)[0]

            # segment start/end indices in ts
            seg_starts_idx = np.concatenate(([0], gap_idx + 1))
            seg_ends_idx = np.concatenate((gap_idx, [len(ts) - 1]))

            starts = ts[seg_starts_idx]
            ends = ts[seg_ends_idx]

            self.run_epochs = self.run_epochs & nel.EpochArray(
                np.vstack((starts, ends)).T
            )

        # calculate maps, 1d, 2d, or N-dimensional
        self.dim = pos.n_signals
        if pos.n_signals == 2:
            self.tc, self.st_run = self.map_2d()
        elif pos.n_signals == 1:
            self.tc, self.st_run = self.map_1d()
        elif pos.n_signals > 2:
            self.tc, self.st_run = self.map_nd()
        else:
            raise ValueError("pos dims must be >= 1")

        # find place fields. Currently only collects metrics from peak field
        # self.find_fields()

    @property
    @override
    def cv_result(self) -> Optional[KernelBandwidthCVResult]:
        """Cross-validation result behind the stored map ``tc``."""
        return cv_result_of(getattr(self, "tc", None))

    @override
    def _store_cv_result(self, result: Optional[KernelBandwidthCVResult]) -> None:
        """Results stay on the tuning curve they produced (see ``cv_result``)."""

    @property
    def cv_sigma(self) -> Optional[NDArray[Any]]:
        """Width chosen for each unit with ``smooth_method="gaussian_cv"``."""
        return None if self.cv_result is None else self.cv_result.sigma

    def _cv_kwargs(self) -> dict[str, Any]:
        """Options for the cross-validated kernel maps from the instance settings."""
        return dict(
            n_folds=self.cv_folds,
            candidates=self.cv_sigmas,
            sigma=self._cv_sigma_fixed,
        )

    def _adaptive_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for adaptive_smooth built from the instance settings."""
        return dict(
            alpha=self.adaptive_alpha,
            max_radius=self.adaptive_max_radius,
            fallback=self.adaptive_fallback,
            parallel=self._adaptive_parallel,
        )

    def map_1d(
        self,
        pos: Optional[Union[nel.AnalogSignalArray, nel.PositionArray]] = None,
        use_base_class: bool = False,
    ) -> tuple[Any, Any]:
        """Maps 1D data for the spatial tuning curve.

        Parameters
        ----------
        pos : Optional[Union[nel.AnalogSignalArray, nel.PositionArray]]
            Position data.
        use_base_class : bool, optional
            Whether to use the new NDimensionalBinner base class functionality.
            Default is False to maintain backward compatibility.

        Returns
        -------
        tuple
            A tuple containing the tuning curve and restricted spike train.
        """
        # dir_epoch is deprecated input
        if self.dir_epoch is not None:
            # warn user
            logging.warning(
                "dir_epoch is deprecated and will be removed. Epoch data by direction prior to calling SpatialMap"
            )
            self.st = self.st[self.dir_epoch]
            self.pos = self.pos[self.dir_epoch]

        # restrict spike trains to those epochs during which the animal was running
        st_run = self.st[self.run_epochs]

        # log warning if st_run is empty following restriction
        if st_run.isempty:
            logging.warning(
                "No spike trains during running epochs"
            )  # This will log it but not raise a warning
            warnings.warn("No spike trains during running epochs", UserWarning)

        # take pos as input for case of shuffling
        if pos is not None:
            pos_run = pos[self.run_epochs]
        else:
            pos_run = self.pos[self.run_epochs]

        # Use dimension-specific min/max values (dimension 0 for 1D)
        x_min, x_max = self.dim_minmax_array[0]

        # Use dimension-specific bin size for x-axis (dimension 0)
        x_binsize = self.s_binsize_array[0]
        self.x_edges = np.arange(x_min, x_max + x_binsize, x_binsize)

        # Use new base class method if requested
        if use_base_class:
            bin_edges = [self.x_edges]
            tc, occupancy, ratemap = self.create_nd_tuning_curve(
                st_data=st_run,
                pos_data=pos_run,
                bin_edges=bin_edges,
                min_duration=self.min_duration,
                minbgrate=self.minbgrate,
                tuning_curve_sigma=self.tuning_curve_sigma_array,
                smooth_mode=self.smooth_mode,
                smooth_before_division=self.smooth_before_division,
                interpolate_dwell=self.interpolate_dwell,
                smooth_method=self.smooth_method,
                adaptive_kwargs=self._adaptive_kwargs(),
                cv_kwargs=self._cv_kwargs(),
            )
            return tc, st_run

        smooth_spikes = False
        cv_result = None
        if self.smooth_method == "adaptive":
            if self.interpolate_dwell:
                occupancy, counts = _interpolated_spike_counts(
                    st_run, pos_run, [self.x_edges]
                )
            else:
                occupancy = self.compute_occupancy_1d(pos_run)
                counts = self.compute_ratemap_1d(
                    st_run, pos_run, occupancy, normalize=False
                )
            ratemap = self._adaptive_ratemap(
                st_run, counts, occupancy, self._adaptive_kwargs()
            )
        elif self.smooth_method == "gaussian_cv":
            occupancy, ratemap, cv_result = self._cv_spike_map(
                st_run,
                pos_run,
                [self.x_edges],
                self.interpolate_dwell,
                self.smooth_mode,
                self._cv_kwargs(),
            )
        elif (self.smooth_before_division or self.interpolate_dwell) and isinstance(
            st_run, nel.core._eventarray.SpikeTrainArray
        ):
            occupancy, ratemap = self._compute_spike_map(
                st_run,
                pos_run,
                [self.x_edges],
                self.interpolate_dwell,
                self.tuning_curve_sigma_array if self.smooth_before_division else None,
                self.smooth_mode,
            )
            smooth_spikes = self.smooth_before_division
        else:
            occupancy = self.compute_occupancy_1d(pos_run)
            ratemap = self.compute_ratemap_1d(st_run, pos_run, occupancy)

        silent = _finish_ratemap(
            ratemap, occupancy, self.minbgrate, self.min_duration, self.smooth_method
        )

        # Nelpy reconstructs equally spaced bins from these endpoints. Use the
        # histogram extent, which may extend beyond a non-divisible x_max.
        tc = nel.TuningCurve1D(
            ratemap=ratemap,
            extmin=self.x_edges[0],
            extmax=self.x_edges[-1],
            **_unit_kwargs(st_run, ratemap.shape[0]),
        )

        tc._occupancy = occupancy
        _mark_silent_units(tc, silent)
        if self.smooth_method == "gaussian_cv":
            _attach_cv_result(tc, cv_result)

        if (
            self.smooth_method == "gaussian"
            and self.tuning_curve_sigma is not None
            and not smooth_spikes
        ):
            if self.tuning_curve_sigma > 0:
                tc.smooth(
                    sigma=self.tuning_curve_sigma, inplace=True, mode=self.smooth_mode
                )

        return tc, st_run

    def compute_occupancy_1d(
        self, pos_run: Union[nel.AnalogSignalArray, nel.PositionArray]
    ) -> NDArray[Any]:
        """Computes the occupancy for 1D position data.

        Parameters
        ----------
        pos_run : object
            Restricted position data for running.

        Returns
        -------
        np.ndarray
            Occupancy values per bin.
        """
        occupancy, _ = np.histogram(pos_run.data[0, :], bins=self.x_edges)
        return occupancy / pos_run.fs

    def compute_ratemap_1d(
        self,
        st_run: Union[nel.SpikeTrainArray, nel.AnalogSignalArray],
        pos_run: Union[nel.AnalogSignalArray, nel.PositionArray],
        occupancy: NDArray[Any],
        normalize: bool = True,
    ) -> NDArray[Any]:
        """Computes the ratemap for 1D data.

        Parameters
        ----------
        st_run : object
            Spike train data restricted to running epochs.
        pos_run : object
            Position data restricted to running epochs.
        occupancy : np.ndarray
            Occupancy values per bin.
        normalize : bool, optional
            If False, return spike counts per bin instead of rates (spike
            trains only). Default True.

        Returns
        -------
        np.ndarray
            Ratemap values for the given spike and position data.
        """
        # initialize ratemap
        ratemap = np.zeros((st_run.data.shape[0], occupancy.shape[0]))

        if st_run.isempty:
            return ratemap

        mask = ~np.isnan(pos_run.data).any(axis=0)
        x_pos, ts = (
            pos_run.data[0, mask],
            pos_run.abscissa_vals[mask],
        )
        # if data to map is spike train (point process)
        if isinstance(st_run, nel.core._eventarray.SpikeTrainArray):
            for i in range(st_run.data.shape[0]):
                # get spike counts in each bin
                (
                    ratemap[i, : len(self.x_edges)],
                    _,
                ) = np.histogram(
                    np.interp(st_run.data[i], ts, x_pos, left=np.nan, right=np.nan),
                    bins=self.x_edges,
                )

        # if data to map is analog signal (continuous)
        elif isinstance(st_run, nel.core._analogsignalarray.AnalogSignalArray):
            # get x location for every sample and mask invalid positions
            x = np.interp(st_run.abscissa_vals, ts, x_pos, left=np.nan, right=np.nan)
            positions = x.reshape(-1, 1)
            valid_mask = ~np.isnan(positions).any(axis=1)

            if np.any(valid_mask):
                # Use 1D binned statistic to compute mean values per bin
                pos_valid = positions[valid_mask][:, 0]
                for uu in range(st_run.data.shape[0]):
                    vals = st_run.data[uu, valid_mask]
                    ratemap[uu], _, _ = binned_statistic_dd(
                        pos_valid,
                        vals,
                        statistic="mean",
                        bins=[self.x_edges],
                    )

        # divide by occupancy only for spike-train (counts -> rates).
        if normalize and isinstance(st_run, nel.core._eventarray.SpikeTrainArray):
            np.divide(ratemap, occupancy, where=occupancy != 0, out=ratemap)
            # spikes interpolated into bins without sampled dwell: no rate
            ratemap[:, occupancy == 0] = 0

        # remove nans and infs
        bad_idx = np.isnan(ratemap) | np.isinf(ratemap)
        ratemap[bad_idx] = 0

        return ratemap

    def map_2d(
        self,
        pos: Optional[Union[nel.AnalogSignalArray, nel.PositionArray]] = None,
        use_base_class: bool = False,
    ) -> tuple[Any, Any]:
        """Maps 2D data for the spatial tuning curve.

        Parameters
        ----------
        pos : Union[nel.AnalogSignalArray, nel.PositionArray]
            Position data.
        use_base_class : bool, optional
            Whether to use the new NDimensionalBinner base class functionality.
            Default is False to maintain backward compatibility.

        Returns
        -------
        tuple
            A tuple containing the tuning curve and restricted spike train.
        """
        # restrict spike trains to those epochs during which the animal was running
        st_run = self.st[self.run_epochs]

        # log warning if st_run is empty following restriction
        if st_run.isempty:
            logging.warning(
                "No spike trains during running epochs"
            )  # This will log it but not raise a warning
            warnings.warn("No spike trains during running epochs", UserWarning)

        # take pos as input for case of shuffling
        if pos is not None:
            pos_run = pos[self.run_epochs]
        else:
            pos_run = self.pos[self.run_epochs]

        # Use dimension-specific min/max values
        ext_xmin, ext_xmax = self.dim_minmax_array[0]
        ext_ymin, ext_ymax = self.dim_minmax_array[1]

        # create bin edges
        # Use dimension-specific bin sizes
        x_binsize = self.s_binsize_array[0]
        y_binsize = self.s_binsize_array[1]
        self.x_edges = np.arange(ext_xmin, ext_xmax + x_binsize, x_binsize)
        self.y_edges = np.arange(ext_ymin, ext_ymax + y_binsize, y_binsize)

        # Use new base class method if requested
        if use_base_class:
            bin_edges = [self.x_edges, self.y_edges]
            tc, occupancy, ratemap = self.create_nd_tuning_curve(
                st_data=st_run,
                pos_data=pos_run,
                bin_edges=bin_edges,
                min_duration=self.min_duration,
                minbgrate=self.minbgrate,
                tuning_curve_sigma=self.tuning_curve_sigma_array,
                smooth_mode=self.smooth_mode,
                smooth_before_division=self.smooth_before_division,
                interpolate_dwell=self.interpolate_dwell,
                smooth_method=self.smooth_method,
                adaptive_kwargs=self._adaptive_kwargs(),
                cv_kwargs=self._cv_kwargs(),
            )
            return tc, st_run

        # Original implementation
        # number of bins in each dimension
        ext_nx, ext_ny = len(self.x_edges) - 1, len(self.y_edges) - 1

        smooth_spikes = False
        cv_result = None
        if self.smooth_method == "adaptive":
            if self.interpolate_dwell:
                occupancy, counts = _interpolated_spike_counts(
                    st_run, pos_run, [self.x_edges, self.y_edges]
                )
            else:
                occupancy = self.compute_occupancy_2d(pos_run)
                counts = self.compute_ratemap_2d(
                    st_run, pos_run, occupancy, normalize=False
                )
            ratemap = self._adaptive_ratemap(
                st_run, counts, occupancy, self._adaptive_kwargs()
            )
        elif self.smooth_method == "gaussian_cv":
            occupancy, ratemap, cv_result = self._cv_spike_map(
                st_run,
                pos_run,
                [self.x_edges, self.y_edges],
                self.interpolate_dwell,
                self.smooth_mode,
                self._cv_kwargs(),
            )
        elif (self.smooth_before_division or self.interpolate_dwell) and isinstance(
            st_run, nel.core._eventarray.SpikeTrainArray
        ):
            occupancy, ratemap = self._compute_spike_map(
                st_run,
                pos_run,
                [self.x_edges, self.y_edges],
                self.interpolate_dwell,
                self.tuning_curve_sigma_array if self.smooth_before_division else None,
                self.smooth_mode,
            )
            smooth_spikes = self.smooth_before_division
        else:
            occupancy = self.compute_occupancy_2d(pos_run)
            ratemap = self.compute_ratemap_2d(st_run, pos_run, occupancy)

        silent = _finish_ratemap(
            ratemap, occupancy, self.minbgrate, self.min_duration, self.smooth_method
        )

        # Coordinate labels and physical smoothing widths must use the same
        # extent as the histograms, including bins extending past requested bounds.
        tc = nel.TuningCurve2D(
            ratemap=ratemap,
            ext_xmin=self.x_edges[0],
            ext_ymin=self.y_edges[0],
            ext_xmax=self.x_edges[-1],
            ext_ymax=self.y_edges[-1],
            ext_ny=ext_ny,
            ext_nx=ext_nx,
            **_unit_kwargs(st_run, ratemap.shape[0]),
        )
        tc._occupancy = occupancy
        _mark_silent_units(tc, silent)
        if self.smooth_method == "gaussian_cv":
            _attach_cv_result(tc, cv_result)

        if (
            self.smooth_method == "gaussian"
            and self.tuning_curve_sigma is not None
            and not smooth_spikes
        ):
            if self.tuning_curve_sigma > 0:
                tc.smooth(
                    sigma=self.tuning_curve_sigma, inplace=True, mode=self.smooth_mode
                )

        return tc, st_run

    def compute_occupancy_2d(
        self, pos_run: Union[nel.AnalogSignalArray, nel.PositionArray]
    ) -> NDArray[Any]:
        """Computes the occupancy for 2D position data.

        Parameters
        ----------
        pos_run : object
            Restricted position data for running.

        Returns
        -------
        np.ndarray
            Occupancy values per bin.
        """
        occupancy, _, _ = np.histogram2d(
            pos_run.data[0, :], pos_run.data[1, :], bins=(self.x_edges, self.y_edges)
        )
        return occupancy / pos_run.fs

    def compute_ratemap_2d(
        self,
        st_run: Union[nel.SpikeTrainArray, nel.AnalogSignalArray],
        pos_run: Union[nel.AnalogSignalArray, nel.PositionArray],
        occupancy: NDArray[Any],
        normalize: bool = True,
    ) -> NDArray[Any]:
        """Computes the ratemap for 2D data.

        Parameters
        ----------
        st_run : object
            Spike train data restricted to running epochs.
        pos_run : object
            Position data restricted to running epochs.
        occupancy : np.ndarray
            Occupancy values per bin.
        normalize : bool, optional
            If False, return spike counts per bin instead of rates (spike
            trains only). Default True.

        Returns
        -------
        np.ndarray
            Ratemap values for the given spike and position data.
        """
        ratemap = np.zeros(
            (st_run.data.shape[0], occupancy.shape[0], occupancy.shape[1])
        )
        if st_run.isempty:
            return ratemap

        # remove nans from position data for interpolation
        mask = ~np.isnan(pos_run.data).any(axis=0)
        x_pos, y_pos, ts = (
            pos_run.data[0, mask],
            pos_run.data[1, mask],
            pos_run.abscissa_vals[mask],
        )

        if isinstance(st_run, nel.core._eventarray.SpikeTrainArray):
            for i in range(st_run.data.shape[0]):
                ratemap[i, : len(self.x_edges), : len(self.y_edges)], _, _ = (
                    np.histogram2d(
                        np.interp(st_run.data[i], ts, x_pos, left=np.nan, right=np.nan),
                        np.interp(st_run.data[i], ts, y_pos, left=np.nan, right=np.nan),
                        bins=(self.x_edges, self.y_edges),
                    )
                )

        elif isinstance(st_run, nel.core._analogsignalarray.AnalogSignalArray):
            x = np.interp(st_run.abscissa_vals, ts, x_pos, left=np.nan, right=np.nan)
            y = np.interp(st_run.abscissa_vals, ts, y_pos, left=np.nan, right=np.nan)
            positions = np.vstack((x, y)).T
            valid_mask = ~np.isnan(positions).any(axis=1)

            if np.any(valid_mask):
                pos_valid = positions[valid_mask]
                for uu in range(st_run.data.shape[0]):
                    vals = st_run.data[uu, valid_mask]
                    ratemap[uu], _, _ = binned_statistic_dd(
                        pos_valid,
                        vals,
                        statistic="mean",
                        bins=(self.x_edges, self.y_edges),
                    )

        # divide by occupancy only for spike-train (counts -> rates).
        if normalize and isinstance(st_run, nel.core._eventarray.SpikeTrainArray):
            np.divide(ratemap, occupancy, where=occupancy != 0, out=ratemap)
            # spikes interpolated into bins without sampled dwell: no rate
            ratemap[:, occupancy == 0] = 0

        bad_idx = np.isnan(ratemap) | np.isinf(ratemap)
        ratemap[bad_idx] = 0

        return ratemap

    def map_nd(
        self, pos: Optional[Union[nel.AnalogSignalArray, nel.PositionArray]] = None
    ) -> tuple[Any, Any]:
        """Maps N-dimensional data for the spatial tuning curve using the base class.

        Parameters
        ----------
        pos : Optional[Union[nel.AnalogSignalArray, nel.PositionArray]]
            Position data.

        Returns
        -------
        tuple
            A tuple containing the tuning curve and restricted spike train.
        """
        # restrict spike trains to those epochs during which the animal was running
        st_run = self.st[self.run_epochs]

        # log warning if st_run is empty following restriction
        if st_run.isempty:
            logging.warning(
                "No spike trains during running epochs"
            )  # This will log it but not raise a warning
            warnings.warn("No spike trains during running epochs", UserWarning)

        # take pos as input for case of shuffling
        if pos is not None:
            pos_run = pos[self.run_epochs]
        else:
            pos_run = self.pos[self.run_epochs]

        # Create bin edges for each dimension
        bin_edges = []
        for dim_idx in range(self.dim):
            # Use dimension-specific min/max from dim_minmax_array
            dim_min, dim_max = self.dim_minmax_array[dim_idx]

            # Use dimension-specific bin size
            dim_binsize = self.s_binsize_array[dim_idx]
            edges = np.arange(dim_min, dim_max + dim_binsize, dim_binsize)
            bin_edges.append(edges)

        # Store bin edges for compatibility with existing code
        self.x_edges = bin_edges[0]
        if len(bin_edges) > 1:
            self.y_edges = bin_edges[1]

        # Use the base class method to create the tuning curve
        tc, occupancy, ratemap = self.create_nd_tuning_curve(
            st_data=st_run,
            pos_data=pos_run,
            bin_edges=bin_edges,
            min_duration=self.min_duration,
            minbgrate=self.minbgrate,
            tuning_curve_sigma=self.tuning_curve_sigma_array,
            smooth_mode=self.smooth_mode,
            smooth_before_division=self.smooth_before_division,
            interpolate_dwell=self.interpolate_dwell,
            smooth_method=self.smooth_method,
            adaptive_kwargs=self._adaptive_kwargs(),
            cv_kwargs=self._cv_kwargs(),
        )

        return tc, st_run

    def shuffle_spatial_information(self) -> NDArray[Any]:
        """Shuffle spatial information and compute p-values for observed vs. null.

        This method creates shuffled coordinates of the position data and computes
        spatial information for each shuffle. The p-values for the observed
        spatial information against the null distribution are calculated.

        Returns
        -------
        np.ndarray
            P-values for the spatial information.

        Notes
        -----
        Uses at most ``n_shuff`` running position samples as shuffles. For short
        recordings, p-values use the actual number generated. The requested
        ``n_shuff`` value is preserved. At least one running sample and a
        positive integer shuffle count are required.
        """

        if (
            isinstance(self.n_shuff, (bool, np.bool_))
            or not isinstance(self.n_shuff, (int, np.integer))
            or self.n_shuff <= 0
        ):
            raise ValueError("n_shuff must be a positive integer")

        def create_shuffled_coordinates(
            X: NDArray[Any], n_shuff: int = 500
        ) -> List[NDArray[Any]]:
            """Create shuffled coordinates by rolling the original coordinates.

            Parameters
            ----------
            X : np.ndarray
                Original position data.
            n_shuff : int, optional
                Number of shuffles to create (default is 500).

            Returns
            -------
            List[np.ndarray]
                List of shuffled coordinates.
            """
            range_ = X.shape[1]

            # if fewer coordinates then shuffles, reduce number of shuffles to n coords
            n_shuff = np.min([range_, n_shuff])

            surrogate = np.random.choice(
                np.arange(-range_, range_), size=n_shuff, replace=False
            )
            x_temp = []
            for n in surrogate:
                x_temp.append(np.roll(X, n, axis=1))

            return x_temp

        def get_spatial_infos(
            pos_shuff: NDArray[Any], ts: NDArray[Any], dim: int
        ) -> NDArray[Any]:
            """Get spatial information for shuffled position data.

            Parameters
            ----------
            pos_shuff : np.ndarray
                Shuffled position data.
            ts : np.ndarray
                Timestamps corresponding to the shuffled data.
            dim : int
                Dimension of the spatial data (1 or 2).

            Returns
            -------
            np.ndarray
                Spatial information of each unit's shuffled map.
            """
            # keep the sampling rate: inferred from timestamps it can differ
            # in the last digits, and occupancy (samples / fs) with it
            shuffled_pos: Any = nel.AnalogSignalArray(
                data=pos_shuff,
                timestamps=ts,
                fs=pos_run.fs,
            )
            if dim == 1:
                tc, _ = mapper.map_1d(shuffled_pos)
            elif dim == 2:
                tc, _ = mapper.map_2d(shuffled_pos)
            else:
                tc, _ = mapper.map_nd(shuffled_pos)
            return _spatial_information(tc)

        # Restrict position data to running epochs before creating shuffles so
        # the null distribution reflects the actual samples used for mapping
        # (avoid pulling non-running or gap samples into shuffles).
        pos_run = self.pos[self.run_epochs]
        if pos_run.isempty:
            raise ValueError(
                "Spatial information shuffling requires running position samples"
            )
        pos_data_shuff = create_shuffled_coordinates(pos_run.data, n_shuff=self.n_shuff)

        # construct tuning curves for each position shuffle
        # (avoid nested numba threading inside joblib workers). Cross-validated
        # kernel maps choose their widths again for every shuffle, unless
        # cv_shuffle="fixed" asks to reuse the observed widths.
        # Shuffled maps are built from the spike trains of the stored map's
        # units, in its order, so observed and shuffled values (and reused
        # widths) belong to the same neurons even after the map's units were
        # selected or reordered.
        mapper = copy.copy(self)
        mapper.st = self._spike_train_for_map()
        mapper._adaptive_parallel = not self.parallel_shuff
        if self.cv_shuffle == "fixed":
            mapper._cv_sigma_fixed = self.cv_sigma
        try:
            if self.parallel_shuff:
                num_cores = min(multiprocessing.cpu_count(), len(pos_data_shuff))
                shuffle_spatial_info = Parallel(n_jobs=num_cores)(
                    delayed(get_spatial_infos)(
                        shuffled_pos, pos_run.abscissa_vals, self.dim
                    )
                    for shuffled_pos in pos_data_shuff
                )
            else:
                shuffle_spatial_info = [
                    get_spatial_infos(shuffled_pos, pos_run.abscissa_vals, self.dim)
                    for shuffled_pos in pos_data_shuff
                ]
        finally:
            mapper._adaptive_parallel = True
            mapper._cv_sigma_fixed = None

        # calculate p values for the obs vs null
        _, pvalues, zscores = get_significant_events(
            _spatial_information(self.tc), np.array(shuffle_spatial_info)
        )
        # a map without spikes, or constant over visited bins, is not
        # spatially informative, whatever the shuffles give
        uninformative = _uninformative_maps(self.tc)
        pvalues = np.asarray(pvalues, dtype=float)
        zscores = np.asarray(zscores, dtype=float)
        pvalues[uninformative] = 1.0
        zscores[uninformative] = np.nan
        self._store_unit_stats(pvalues=pvalues, zscores=zscores)

        return self.spatial_information_pvalues

    def find_fields(self) -> None:
        """Find place fields in the spatial maps.

        This method detects place fields from the spatial maps and calculates
        their properties, including width, peak firing rate, and a mask for
        each detected field.
        """
        from skimage import measure

        field_width = []
        peak_rate = []
        mask = []

        if self.place_field_max_size is None and self.dim == 1:
            # For 1D, use the bin size for dimension 0
            self.place_field_max_size = self.tc.n_bins * self.s_binsize_array[0]
        elif self.place_field_max_size is None and self.dim == 2:
            # For 2D, use the average of both dimensions or the maximum
            avg_binsize = np.mean(self.s_binsize_array[:2])
            self.place_field_max_size = self.tc.n_bins * avg_binsize

        if self.dim == 1:
            # Use bin size for dimension 0 (x-axis)
            x_binsize = self.s_binsize_array[0]
            for ratemap_ in self.tc.ratemap:
                map_fields = fields.map_stats2(
                    ratemap_,
                    threshold=self.place_field_thres,
                    min_size=self.place_field_min_size / x_binsize,
                    max_size=self.place_field_max_size / x_binsize,
                    min_peak=self.place_field_min_peak,
                    sigma=self.place_field_sigma,
                )
                if len(map_fields["sizes"]) == 0:
                    field_width.append(np.nan)
                    peak_rate.append(np.nan)
                    mask.append(map_fields["fields"])
                else:
                    field_width.append(
                        np.array(map_fields["sizes"]).max() * len(ratemap_) * x_binsize
                    )
                    peak_rate.append(np.array(map_fields["peaks"]).max())
                    mask.append(map_fields["fields"])

        if self.dim == 2:
            # Use average of x and y bin sizes for 2D field calculations
            avg_binsize = np.mean(self.s_binsize_array[:2])
            for ratemap_ in self.tc.ratemap:
                peaks = fields.compute_2d_place_fields(
                    ratemap_,
                    min_firing_rate=self.place_field_min_peak,
                    thresh=self.place_field_thres,
                    min_size=(self.place_field_min_size / avg_binsize),
                    max_size=(self.place_field_max_size / avg_binsize),
                    sigma=self.place_field_sigma,
                )
                mask.append(peaks)
                if not np.any(peaks):
                    field_width.append(np.nan)
                    peak_rate.append(np.nan)
                    continue

                primary_field = peaks == 1
                if not np.any(primary_field):
                    field_width.append(np.nan)
                    peak_rate.append(np.nan)
                    continue

                # Measure the strongest field boundary from its binary mask so
                # multi-field label transitions do not become the plotted width contour.
                bc = measure.find_contours(
                    primary_field.astype(float),
                    0.5,
                    fully_connected="low",
                    positive_orientation="low",
                )
                if len(bc) == 0:
                    field_width.append(np.nan)
                    peak_rate.append(np.nan)
                else:
                    primary_contour = max(bc, key=lambda contour: contour.shape[0])
                    if primary_contour.shape[0] < 3:
                        field_width.append(np.nan)
                        peak_rate.append(np.nan)
                    else:
                        field_width.append(
                            np.max(pdist(primary_contour, "euclidean")) * avg_binsize
                        )
                        peak_rate.append(ratemap_[primary_field].max())

        self.tc.field_width = np.array(field_width)
        self.tc.field_peak_rate = np.array(peak_rate)
        self.tc.field_mask = np.array(mask)
        self.tc.n_fields = np.array(
            [len(np.unique(mask_)) - 1 for mask_ in self.tc.field_mask]
        )

    def save_mat_file(self, basepath: str, UID: Optional[Any] = None) -> None:
        """Save firing rate map data to a .mat file in MATLAB format.

        The saved file will contain the following variables:
        - map: a 1xN cell array containing the ratemaps, where N is the number of ratemaps.
        - field: a 1xN cell array containing the field masks, if they exist.
        - n_fields: the number of fields detected.
        - size: the width of the detected fields.
        - peak: the peak firing rate of the detected fields.
        - occupancy: the occupancy map.
        - spatial_information: the spatial information of the ratemaps.
        - spatial_sparsity: the spatial sparsity of the ratemaps.
        - x_bins: the bin edges for the x-axis of the ratemaps.
        - y_bins: the bin edges for the y-axis of the ratemaps.
        - run_epochs: the time points at which the animal was running.
        - speed: the speed data.
        - timestamps: the timestamps for the speed data.
        - pos: the position data.

        The file will be saved to a .mat file with the name `basepath.ratemap.firingRateMap.mat`,
        where `basepath` is the base path of the data.

        Parameters
        ----------
        basepath : str
            The base path for saving the .mat file.
        UID : Optional[Any], optional
            A unique identifier for the data (default is None).

        Returns
        -------
        None
        """
        if self.dim == 1:
            raise ValueError("1d storeage not implemented")

        # set up dict
        firingRateMap = {}

        # store UID if exist
        if UID is not None:
            firingRateMap["UID"] = UID.tolist()

        # set up empty fields for conversion to matlab cell array
        firingRateMap["map"] = np.empty(self.tc.ratemap.shape[0], dtype=object)
        firingRateMap["field"] = np.empty(self.tc.ratemap.shape[0], dtype=object)

        # Iterate over the ratemaps and store each one in a cell of the cell array
        for i, ratemap in enumerate(self.tc.ratemap):
            firingRateMap["map"][i] = ratemap

        # store occupancy
        firingRateMap["occupancy"] = self.tc.occupancy

        # store bin edges
        firingRateMap["x_bins"] = self.tc.xbins.tolist()
        firingRateMap["y_bins"] = self.tc.ybins.tolist()

        # store field mask if exist
        if hasattr(self.tc, "field_mask"):
            for i, field_mask in enumerate(self.tc.field_mask):
                firingRateMap["field"][i] = field_mask

            # store field finding info
            firingRateMap["n_fields"] = self.tc.n_fields.tolist()
            firingRateMap["size"] = self.tc.field_width.tolist()
            firingRateMap["peak"] = self.tc.field_peak_rate.tolist()

        # store spatial metrics
        firingRateMap["spatial_information"] = _spatial_information(self.tc).tolist()
        if hasattr(self, "spatial_information_pvalues"):
            firingRateMap["spatial_information_pvalues"] = (
                self.spatial_information_pvalues.tolist()
            )
        firingRateMap["spatial_sparsity"] = _map_metric(self.tc, "spatial_sparsity").tolist()

        # store smoothing settings
        firingRateMap["smooth_method"] = self.smooth_method
        if self.smooth_method == "adaptive":
            firingRateMap["adaptive_alpha"] = self.adaptive_alpha
            firingRateMap["adaptive_max_radius"] = (
                np.nan if self.adaptive_max_radius is None else self.adaptive_max_radius
            )
            firingRateMap["adaptive_fallback"] = self.adaptive_fallback
        if self.cv_sigma is not None:
            firingRateMap["cv_sigma"] = self.cv_sigma
            firingRateMap["cv_shuffle"] = self.cv_shuffle

        # store position speed and timestamps
        if self.speed is None:
            raise RuntimeError("Speed data is unavailable")
        firingRateMap["timestamps"] = self.speed.abscissa_vals.tolist()
        firingRateMap["pos"] = self.pos.data
        firingRateMap["speed"] = self.speed.data.tolist()
        firingRateMap["run_epochs"] = self.run_epochs.time.tolist()

        # store epoch interval
        firingRateMap["epoch_interval"] = [
            self.pos.support.start,
            self.pos.support.stop,
        ]

        # save matlab file
        savemat(
            os.path.join(
                basepath, os.path.basename(basepath) + ".ratemap.firingRateMap.mat"
            ),
            {"firingRateMap": firingRateMap},
        )

    def _spike_train_for_map(self) -> Any:
        """The spike trains of the stored map's units, in the map's order."""
        map_ids = _unit_ids_of(self.tc)
        st_ids = list(self.st.unit_ids)
        if map_ids == st_ids:
            return self.st
        missing = [u for u in map_ids if u not in st_ids]
        if missing:
            raise ValueError(
                f"units {missing} of the stored map are not in the spike train, "
                "so the map and the spike train no longer describe the same units"
            )
        return self.st._unit_subset(map_ids)

    def _store_unit_stats(self, **stats: NDArray[Any]) -> None:
        """Store per-unit results keyed by unit ID (see `_unit_stat`)."""
        ids = tuple(_unit_ids_of(self.tc))
        self._unit_stats = {name: (ids, np.asarray(v)) for name, v in stats.items()}

    def _unit_stat(self, name: str, legacy: str) -> NDArray[Any]:
        """A stored per-unit result in the map's current unit order.

        Units added since it was computed get NaN.
        """
        stats = self.__dict__.get("_unit_stats", {})
        if name not in stats:
            if legacy in self.__dict__:  # maps pickled by older versions
                return self.__dict__[legacy]
            raise AttributeError(f"{legacy} is computed by shuffle_spatial_information")
        ids, values = stats[name]
        row = {unit: i for i, unit in enumerate(ids)}
        out = np.full(len(_unit_ids_of(self.tc)), np.nan)
        for j, unit in enumerate(_unit_ids_of(self.tc)):
            if unit in row:
                out[j] = values[row[unit]]
        return out

    @property
    def spatial_information_pvalues(self) -> NDArray[Any]:
        """Shuffle p-values of spatial information, in the map's unit order."""
        return self._unit_stat("pvalues", "spatial_information_pvalues")

    @property
    def spatial_information_zscore(self) -> NDArray[Any]:
        """Shuffle z-scores of spatial information, in the map's unit order."""
        return self._unit_stat("zscores", "spatial_information_zscore")

    def _unit_subset(self, unit_list):
        """Copy with only the units in ``unit_list`` (unit IDs), in that order."""
        unit_list = list(np.atleast_1d(unit_list).tolist())
        ids = _unit_ids_of(self.tc)
        missing = [u for u in unit_list if u not in ids]
        if missing:
            raise ValueError(f"units {missing} are not in the map")
        newtuningcurve = copy.copy(self)
        newtuningcurve.st = newtuningcurve.st._unit_subset(unit_list)
        newtuningcurve.st_run = newtuningcurve.st_run._unit_subset(unit_list)
        rows = [ids.index(u) for u in unit_list]
        if hasattr(self.tc, "_unit_subset"):
            tc = self.tc._unit_subset(unit_list)
        else:  # nelpy's 2D and ND curves select units by position
            tc = self.tc[rows]
        # per-unit results of find_fields, stored on the curve
        for name in ("field_width", "field_peak_rate", "field_mask"):
            values = getattr(self.tc, name, None)
            if values is not None and len(values) == len(ids):
                setattr(tc, name, np.asarray(values)[rows])
        newtuningcurve.tc = tc
        return newtuningcurve

    @property
    def is2d(self):
        return self.tc.is2d

    @property
    def occupancy(self):
        return self.tc._occupancy

    @property
    def n_units(self):
        return self.tc.n_units

    @property
    def shape(self):
        return self.tc.shape

    @override
    def __repr__(self) -> str:
        return self.tc.__repr__()

    @property
    def isempty(self):
        return self.tc.isempty

    @property
    def ratemap(self):
        return self.tc.ratemap

    def __len__(self):
        return self.tc.__len__()

    def smooth(self, **kwargs):
        return self.tc.smooth(**kwargs)

    @property
    def mean(self):
        return self.tc.mean

    @property
    def std(self):
        return self.tc.std

    @property
    def max(self):
        return self.tc.max

    @property
    def min(self):
        return self.tc.min

    @property
    def mask(self):
        return self.tc.mask

    @property
    def n_bins(self):
        return self.tc.n_bins

    @property
    def n_xbins(self):
        return self.tc.n_xbins

    @property
    def n_ybins(self):
        return self.tc.n_ybins

    @property
    def xbins(self):
        return self.tc.xbins

    @property
    def ybins(self):
        return self.tc.ybins

    @property
    def xbin_centers(self):
        return self.tc.xbin_centers

    @property
    def ybin_centers(self):
        return self.tc.ybin_centers

    @property
    def bin_centers(self):
        return self.tc.bin_centers

    @property
    def bins(self):
        return self.tc.bins

    def normalize(self, **kwargs):
        return self.tc.normalize(**kwargs)

    # nelpy's metrics overwrite unvisited occupancy in place; these leave
    # ``tc`` unchanged (call them like nelpy's methods)
    @property
    def spatial_sparsity(self):
        return lambda: _map_metric(self.tc, "spatial_sparsity")

    @property
    def spatial_information(self):
        return lambda: _spatial_information(self.tc)

    @property
    def information_rate(self):
        return lambda: _map_metric(self.tc, "information_rate")

    @property
    def spatial_selectivity(self):
        return lambda: _map_metric(self.tc, "spatial_selectivity")

    def __sub__(self, other):
        return self.tc.__sub__(other)

    def __mul__(self, other):
        return self.tc.__mul__(other)

    def __rmul__(self, other):
        return self.tc.__rmul__(other)

    def __truediv__(self, other):
        return self.tc.__truediv__(other)

    def __iter__(self):
        return self.tc.__iter__()

    def __next__(self):
        return self.tc.__next__()

    def __getitem__(self, *idx):
        return self.tc.__getitem__(*idx)

    def _get_peak_firing_order_idx(self):
        return self.tc._get_peak_firing_order_idx()

    def get_peak_firing_order_ids(self):
        return self.tc.get_peak_firing_order_ids()

    def _reorder_units_by_idx(self):
        return self.tc._reorder_units_by_idx()

    def reorder_units_by_ids(self):
        return self.tc.reorder_units_by_ids()

    def reorder_units(self):
        return self.tc.reorder_units()
