"""Smoothing of spatial firing-rate maps.

Adaptive smoothing (Skaggs et al., 1996), either of binned spike-count and
occupancy maps (``adaptive_smooth``) or directly from position samples and spike
positions as in the Behavioural Neurology Toolbox (BNT,
``+analyses/mapAdaptiveSmoothing.m``; ``adaptive_smooth_from_samples``).

Kernel rate maps (Gaussian-smoothed spike counts divided by smoothed occupancy,
``kernel_ratemap``) with a smoothing width chosen per unit by cross-validation
(``kernel_bandwidth_cv``).
"""

import math
from collections import OrderedDict
from typing import TYPE_CHECKING, Any, List, NamedTuple, Optional, Sequence, Tuple, Union

import numba
import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    # prange has range semantics; its annotations differ across Numba versions.
    from builtins import range as prange
else:
    from numba import prange

__all__ = [
    "adaptive_smooth",
    "AdaptiveSmoothResult",
    "adaptive_smooth_from_samples",
    "SampleAdaptiveSmoothResult",
    "kernel_ratemap",
    "kernel_bandwidth_cv",
    "KernelBandwidthCVResult",
]

_FALLBACKS = {"zero": 0, "nan": 1, "max_radius": 2}
# Memory budget for the (bins x radii) arrays that adaptive_smooth_from_samples
# holds at once: integer and float cumulative counts for positions and spikes,
# three float temporaries of the criterion and a boolean mask, about 57 bytes
# per element.
_SAMPLE_CHUNK_BYTES = 256 * 2**20
_SAMPLE_BYTES_PER_ELEMENT = 64


class AdaptiveSmoothResult(NamedTuple):
    """Detailed output of `adaptive_smooth`.

    Attributes
    ----------
    rate : np.ndarray
        Adaptively smoothed firing rate (spikes / occupancy unit, Hz when the
        occupancy is in seconds).
    radius : np.ndarray
        Radius (in bins) of the disk used for each bin. NaN for unvisited bins,
        units without spikes, and bins that never met the criterion (unless
        ``fallback="max_radius"``, in which case the maximum radius is stored).
    smoothed_spikes : np.ndarray
        Spike count summed over the disk divided by the number of visited bins
        in the disk (the ``smoothedSpk`` output of the MATLAB implementations).
    smoothed_occupancy : np.ndarray
        Occupancy summed over the disk divided by the number of visited bins in
        the disk (the ``smoothedPos`` output of the MATLAB implementations).
    """

    rate: NDArray[Any]
    radius: NDArray[Any]
    smoothed_spikes: NDArray[Any]
    smoothed_occupancy: NDArray[Any]


# Memory for building one offset table. Each kept offset costs about 72 bytes
# at the peak of the build (int32 offsets and int64 squared distances, the
# sort order, column copies made by the sort and the sorted copies); the
# finished table keeps 12 bytes per offset. Counting and filling work through
# chunks of about _OFFSET_CHUNK_ENTRIES offsets, whose temporaries are part of
# the budget. Larger disks need a smaller max_radius or larger bins.
_OFFSET_BUILD_BYTES = 512 * 2**20
_OFFSET_BYTES_PER_ENTRY = 72
_OFFSET_CHUNK_ENTRIES = 2**20
_OFFSET_CHUNK_BYTES_PER_ENTRY = 64
# Finished tables are cached for repeated calls (e.g. shuffles) up to this total.
_OFFSET_CACHE_BYTES = 64 * 2**20
_offset_cache: "OrderedDict[Tuple[Any, ...], Tuple[NDArray[Any], NDArray[Any]]]" = (
    OrderedDict()
)


def _floor_sqrt(x: NDArray[Any]) -> NDArray[Any]:
    """Exact floor of the square root of non-negative int64 values."""
    r = np.floor(np.sqrt(x.astype(np.float64))).astype(np.int64)
    r -= r * r > x  # undo float rounding up
    r += (r + 1) * (r + 1) <= x  # or down
    return r


def _disk_offsets(
    shape: Tuple[int, ...], circular: Tuple[bool, ...], n_radii: int
) -> Tuple[NDArray[Any], NDArray[Any]]:
    """Integer offsets within a disk of radius ``n_radii`` bins, sorted by distance.

    Only offsets that can reach another bin of a map of size ``shape`` are
    kept: up to ``n - 1`` bins along a non-circular axis, and one offset per
    bin along a circular axis (``-(n - 1) // 2`` to ``n // 2``), so a disk
    wider than the circle counts each bin once.

    The table stops at the radius that covers the whole map, ``len(cut)``,
    which may be smaller than ``n_radii``: larger disks hold the same bins.
    The number of offsets is counted, and the memory needed to build the
    table checked against ``_OFFSET_BUILD_BYTES``, before anything is built.

    Returns
    -------
    offsets : (n_offsets, 3) int32 array
    cut : int64 array; ``offsets[:cut[r - 1]]`` is the disk of radius r.
    """
    key = (shape, circular, n_radii)
    if key in _offset_cache:
        _offset_cache.move_to_end(key)
        return _offset_cache[key]
    bounds = []
    for n, circ in zip(shape, circular):
        if circ:
            # one representative per bin; for even n, +n/2 stands for -n/2
            low, high = -((n - 1) // 2), n // 2
        else:
            low, high = -(n - 1), n - 1
        bounds.append((low, high))
    # Python integers: no overflow however long the map
    cover_sq = sum(max(low * low, high * high) for low, high in bounds)
    r_cover = math.isqrt(cover_sq - 1) + 1 if cover_sq > 0 else 0  # ceil(sqrt)
    r_table = max(1, min(n_radii, r_cover))
    r2 = r_table * r_table
    clipped = [(max(low, -r_table), min(high, r_table)) for low, high in bounds]
    # Work along the two shortest axes and run along the longest, so that
    # per-pair arrays stay small whatever the map's orientation. Only the
    # bounds of the longest axis are needed; it is never built as an array.
    perm = sorted(range(3), key=lambda a: clipped[a][1] - clipped[a][0])
    a0, a1 = (
        np.arange(clipped[a][0], clipped[a][1] + 1, dtype=np.int64) for a in perm[:2]
    )
    lo2, hi2 = clipped[perm[2]]
    rows = max(1, _OFFSET_CHUNK_ENTRIES // max(a1.size, 1))

    def runs(i_vals: NDArray[Any]) -> Tuple[NDArray[Any], NDArray[Any]]:
        """Start and length of the run of offsets along a2 for each (i, j)."""
        rem = r2 - i_vals[:, None] ** 2 - a1[None, :] ** 2
        k_max = _floor_sqrt(np.maximum(rem, 0))
        first = np.maximum(lo2, -k_max)
        length = np.where(rem >= 0, np.minimum(hi2, k_max) - first + 1, 0)
        return first, np.maximum(length, 0)

    n_offsets = 0
    for s in range(0, a0.size, rows):
        n_offsets += int(runs(a0[s : s + rows])[1].sum())
    needed = (
        n_offsets * _OFFSET_BYTES_PER_ENTRY
        + _OFFSET_CHUNK_ENTRIES * _OFFSET_CHUNK_BYTES_PER_ENTRY
    )
    if needed > _OFFSET_BUILD_BYTES:
        raise ValueError(
            f"a disk of radius {r_table} bins on a map of shape {shape} holds "
            f"{n_offsets:,} bin offsets, needing about {needed / 2**20:,.0f} MiB "
            f"(limit {_OFFSET_BUILD_BYTES / 2**20:,.0f} MiB); use a smaller "
            "max_radius or larger bins"
        )

    offsets = np.empty((n_offsets, 3), dtype=np.int32)
    d2 = np.empty(n_offsets, dtype=np.int64)
    filled = 0
    for i in a0:
        first, length = runs(np.array([i]))
        first, length = first[0], length[0]
        js = np.flatnonzero(length)
        if not js.size:
            continue
        # The row's runs, laid end to end, are built one chunk at a time; a
        # run that crosses a chunk boundary (or is longer than a chunk) is
        # split there, so no block holds more than one chunk of offsets.
        run_len = length[js]
        run_end = np.cumsum(run_len)
        run_start = run_end - run_len
        total = int(run_end[-1])
        for s in range(0, total, _OFFSET_CHUNK_ENTRIES):
            e = min(s + _OFFSET_CHUNK_ENTRIES, total)
            q = slice(
                int(np.searchsorted(run_end, s, side="right")),
                int(np.searchsorted(run_start, e, side="left")),
            )
            lens = np.minimum(run_end[q], e) - np.maximum(run_start[q], s)
            n = e - s
            # entry at stream position p of run j: first[j] + p - run_start[j]
            k = np.repeat(first[js[q]] - run_start[q] + s, lens) + np.arange(n)
            jj = np.repeat(a1[js[q]], lens)
            block = np.empty((n, 3), dtype=np.int32)
            block[:, perm[0]] = i
            block[:, perm[1]] = jj
            block[:, perm[2]] = k
            offsets[filled : filled + n] = block
            d2[filled : filled + n] = i * i + jj * jj + k * k
            filled += n
    order = np.lexsort((offsets[:, 2], offsets[:, 1], offsets[:, 0], d2))
    offsets, d2 = np.ascontiguousarray(offsets[order]), d2[order]
    del order
    radii = np.arange(1, r_table + 1, dtype=np.int64)
    cut = np.searchsorted(d2, radii * radii, side="right").astype(np.int64)
    offsets.setflags(write=False)
    cut.setflags(write=False)

    size = offsets.nbytes + cut.nbytes
    if size <= _OFFSET_CACHE_BYTES:
        _offset_cache[key] = (offsets, cut)
        total = sum(a.nbytes + b.nbytes for a, b in _offset_cache.values())
        while total > _OFFSET_CACHE_BYTES:
            _, (a, b) = _offset_cache.popitem(last=False)
            total -= a.nbytes + b.nbytes
    return offsets, cut


def _adaptive_kernel(
    spk, units, occ, alpha, offsets, cut, max_radius, circular, fallback,
    rate, radius, sm_spk, sm_occ,
):
    """Numba kernel. ``spk``: (n_units, n0, n1, n2); ``occ``: (n0, n1, n2).

    Only the units listed in ``units`` are estimated, in place in the output
    arrays (same shape as ``spk``); other units are left untouched.

    ``cut`` covers radii up to the one whose disk holds the whole map; up to
    ``max_radius`` the pooled counts then stay the same, so the first radius
    meeting the criterion is found in closed form.
    """
    _, n0, n1, n2 = spk.shape
    n_bins = n0 * n1 * n2
    n_radii = cut.shape[0]
    for t in prange(units.shape[0] * n_bins):
        q = t // n_bins
        u = units[q]
        b = t - q * n_bins
        i0 = b // (n1 * n2)
        rem = b - i0 * n1 * n2
        i1 = rem // n2
        i2 = rem - i1 * n2
        if occ[i0, i1, i2] <= 0.0:
            continue  # unvisited bins are not estimated (stay NaN)
        s_sum = 0.0
        n_sum = 0.0
        v_sum = 0.0
        k = 0
        passed = False
        for r in range(1, n_radii + 1):
            stop = cut[r - 1]
            while k < stop:
                j0 = i0 + offsets[k, 0]
                j1 = i1 + offsets[k, 1]
                j2 = i2 + offsets[k, 2]
                k += 1
                if circular[0]:
                    j0 = j0 % n0
                elif j0 < 0 or j0 >= n0:
                    continue
                if circular[1]:
                    j1 = j1 % n1
                elif j1 < 0 or j1 >= n1:
                    continue
                if circular[2]:
                    j2 = j2 % n2
                elif j2 < 0 or j2 >= n2:
                    continue
                o = occ[j0, j1, j2]
                s_sum += spk[u, j0, j1, j2]
                n_sum += o
                if o > 0.0:
                    v_sum += 1.0
            # same expression as the MATLAB reference: alpha / (sqrt(s) * n) <= r
            if s_sum > 0.0 and n_sum > 0.0 and alpha / (np.sqrt(s_sum) * n_sum) <= r:
                rate[u, i0, i1, i2] = s_sum / n_sum
                radius[u, i0, i1, i2] = r
                sm_spk[u, i0, i1, i2] = s_sum / v_sum
                sm_occ[u, i0, i1, i2] = n_sum / v_sum
                passed = True
                break
        if not passed and max_radius > n_radii and s_sum > 0.0 and n_sum > 0.0:
            # The criterion failed at n_radii, so the first passing radius is
            # the smallest integer at least as large as alpha / (sqrt(s) * n).
            r_pass = np.ceil(alpha / (np.sqrt(s_sum) * n_sum))
            if r_pass <= max_radius:
                rate[u, i0, i1, i2] = s_sum / n_sum
                radius[u, i0, i1, i2] = r_pass
                sm_spk[u, i0, i1, i2] = s_sum / v_sum
                sm_occ[u, i0, i1, i2] = n_sum / v_sum
                passed = True
        if not passed:
            if fallback == 0:
                rate[u, i0, i1, i2] = 0.0
                sm_spk[u, i0, i1, i2] = 0.0
                sm_occ[u, i0, i1, i2] = 0.0
            elif fallback == 2 and n_sum > 0.0:
                rate[u, i0, i1, i2] = s_sum / n_sum
                radius[u, i0, i1, i2] = max_radius
                sm_spk[u, i0, i1, i2] = s_sum / v_sum
                sm_occ[u, i0, i1, i2] = n_sum / v_sum


_kernel = numba.njit(parallel=True, cache=True)(_adaptive_kernel)


def adaptive_smooth(
    spike_counts: NDArray[Any],
    occupancy: NDArray[Any],
    alpha: float = 200.0,
    max_radius: Optional[float] = None,
    fallback: str = "zero",
    circular: Union[bool, Sequence[bool]] = False,
    return_details: bool = False,
    parallel: bool = True,
) -> Union[NDArray[Any], AdaptiveSmoothResult]:
    """Adaptively smooth binned firing-rate maps (Skaggs et al., 1996).

    For every visited bin, a disk centred on the bin is grown one bin at a
    time (radius ``r = 1, 2, ...`` bins) until

        r >= alpha / (N_occ(r) * sqrt(N_spikes(r)))

    where ``N_occ(r)`` is the occupancy and ``N_spikes(r)`` the spike count
    summed over all bins whose centres lie within ``r`` bins of the target
    bin. The rate assigned to the bin is ``N_spikes(r) / N_occ(r)``. Bins with
    plenty of data are smoothed
    little, sparsely sampled or low-rate regions are smoothed more, trading
    blurring error against sampling error.

    The discretisation matches the MATLAB function
    ``scanpix.maps.adaptiveSmooth`` (scaNpix toolbox): integer
    radius steps starting at 1, a flat disk containing bins whose centre
    distance is ``<= r``, no padding beyond the map edges, unvisited bins
    left unestimated, and a maximum radius of half the largest map dimension.

    Parameters
    ----------
    spike_counts : np.ndarray
        Spike counts per bin, shape ``occupancy.shape`` or
        ``(n_units, *occupancy.shape)``. NaNs are treated as 0. Counts in
        bins without occupancy are pooled like any other, as in scaNpix;
        remove them first if spike positions and occupancy come from
        different sources (`SpatialMap` does).
    occupancy : np.ndarray
        Occupancy per bin (1-3 dimensions), normally in seconds. Bins with zero
        (or NaN) occupancy are treated as unvisited.
    alpha : float, optional
        Scaling parameter; larger values smooth more. Default 200, the
        default of ``scanpix.maps.adaptiveSmooth``. With occupancy in seconds
        this also equals alpha = 10000 with occupancy in 50 Hz position
        samples (Henriksen et al., 2010; BNT default). To convert an alpha defined with occupancy in
        samples at ``fs`` Hz, divide it by ``fs``. Skaggs et al. (1996) wrote
        the criterion as ``N_spikes > A / (N_occ**2 * r**2)`` with
        ``A = 1e6`` and 20 Hz samples, i.e. ``alpha = sqrt(A) / 20 = 50``.
    max_radius : float, optional
        Largest radius (in bins) to try. Default ``max(occupancy.shape) / 2``,
        and at least 1.
    fallback : {"zero", "nan", "max_radius"}, optional
        Value for visited bins that never satisfy the criterion: 0 (default,
        as in scaNpix and BNT), NaN (as in ``rates_adaptivesmooth.m``), or the
        estimate over the largest disk.
    circular : bool or sequence of bool, optional
        Whether each axis wraps around (e.g. head direction or a circular
        track). A single bool applies to all axes. Default False. Distances
        along a circular axis are measured the short way round, and a disk
        wider than the circle counts each bin once. This differs from
        scaNpix, whose circular filtering counts bins again once the disk
        wraps past them; the two agree while the radius stays below half the
        circle. Once the disk covers the map its counts stop changing, but
        larger radii are still tried against the criterion.
    return_details : bool, optional
        If True, return an `AdaptiveSmoothResult` with the radius map
        and the smoothed spike/occupancy maps. Default False.
    parallel : bool, optional
        Use multi-threaded numba. Set False when calling from already-parallel
        code (e.g. joblib shuffles). Default True.

    Returns
    -------
    np.ndarray or AdaptiveSmoothResult
        Smoothed rate map(s) with the shape of ``spike_counts``; NaN in
        unvisited bins. Units are spikes per occupancy unit (Hz for seconds).
        Units with no spikes get a rate of 0 in all visited bins.

    Notes
    -----
    The radius is measured in bins, so bins should have the same physical
    size along every axis.

    References
    ----------
    - Skaggs WE, McNaughton BL, Wilson MA, Barnes CA (1996). Theta phase
      precession in hippocampal neuronal populations and the compression of
      temporal sequences. Hippocampus 6:149-172.
    - Henriksen EJ, Colgin LL, Barnes CA, Witter MP, Moser MB, Moser EI
      (2010). Spatial representation along the proximodistal axis of CA1.
      Neuron 68:127-137.
    - scaNpix, ``+scanpix/+maps/adaptiveSmooth.m``:
      https://github.com/LaurenzMuessig/scaNpix
    - ``scan/rates_adaptivesmooth.m``: https://github.com/isavars/IV_phd

    Examples
    --------
    >>> import numpy as np
    >>> from neuro_py.tuning.smoothing import adaptive_smooth
    >>> rng = np.random.default_rng(0)
    >>> occupancy = rng.uniform(0.1, 2.0, size=(20, 20))  # seconds
    >>> spikes = rng.poisson(3.0 * occupancy)
    >>> rate = adaptive_smooth(spikes, occupancy, alpha=200)
    >>> rate.shape
    (20, 20)
    """
    occ = np.asarray(occupancy, dtype=np.float64)
    spk = np.asarray(spike_counts, dtype=np.float64)
    if occ.ndim < 1 or occ.ndim > 3:
        raise ValueError("occupancy must have 1, 2 or 3 dimensions")
    if spk.shape == occ.shape:
        single = True
        spk = spk[None]
    elif spk.ndim == occ.ndim + 1 and spk.shape[1:] == occ.shape:
        single = False
    else:
        raise ValueError(
            f"spike_counts shape {spk.shape} must equal occupancy shape {occ.shape} "
            "or be (n_units, *occupancy.shape)"
        )
    alpha = _positive_scalar(alpha, "alpha")
    if fallback not in _FALLBACKS:
        raise ValueError(f"fallback must be one of {sorted(_FALLBACKS)}")

    occ = np.where(np.isnan(occ), 0.0, occ)
    spk = np.where(np.isnan(spk), 0.0, spk)
    if (occ < 0).any() or (spk < 0).any():
        raise ValueError("spike_counts and occupancy must be non-negative")

    ndim = occ.ndim
    if np.isscalar(circular) or isinstance(circular, (bool, np.bool_)):
        circ = [bool(circular)] * ndim
    else:
        circ = [bool(c) for c in circular]
        if len(circ) != ndim:
            raise ValueError("circular must be a bool or have one entry per axis")
    circ3 = np.array([False] * (3 - ndim) + circ, dtype=np.bool_)

    if max_radius is None:
        n_radii = max(int(np.floor(max(occ.shape) / 2.0)), 1)
    else:
        n_radii = int(np.floor(max_radius))
        if n_radii < 1:
            raise ValueError("max_radius must be at least 1 bin")

    shape3 = (1,) * (3 - ndim) + occ.shape
    offsets, cut = _disk_offsets(
        tuple(int(n) for n in shape3), tuple(bool(c) for c in circ3), n_radii
    )
    occ3 = np.ascontiguousarray(occ.reshape(shape3))
    spk4 = np.ascontiguousarray(spk.reshape((spk.shape[0],) + shape3))
    out = [np.full(spk4.shape, np.nan) for _ in range(4)]

    # Units without spikes never meet the criterion, so their disks would
    # grow to the largest radius in every bin; their estimate is exact anyway.
    silent = spk4.reshape(spk4.shape[0], -1).sum(axis=1) == 0
    active = np.flatnonzero(~silent)
    if active.size:
        n_threads = numba.get_num_threads()
        if not parallel:
            numba.set_num_threads(1)
        try:
            _kernel(
                spk4, active, occ3, alpha, offsets, cut,
                n_radii, circ3, _FALLBACKS[fallback], *out,
            )
        finally:
            numba.set_num_threads(n_threads)
    rate, radius, sm_spk, sm_occ = out

    # units without spikes: exact estimate is 0 everywhere visited
    if silent.any():
        visited = np.broadcast_to(occ3 > 0, spk4.shape[1:])
        for arr in (rate, sm_spk):
            arr[silent] = np.where(visited, 0.0, np.nan)
        radius[silent] = np.nan
        sm_occ[silent] = np.where(visited, occ3, np.nan)

    rate, radius, sm_spk, sm_occ = (a.reshape((-1,) + occ.shape) for a in out)
    if single:
        rate, radius, sm_spk, sm_occ = rate[0], radius[0], sm_spk[0], sm_occ[0]
    if return_details:
        return AdaptiveSmoothResult(rate, radius, sm_spk, sm_occ)
    return rate


# ---------------------------------------------------------------------------
# Binless (sample-based) adaptive smoothing, as in BNT mapAdaptiveSmoothing
# ---------------------------------------------------------------------------
class SampleAdaptiveSmoothResult(NamedTuple):
    """Output of `adaptive_smooth_from_samples`.

    Attributes
    ----------
    rate : np.ndarray
        Adaptively smoothed firing rate in Hz, shape ``(*n_bins)`` for one unit
        or ``(n_units, *n_bins)``.
    edges : list of np.ndarray
        Bin edges along each dimension (useful when the grid was derived from
        the data with ``bin_size``).
    radius : np.ndarray
        Disk radius (in bins) used for each bin; NaN where the criterion was
        never met (``max_radius`` with ``fallback="max_radius"``).
    spike_count : np.ndarray
        Number of spikes inside the disk; 0 where the criterion was never met
        (unless ``fallback="max_radius"``).
    occupancy : np.ndarray
        Time (s) spent inside the disk, i.e. the BNT ``posPdf`` before
        normalisation; 0 where the criterion was never met (unless
        ``fallback="max_radius"``).
    """

    rate: NDArray[Any]
    edges: List[NDArray[Any]]
    radius: NDArray[Any]
    spike_count: NDArray[Any]
    occupancy: NDArray[Any]


@numba.njit(parallel=True, cache=True)
def _disk_cumcounts(points, centres, radsq):
    """counts[b, r] = number of points with squared distance <= radsq[r] to centre b."""
    n_centres = centres.shape[0]
    n_radii = radsq.shape[0]
    out = np.zeros((n_centres, n_radii), dtype=np.int64)
    for b in prange(n_centres):
        for k in range(points.shape[0]):
            d2 = 0.0
            for a in range(points.shape[1]):
                d = points[k, a] - centres[b, a]
                d2 += d * d
            if d2 <= radsq[n_radii - 1]:
                # first radius whose square is >= d2
                out[b, np.searchsorted(radsq, d2)] += 1
        for r in range(1, n_radii):
            out[b, r] += out[b, r - 1]
    return out


def _positive_scalar(value: Any, name: str) -> float:
    """Return ``value`` as a float, raising unless it is a positive real scalar."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a positive scalar")
    out = float(value)
    if not out > 0:
        raise ValueError(f"{name} must be a positive scalar")
    return out


def _as_points(arr: ArrayLike, n_dims: Optional[int], name: str) -> NDArray[Any]:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim == 1:
        out = out[:, None]
    if out.ndim != 2:
        raise ValueError(f"{name} must have shape (n_samples,) or (n_samples, n_dims)")
    if n_dims is None and not 1 <= out.shape[1] <= 3:
        raise ValueError(
            f"{name} has {out.shape[1]} columns; expected (n_samples, n_dims) with "
            "1-3 dims (transpose nelpy-style (n_dims, n_samples) data)"
        )
    if n_dims is not None and out.shape[1] != n_dims:
        raise ValueError(f"{name} must have {n_dims} column(s), like positions")
    return out[~np.isnan(out).any(axis=1)]


def _nominal_bin_width(edges: NDArray[np.float64], given: NDArray[Any]) -> float:
    """Width of equally spaced ``edges``, checked against the whole grid.

    The width comes from the full span. Every edge must lie on that grid up
    to the rounding of the edges in their own precision (``given``'s dtype),
    and that rounding must be small next to the width, or the grid could
    not be told apart from unequal bins.
    """
    n = edges.size - 1
    width = (edges[-1] - edges[0]) / n
    dtype = given.dtype if np.issubdtype(given.dtype, np.floating) else np.float64
    scale = float(np.abs(edges).max())
    rounding = 2 * float(np.spacing(np.asarray(scale, dtype=dtype)))
    if rounding > 0.01 * width:
        raise ValueError(
            f"bin edges in {np.dtype(dtype).name} cannot resolve bins of width "
            f"{width:.6g} at coordinates near {scale:.6g}; pass float64 edges"
        )
    deviation = np.abs(edges - (edges[0] + width * np.arange(n + 1))).max()
    if deviation > rounding + 1e-9 * width:
        raise ValueError("all bins must have the same width")
    return float(width)


def adaptive_smooth_from_samples(
    positions: NDArray[Any],
    spike_positions: Union[NDArray[Any], Sequence[NDArray[Any]]],
    fs: float,
    bin_size: Optional[float] = None,
    edges: Optional[Union[NDArray[Any], Sequence[NDArray[Any]]]] = None,
    alpha: float = 200.0,
    max_radius: Optional[float] = None,
    fallback: str = "zero",
    min_time: float = 0.0,
) -> SampleAdaptiveSmoothResult:
    """Adaptively smoothed rate maps from raw position samples (as in BNT).

    Port of ``analyses.mapAdaptiveSmoothing`` from the Behavioural Neurology
    Toolbox (BNT), generalised to 1-3 dimensions. Unlike
    `adaptive_smooth`, nothing is binned first: for every bin centre a disk
    of radius ``r * w`` (``w`` = bin width, ``r = 1, 2, ...``) is grown until

        r >= alpha * fs / (n(r) * sqrt(s(r)))

    where ``n(r)`` is the number of position samples and ``s(r)`` the number
    of spikes within the disk. The rate is ``s * fs / n`` (Hz).

    BNT behaviour that is kept:

    - every bin is estimated, including bins the animal never entered (mask
      them yourself, e.g. with an occupancy histogram, if needed);
    - the default grid starts at the minimum position, with
      ``ceil((max - min) / bin_size)`` bins per dimension;
    - the default maximum radius is the largest number of bins along any
      dimension;
    - ``min_time`` is compared with the time spent inside the disk (BNT
      ``posPdf``), which is 0 where the criterion was never met.

    Parameters
    ----------
    positions : np.ndarray
        Position samples, shape ``(n_samples,)`` or ``(n_samples, n_dims)``
        with 1-3 dims, sampled at ``fs``. Samples containing NaN are ignored.
        Restrict to running periods beforehand if needed.
    spike_positions : np.ndarray or sequence of np.ndarray
        Position of the animal at each spike, shape ``(n_spikes,)`` or
        ``(n_spikes, n_dims)`` for one unit, or a list with one such array per
        unit (e.g. ``np.interp(spike_times, t, x)``). Several units, or several
        shuffles of one unit, in one call share the occupancy computation.
    fs : float
        Position sampling rate (Hz).
    bin_size : float, optional
        Bin width (same units as positions), used with the BNT default grid.
        Give either ``bin_size`` or ``edges``.
    edges : np.ndarray or sequence of np.ndarray, optional
        Bin edges, one array per dimension (an array alone for 1D). Bins must
        all have the same width.
    alpha : float, optional
        Scaling parameter with occupancy in seconds (larger = smoother).
        Default 200, equal to BNT's default ``alphaValue = 10000`` with 50 Hz
        positions (BNT alpha in samples = ``alpha * fs``).
    max_radius : float, optional
        Largest radius in bins. Default: the largest number of bins along any
        dimension (BNT).
    fallback : {"zero", "nan", "max_radius"}, optional
        Rate where the criterion is never met: 0 (default, BNT), NaN, or the
        estimate over the largest disk. Units without spikes never meet the
        criterion, so they get this value everywhere.
    min_time : float, optional
        Bins whose disk occupancy (s) is below this become NaN. Default 0.

    Returns
    -------
    SampleAdaptiveSmoothResult
        Named tuple ``(rate, edges, radius, spike_count, occupancy)``. Maps
        have shape ``(*n_bins)`` for one unit or ``(n_units, *n_bins)``, with
        the first axis along the first position column (x), unlike BNT's
        ``map.z`` which is (y, x).

    Notes
    -----
    Cost is O(n_bins x (n_samples + n_spikes)) per call; the occupancy part
    is computed once for all units.

    References
    ----------
    - Skaggs WE, McNaughton BL, Wilson MA, Barnes CA (1996). Hippocampus
      6:149-172.
    - Henriksen EJ, Colgin LL, Barnes CA, Witter MP, Moser MB, Moser EI
      (2010). Neuron 68:127-137.
    - Behavioural Neurology Toolbox (BNT), ``+analyses/mapAdaptiveSmoothing.m``,
      as distributed in https://github.com/kavli-ntnu/MINI2P_toolbox
      (``Analysis/+analyses/mapAdaptiveSmoothing.m``).

    Examples
    --------
    >>> import numpy as np
    >>> from neuro_py.tuning.smoothing import adaptive_smooth_from_samples
    >>> rng = np.random.default_rng(0)
    >>> pos = rng.uniform(0, 100, size=(5000, 2))
    >>> spk = pos[rng.random(5000) < 0.05]
    >>> res = adaptive_smooth_from_samples(pos, spk, fs=50, bin_size=10)
    >>> res.rate.shape
    (10, 10)
    """
    fs = _positive_scalar(fs, "fs")
    alpha = _positive_scalar(alpha, "alpha")
    if fallback not in _FALLBACKS:
        raise ValueError(f"fallback must be one of {sorted(_FALLBACKS)}")

    pos = _as_points(positions, None, "positions")
    n_dims = pos.shape[1]
    if pos.shape[0] == 0:
        raise ValueError("positions contain no valid (non-NaN) samples")

    spike_list: List[ArrayLike]
    if isinstance(spike_positions, np.ndarray) or (
        len(spike_positions) > 0 and np.ndim(spike_positions[0]) == 0
    ):
        single = True
        spike_list = [spike_positions]
    else:
        single = False
        spike_list = list(spike_positions)
    spikes = [_as_points(sp, n_dims, "spike_positions") for sp in spike_list]

    # grid
    if (bin_size is None) == (edges is None):
        raise ValueError("give exactly one of bin_size or edges")
    if edges is None:
        w = _positive_scalar(bin_size, "bin_size")
        grid: List[NDArray[Any]] = []
        for a in range(n_dims):
            start = pos[:, a].min()
            n = max(int(np.ceil((pos[:, a].max() - start) / w)), 1)
            grid.append(start + w * np.arange(n + 1))
    else:
        edge_seq: List[ArrayLike] = (
            [edges] if isinstance(edges, np.ndarray) and edges.ndim == 1 else list(edges)
        )
        given = [np.asarray(e) for e in edge_seq]
        grid = [np.asarray(e, dtype=np.float64) for e in given]
        if len(grid) != n_dims or any(e.ndim != 1 or e.size < 2 for e in grid):
            raise ValueError("edges must give one 1D array (>= 2 edges) per dimension")
        widths = np.concatenate([np.diff(e) for e in grid])
        if not np.all(np.isfinite(widths) & (widths > 0)):
            raise ValueError("bin edges must be finite and strictly increasing")
        axis_widths = [_nominal_bin_width(e, g) for e, g in zip(grid, given)]
        w = float(np.mean(axis_widths))
        if not np.allclose(axis_widths, w, rtol=1e-6, atol=0):
            raise ValueError("all bins must have the same width")
    shape = tuple(e.size - 1 for e in grid)
    # centres as in BNT: start + (w/2 + k*w), with each axis's width taken
    # from its whole span so rounding of single edges does not accumulate
    steps = (
        [(e[-1] - e[0]) / n for e, n in zip(grid, shape)]
        if edges is not None
        else [w] * n_dims
    )
    centres_1d = [
        e[0] + step * (0.5 + np.arange(n)) for e, step, n in zip(grid, steps, shape)
    ]
    grids = np.meshgrid(*centres_1d, indexing="ij")
    centres = np.ascontiguousarray(np.stack([g.ravel() for g in grids], axis=1))

    if max_radius is None:
        max_radius = max(shape)
    n_radii = int(np.floor(max_radius))
    if n_radii < 1:
        raise ValueError("max_radius must be at least 1 bin")
    # Beyond the radius whose disk reaches every sample from every centre, the
    # counts stop changing; those radii are handled in closed form below.
    span = np.vstack([pos, centres, *[sp for sp in spikes if sp.size]])
    diagonal = float(np.sqrt(((span.max(axis=0) - span.min(axis=0)) ** 2).sum()))
    r_table = max(1, min(n_radii, int(np.ceil(diagonal / w)) + 1))
    if r_table * _SAMPLE_BYTES_PER_ELEMENT > _SAMPLE_CHUNK_BYTES:
        raise ValueError(
            f"positions span {r_table:,} bins, too many radii to compare within "
            f"{_SAMPLE_CHUNK_BYTES / 2**20:,.0f} MiB; use a smaller max_radius or "
            "larger bins"
        )
    radii = np.arange(1, r_table + 1)
    radsq = (radii * w) ** 2

    alpha_samples = alpha * fs
    n_units = len(spikes)
    rate = np.empty((n_units, centres.shape[0]))
    radius = np.empty_like(rate)
    spk_out = np.empty_like(rate)
    occ_out = np.empty_like(rate)
    # Cumulative counts are (bins, radii) matrices; process bin centres in
    # chunks so memory stays bounded on large grids.
    chunk = max(1, _SAMPLE_CHUNK_BYTES // (_SAMPLE_BYTES_PER_ELEMENT * r_table))
    for lo in range(0, centres.shape[0], chunk):
        sl = slice(lo, min(lo + chunk, centres.shape[0]))
        part = np.ascontiguousarray(centres[sl])
        rows = np.arange(part.shape[0])
        n_cum = _disk_cumcounts(pos, part, radsq).astype(np.float64)
        for u, sp in enumerate(spikes):
            s_cum = _disk_cumcounts(sp, part, radsq).astype(np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                # same expression as BNT: r >= alpha / (n * sqrt(s))
                ok = radii[None, :] >= alpha_samples / (n_cum * np.sqrt(s_cum))
            found = ok.any(axis=1)
            first = np.where(found, ok.argmax(axis=1), r_table - 1)
            n = n_cum[rows, first]
            s = s_cum[rows, first]
            r_found = radii[first].astype(np.float64)
            if n_radii > r_table:
                # the criterion failed at r_table, so the first passing radius
                # is the smallest integer >= alpha / (n * sqrt(s))
                with np.errstate(divide="ignore", invalid="ignore"):
                    r_pass = np.ceil(alpha_samples / (n * np.sqrt(s)))
                late = ~found & (n > 0) & (s > 0) & (r_pass <= n_radii)
                found = found | late
                r_found = np.where(late, r_pass, r_found)
                r_found = np.where(found, r_found, float(n_radii))
            keep = found | (fallback == "max_radius")
            with np.errstate(divide="ignore", invalid="ignore"):
                r_u = np.where(keep & (n > 0), s / (n / fs), np.nan)
            if fallback == "zero":
                r_u[~found] = 0.0
            occ_u = np.where(keep, n / fs, 0.0)
            r_u[occ_u < min_time] = np.nan
            rate[u, sl] = r_u
            radius[u, sl] = np.where(keep, r_found, np.nan)
            spk_out[u, sl] = np.where(keep, s, 0.0)
            occ_out[u, sl] = occ_u

    outs = [a.reshape((n_units,) + shape) for a in (rate, radius, spk_out, occ_out)]
    if single:
        outs = [a[0] for a in outs]
    rate, radius, spk_out, occ_out = outs
    return SampleAdaptiveSmoothResult(rate, grid, radius, spk_out, occ_out)


class KernelBandwidthCVResult(NamedTuple):
    """Output of `kernel_bandwidth_cv`.

    Attributes
    ----------
    sigma : np.ndarray
        Selected Gaussian width per unit, in position units. NaN for units
        without spikes.
    candidates : np.ndarray
        Widths that were compared, in position units.
    score : np.ndarray
        Cross-validated squared error of each unit's rate map for each
        candidate width, shape ``(n_units, n_candidates)``, in Hz² when
        occupancy is in seconds. Its expectation is the occupancy-weighted mean
        squared error of the map plus a constant that does not depend on the
        width, so differences between candidates are meaningful but absolute
        values are not.
    """

    sigma: NDArray[Any]
    candidates: NDArray[Any]
    score: NDArray[Any]


def _bin_sizes(bin_size: Union[float, ArrayLike], n_dims: int) -> NDArray[Any]:
    sizes = np.broadcast_to(np.asarray(bin_size, dtype=np.float64), (n_dims,)).copy()
    if not np.all(np.isfinite(sizes) & (sizes > 0)):
        raise ValueError("bin_size must be positive and finite")
    return sizes


def _smoothed_counts_and_occupancy(
    counts: NDArray[Any],
    occupancy: NDArray[Any],
    sigma_bins: NDArray[Any],
    mode: str,
    truncate: float,
) -> Tuple[NDArray[Any], NDArray[Any]]:
    """Gaussian-smooth (n_units, *shape) counts and (*shape) occupancy."""
    from scipy.ndimage import gaussian_filter

    if not np.any(sigma_bins > 0):
        return counts, occupancy
    occ = gaussian_filter(occupancy, sigma=tuple(sigma_bins), mode=mode, truncate=truncate)
    spk = gaussian_filter(
        counts, sigma=(0, *sigma_bins), mode=mode, truncate=truncate
    )
    return spk, occ


def _check_counts_and_occupancy(
    counts: NDArray[Any], occ: NDArray[Any], counts_name: str, occ_name: str
) -> None:
    """Spike counts and dwell times must be non-negative and finite."""
    if not np.all(np.isfinite(occ)) or np.any(occ < 0):
        raise ValueError(f"{occ_name} must be non-negative and finite")
    if not np.all(np.isfinite(counts)) or np.any(counts < 0):
        raise ValueError(f"{counts_name} must be non-negative and finite")


def kernel_ratemap(
    spike_counts: ArrayLike,
    occupancy: ArrayLike,
    sigma: Union[float, ArrayLike],
    bin_size: Union[float, ArrayLike] = 1.0,
    mode: str = "reflect",
    truncate: float = 4.0,
) -> NDArray[Any]:
    """Rate map from Gaussian-smoothed spike counts divided by smoothed occupancy.

    This is the kernel (Nadaraya-Watson) estimate of firing rate as a function
    of position: each bin's rate is a Gaussian-weighted sum of nearby spikes
    divided by the same Gaussian-weighted sum of nearby dwell time. Because the
    numerator and denominator lose the same kernel mass at the edges of the
    explored area, no edge correction is needed.

    Parameters
    ----------
    spike_counts : array_like
        Spike counts per bin, shape ``(n_units, *shape)`` or ``shape`` for one
        unit. Counts in bins without occupancy are ignored.
    occupancy : array_like
        Dwell time per bin (seconds for rates in Hz), shape ``shape``.
    sigma : float or array_like
        Gaussian width in position units, one value for all units or one per
        unit (e.g. ``kernel_bandwidth_cv(...).sigma``). Zero or NaN means no
        smoothing.
    bin_size : float or array_like, optional
        Bin size in position units, one value or one per dimension. Default 1,
        i.e. ``sigma`` in bins.
    mode : str, optional
        Boundary mode of `scipy.ndimage.gaussian_filter`. Default "reflect".
    truncate : float, optional
        Truncate the kernel at this many standard deviations. Default 4.

    Returns
    -------
    np.ndarray
        Firing rate with the shape of ``spike_counts``. Zero where no dwell
        time lies within the kernel's reach.

    Examples
    --------
    >>> counts = np.array([[0, 2, 0], [0, 4, 0]])
    >>> occupancy = np.array([1.0, 1.0, 1.0])
    >>> kernel_ratemap(counts, occupancy, sigma=0).tolist()
    [[0.0, 2.0, 0.0], [0.0, 4.0, 0.0]]
    """
    occ = np.asarray(occupancy, dtype=np.float64)
    counts = np.asarray(spike_counts, dtype=np.float64)
    _check_counts_and_occupancy(counts, occ, "spike_counts", "occupancy")
    single = counts.ndim == occ.ndim
    if single:
        counts = counts[None]
    if counts.shape[1:] != occ.shape:
        raise ValueError(
            "spike_counts must have shape (n_units, *occupancy.shape) or occupancy.shape"
        )
    sizes = _bin_sizes(bin_size, occ.ndim)
    sig = np.broadcast_to(np.asarray(sigma, dtype=np.float64), (counts.shape[0],))
    if np.any(sig < 0) or np.any(np.isinf(sig)):
        raise ValueError("sigma must be non-negative and finite (or NaN)")
    sig = np.where(np.isnan(sig), 0.0, sig)

    counts = np.where(occ > 0, counts, 0.0)
    rate = np.zeros_like(counts)
    for value in np.unique(sig):
        units = sig == value
        spk, den = _smoothed_counts_and_occupancy(
            counts[units], occ, value / sizes, mode, truncate
        )
        rate[units] = np.divide(
            spk, den, out=np.zeros_like(spk), where=np.broadcast_to(den > 0, spk.shape)
        )
    return rate[0] if single else rate


def kernel_bandwidth_cv(
    fold_spike_counts: ArrayLike,
    fold_occupancy: ArrayLike,
    bin_size: Union[float, ArrayLike] = 1.0,
    candidates: Optional[ArrayLike] = None,
    mode: str = "reflect",
    truncate: float = 4.0,
) -> KernelBandwidthCVResult:
    """Choose each unit's smoothing width for `kernel_ratemap` by cross-validation.

    The recording is split into folds, ideally contiguous blocks of time. For
    each fold, a rate map is built from the other folds and compared with the
    held-out spikes. The score for a width is

    .. math:: \\frac{1}{T} \\sum_{k} \\sum_{b} \\frac{(\\hat\\lambda_{-k,b}\\, o_{k,b} - n_{k,b})^2}{o_{k,b}},

    summed over bins ``b`` with held-out occupancy ``o_{k,b} > 0``, where
    ``n_{k,b}`` is the held-out spike count, ``\\hat\\lambda_{-k}`` the map
    from the other folds and ``T`` the total occupancy. If held-out spikes are
    Poisson given position, its expectation is the occupancy-weighted squared
    error of the map plus a constant, so the lowest score estimates the width
    with the most accurate map. This is the spatial analogue of choosing a
    kernel width for a spike train by minimizing an estimate of the integrated
    squared error (Shimazaki & Shinomoto, 2010), with held-out data in place of
    their closed-form estimate, which assumes uniform sampling.

    Parameters
    ----------
    fold_spike_counts : array_like
        Spike counts per fold, shape ``(n_folds, n_units, *shape)``.
    fold_occupancy : array_like
        Dwell time per fold, shape ``(n_folds, *shape)``.
    bin_size : float or array_like, optional
        Bin size in position units, one value or one per dimension. Default 1.
    candidates : array_like, optional
        Widths to compare, in position units. By default 30 log-spaced values
        from half the smallest bin size to the largest extent of the map.
    mode : str, optional
        Boundary mode of `scipy.ndimage.gaussian_filter`. Default "reflect".
    truncate : float, optional
        Truncate the kernel at this many standard deviations. Default 4.

    Returns
    -------
    KernelBandwidthCVResult
        Selected widths, candidates and scores.

    Notes
    -----
    Folds made of contiguous blocks of time keep slow changes in firing and
    correlated position samples on one side of the split; randomly assigned
    samples would make the held-out data too similar to the training data and
    favor too little smoothing.

    Each training map is ``kernel_ratemap`` of the counts and dwell time summed
    over the training folds: counts are kept in bins where the training folds
    together have dwell time, even if the fold the spikes came from has none
    there, as for the final map. Two cases differ from ``kernel_ratemap``:

    - Where the smoothed training dwell time is zero (no training dwell within
      reach of a held-out bin), the prediction is the unit's mean training
      rate, where ``kernel_ratemap`` would give 0.
    - Held-out bins without dwell time contribute nothing to the score, even
      if they hold spikes (for example a spike placed by interpolating
      between position samples).

    At least two folds need dwell time, so that every held-out fold has
    training data; otherwise every width scores the same and a ValueError is
    raised (unless no unit has spikes). Units without spikes get a NaN width;
    a unit with spikes whose scores are not finite raises FloatingPointError.
    Spike counts and occupancy must be non-negative and finite.

    References
    ----------
    Shimazaki H, Shinomoto S (2010). Kernel bandwidth optimization in spike
    rate estimation. J Comput Neurosci 29:171-182.

    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> x = np.arange(50)
    >>> rate = np.stack([np.full(50, 3.0), 0.2 + 20 * np.exp(-((x - 25) ** 2) / 8)])
    >>> occ = np.ones((10, 50))  # 10 folds, 50 bins, 1 s each
    >>> counts = rng.poisson(rate * occ[:, None])  # (10 folds, 2 units, 50 bins)
    >>> sigma = kernel_bandwidth_cv(counts, occ).sigma
    >>> bool(sigma[0] > 10), bool(sigma[1] < 2)  # flat: wide; narrow field: thin
    (True, True)
    """
    occ = np.asarray(fold_occupancy, dtype=np.float64)
    counts = np.asarray(fold_spike_counts, dtype=np.float64)
    if occ.ndim < 2 or counts.ndim != occ.ndim + 1:
        raise ValueError(
            "fold_spike_counts must have shape (n_folds, n_units, *shape) and "
            "fold_occupancy shape (n_folds, *shape)"
        )
    if counts.shape[0] != occ.shape[0] or counts.shape[2:] != occ.shape[1:]:
        raise ValueError("fold_spike_counts and fold_occupancy shapes do not match")
    n_folds, n_units = counts.shape[:2]
    if n_folds < 2:
        raise ValueError("kernel_bandwidth_cv needs at least 2 folds")
    _check_counts_and_occupancy(counts, occ, "fold_spike_counts", "fold_occupancy")
    active = counts.reshape(n_folds, n_units, -1).sum(axis=(0, 2)) > 0
    folds_with_dwell = int(np.count_nonzero(occ.reshape(n_folds, -1).sum(axis=1) > 0))
    if active.any() and folds_with_dwell < 2:
        raise ValueError(
            f"only {folds_with_dwell} fold has dwell time; cross-validation needs at "
            "least 2, so that each held-out fold has training data"
        )
    shape = occ.shape[1:]
    sizes = _bin_sizes(bin_size, len(shape))
    if candidates is None:
        extent = float(np.max(np.asarray(shape) * sizes))
        cand = np.geomspace(sizes.min() / 2, max(extent, sizes.min()), 30)
    else:
        cand = np.unique(np.asarray(candidates, dtype=np.float64).ravel())
        if cand.size == 0 or not np.all(np.isfinite(cand)) or cand[0] < 0:
            raise ValueError("candidates must be non-negative and finite")

    total_occ = occ.sum(axis=0)
    total_counts = np.where(total_occ > 0, counts.sum(axis=0), 0.0)
    score = np.zeros((n_units, cand.size))
    for k in range(n_folds):
        test_occ = occ[k]
        seen = test_occ > 0
        if not seen.any():
            continue
        # summed directly (not total minus held-out) so that bins visited
        # only in the held-out fold have exactly zero training dwell
        train = np.arange(n_folds) != k
        train_occ = occ[train].sum(axis=0)
        train_counts = np.where(train_occ > 0, counts[train].sum(axis=0), 0.0)
        test_counts = counts[k][:, seen]
        o = test_occ[seen]
        mean_rate = train_counts.reshape(n_units, -1).sum(axis=1) / max(
            train_occ.sum(), np.finfo(float).tiny
        )
        for i, s in enumerate(cand):
            spk, den = _smoothed_counts_and_occupancy(
                train_counts, train_occ, s / sizes, mode, truncate
            )
            reach = den[seen] > 0
            lam = np.where(
                reach,
                spk[:, seen] / np.where(reach, den[seen], 1.0),
                mean_rate[:, None],
            )
            score[:, i] += np.sum((lam * o - test_counts) ** 2 / o, axis=1)
    score /= max(total_occ.sum(), np.finfo(float).tiny)

    silent = total_counts.reshape(n_units, -1).sum(axis=1) == 0
    failed = ~silent & ~np.isfinite(score).all(axis=1)
    if failed.any():
        raise FloatingPointError(
            f"cross-validation scores of units {np.flatnonzero(failed).tolist()} "
            "are not finite (the counts or occupancy overflow in float64); "
            "rescale them"
        )
    sigma = cand[np.argmin(score, axis=1)]
    sigma[silent] = np.nan
    return KernelBandwidthCVResult(sigma, cand, score)
