"""Multi-Scale Ordinal--Correlation Descriptor (MSOCD).

The descriptor maps an image to a vector of *ordinal* statistics evaluated on a
dyadic family of scales.  Three blocks are computed per scale:

``bop``  block ordinal patterns
    The image is subsampled at stride ``s`` and every ``2 x 2`` block is encoded
    by the permutation that sorts its four intensities.  The 24 possible
    permutations are counted, giving a normalised histogram of 24 probabilities.
    This is the multi-scale generalisation of local binary/ordinal pattern
    coding to the full permutation group on four points.

``exc``  neighbour exceedance profile
    For every interior pixel of the stride-``s`` grid, the number of the eight
    neighbours whose intensity exceeds the centre is counted.  The resulting
    histogram on ``{0, ..., 8}`` grades the local extremum structure; it is the
    coarsening of the 256-bin local binary pattern that is stable under noise.

``rac``  rank autocorrelation (rank correlogram)
    The image grid is replaced by its rank transform ``R`` (an exact, distribution
    free normalisation) and the Pearson correlation of ``R`` with its shift by
    each of the eight unit offsets is recorded.  This is a rank-based analogue of
    the autocorrelation function and therefore a rank-based dependence measure.

``ent``  ordinal pattern entropy
    The normalised Shannon entropy of the ``bop`` histogram.

All four blocks are functions of the *ordering* of intensities only.  Hence for
any strictly increasing map ``g`` applied pointwise, ``MSOCD(g(I)) == MSOCD(I)``
exactly (Theorem 1 of the paper); the equality holds numerically up to floating
point representation because ``g`` maps equal values to equal values.

References
----------
Bandt, C. and Pompe, B. (2002). Permutation entropy.  *Physical Review Letters*.
Ojala, T., Pietikainen, M. and Maenpaa, T. (2002). Multiresolution gray-scale and
rotation invariant texture classification with local binary patterns. *IEEE TPAMI*.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations
from typing import Iterable, Sequence

import numpy as np

from .utils import chunks

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

#: The 24 permutations of four points, encoded as ``r0*64 + r1*16 + r2*4 + r3``.
BLOCK_CODES: np.ndarray = np.array(
    sorted(p[0] * 64 + p[1] * 16 + p[2] * 4 + p[3] for p in permutations(range(4))),
    dtype=np.int64,
)
N_BLOCK_PATTERNS: int = BLOCK_CODES.size  # 24

#: Permutation index of every reachable 8-bit code (255 for unreachable codes).
_CODE_TO_PATTERN: np.ndarray = np.full(256, -1, dtype=np.int8)
_CODE_TO_PATTERN[BLOCK_CODES] = np.arange(N_BLOCK_PATTERNS, dtype=np.int8)

#: The eight unit offsets of the Chebyshev ring, in (dy, dx) order.
RING_OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1), (0, 1),
    (1, -1), (1, 0), (1, 1),
)
N_EXCEED_BINS: int = 9  # 0..8 neighbours above the centre

BLOCK_FEATURES = N_BLOCK_PATTERNS   # 24
EXCEED_FEATURES = N_EXCEED_BINS     # 9
RANKAC_FEATURES = len(RING_OFFSETS)  # 8
ENTROPY_FEATURES = 1
FEATURES_PER_SCALE = (BLOCK_FEATURES + EXCEED_FEATURES
                      + RANKAC_FEATURES + ENTROPY_FEATURES)  # 42

#: Smallest usable grid: 2x2 blocks plus one interior pixel for the ring.
MIN_GRID = 3


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


@dataclass
class MSOCDConfig:
    """Configuration of the descriptor.

    Parameters
    ----------
    n_scales:
        Maximum number of dyadic scales.  Scales actually used are the longest
        prefix of ``base_stride * 2**k`` that fits the image (see ``strides_``).
    base_stride:
        Stride of the finest scale, in input pixels.
    block:
        Whether to include the ``bop`` block ordinal pattern histograms.
    exceed:
        Whether to include the ``exc`` neighbour exceedance profiles.
    rankac:
        Whether to include the ``rac`` rank autocorrelations.
    entropy:
        Whether to include the ``ent`` permutation entropies.
    channels:
        ``"gray"``, ``"rgb"`` or ``"auto"``.  ``"auto"`` selects ``"rgb"`` for
        three channel input and ``"gray"`` otherwise.  Note that per-channel
        descriptors keep the exact invariance under per-channel monotone maps,
        whereas the luminance projection does not (Remark 1 of the paper).
    chunk:
        Number of images processed simultaneously; controls peak memory only.
    dtype:
        Accumulator dtype.  ``float64`` is required for exact rank preservation.
    """

    n_scales: int = 3
    base_stride: int = 1
    pyramid_levels: tuple[int, ...] = (1, 2, 4)
    block: bool = True
    exceed: bool = True
    rankac: bool = True
    entropy: bool = True
    channels: str = "auto"
    chunk: int = 512
    dtype: str = "float64"

    def blocks_enabled(self) -> list[str]:
        out = []
        if self.block:
            out.append("bop")
        if self.exceed:
            out.append("exc")
        if self.rankac:
            out.append("rac")
        if self.entropy:
            out.append("ent")
        return out

    def per_cell(self) -> int:
        """Coordinates contributed by one pyramid cell."""
        return (BLOCK_FEATURES * int(self.block)
                + EXCEED_FEATURES * int(self.exceed))

    def per_scale_extra(self) -> int:
        """Coordinates contributed once per scale (not per pyramid cell)."""
        return (RANKAC_FEATURES * int(self.rankac)
                + ENTROPY_FEATURES * int(self.entropy))


#: A pyramid cell is used only if its grid is at least this large, so that both
#: the 2x2 blocks and the 3x3 exceedance neighbourhood are well defined.
MIN_CELL = MIN_GRID


def pyramid_cells(h: int, w: int, levels: Sequence[int],
                  min_size: int = MIN_CELL) -> list[tuple[int, int, int, int, int, int]]:
    """Partition a ``h x w`` grid into the levels of a spatial pyramid.

    Returns a list of ``(level, row, col, y0, y1, x0, x1)`` tuples for every cell
    that is large enough to support both descriptor blocks.  Level ``L`` splits
    the grid into ``L x L`` cells, so level 1 is the whole image and reproduces
    the spatially pooled descriptor.  Cells that would be smaller than
    ``min_size`` are dropped, which keeps the layout deterministic for a given
    image shape.
    """
    cells: list[tuple[int, int, int, int, int, int]] = []
    for level in levels:
        if level < 1:
            continue
        ys = np.linspace(0, h, level + 1).astype(int)
        xs = np.linspace(0, w, level + 1).astype(int)
        for i in range(level):
            for j in range(level):
                y0, y1, x0, x1 = int(ys[i]), int(ys[i + 1]), int(xs[j]), int(xs[j + 1])
                if y1 - y0 >= min_size and x1 - x0 >= min_size:
                    cells.append((level, i, j, y0, y1, x0, x1))
    return cells


# --------------------------------------------------------------------------- #
# Low level ordinal machinery
# --------------------------------------------------------------------------- #


def stable_ranks4(v: np.ndarray) -> np.ndarray:
    """Ranks of four values per row, identical to ``argsort(kind='stable')``.

    Uses pairwise comparisons so that only ``O(M)`` bytes are allocated for
    ``M`` blocks, which keeps the whole-image descriptors in cache-friendly
    memory.  Ties are broken by position, exactly as a stable sort would, and
    because a strictly increasing map preserves both strict order and equality
    the result is invariant under such maps.
    """
    m = v.shape[0]
    ranks = np.zeros((m, 4), dtype=np.int16)
    acc = np.empty(m, dtype=np.int16)
    for i in range(4):
        acc[:] = 0
        for j in range(4):
            if i == j:
                continue
            # j < i contributes v_j <= v_i (equal values broken by index),
            # j > i contributes v_j <  v_i.
            acc += (v[:, j] <= v[:, i]) if j < i else (v[:, j] < v[:, i])
        ranks[:, i] = acc
    return ranks


def block_ordinal_histograms(grid: np.ndarray, chunk: int = 512) -> np.ndarray:
    """Histogram of the 24 block ordinal patterns.

    Parameters
    ----------
    grid:
        Array of shape ``(n, h, w)``; typically an image subsampled at a given
        stride.

    Returns
    -------
    ``(n, 24)`` array whose rows sum to one.
    """
    n, h, w = grid.shape
    if h < 2 or w < 2:
        raise ValueError(f"grid too small for 2x2 blocks: {(h, w)}")
    n_blocks = (h - 1) * (w - 1)
    out = np.zeros((n, N_BLOCK_PATTERNS), dtype=np.float64)
    weights = np.array([64, 16, 4, 1], dtype=np.int32)

    for sl in chunks(n, chunk):
        g = grid[sl]
        m = g.shape[0]
        stacked = np.empty((m * n_blocks, 4), dtype=grid.dtype)
        # order of the four block positions: (0,0), (0,1), (1,0), (1,1)
        stacked[:, 0] = g[:, :-1, :-1].reshape(-1)
        stacked[:, 1] = g[:, :-1, 1:].reshape(-1)
        stacked[:, 2] = g[:, 1:, :-1].reshape(-1)
        stacked[:, 3] = g[:, 1:, 1:].reshape(-1)

        ranks = stable_ranks4(stacked)
        codes = ranks.astype(np.int32) @ weights            # (m*n_blocks,)
        img_index = np.repeat(np.arange(m, dtype=np.int64), n_blocks)
        keys = img_index * 256 + codes
        counts = np.bincount(keys, minlength=m * 256).reshape(m, 256)
        hist = counts[:, BLOCK_CODES].astype(np.float64)
        out[sl] = hist / n_blocks
    return out


def exceedance_histograms(grid: np.ndarray, chunk: int = 512) -> np.ndarray:
    """Histogram of the number of neighbours exceeding the centre, in ``0..8``.

    Parameters
    ----------
    grid:
        Array of shape ``(n, h, w)`` with ``h, w >= 3``.

    Returns
    -------
    ``(n, 9)`` array whose rows sum to one.
    """
    n, h, w = grid.shape
    if h < 3 or w < 3:
        raise ValueError(f"grid too small for a 3x3 neighbourhood: {(h, w)}")
    core_h, core_w = h - 2, w - 2
    n_pix = core_h * core_w
    out = np.zeros((n, N_EXCEED_BINS), dtype=np.float64)

    for sl in chunks(n, chunk):
        g = grid[sl]
        m = g.shape[0]
        core = g[:, 1:-1, 1:-1]
        acc = np.zeros((m, core_h, core_w), dtype=np.uint8)
        for dy, dx in RING_OFFSETS:
            neighbour = g[:, 1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx]
            acc += (neighbour > core)
        img_index = np.repeat(np.arange(m, dtype=np.int64), n_pix)
        keys = img_index * N_EXCEED_BINS + acc.reshape(-1)
        counts = np.bincount(keys, minlength=m * N_EXCEED_BINS)
        out[sl] = counts.reshape(m, N_EXCEED_BINS) / n_pix
    return out


def rank_transform(grid: np.ndarray, chunk: int = 512) -> np.ndarray:
    """Per-image rank transform scaled to ``[0, 1]``.

    The returned array contains the same ordering information as the input: two
    arrays that differ by a strictly increasing pointwise map receive identical
    rank transforms.  Ties are resolved by position (stable), which is the same
    convention for both arrays.
    """
    n, h, w = grid.shape
    size = h * w
    out = np.empty((n, h, w), dtype=np.float64)
    denom = float(max(size - 1, 1))
    for sl in chunks(n, chunk):
        flat = grid[sl].reshape(sl.stop - sl.start, size)
        order = np.argsort(flat, axis=1, kind="stable")
        ranks = np.empty(order.shape, dtype=np.float64)
        np.put_along_axis(ranks, order,
                          np.arange(size, dtype=np.float64)[None, :], axis=1)
        out[sl] = (ranks / denom).reshape(order.shape[0], h, w)
    return out


def rank_autocorrelations(grid: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Correlation of the rank transform with each of its eight unit shifts.

    Returns an ``(n, 8)`` array in the order given by :data:`RING_OFFSETS`.
    """
    n, h, w = grid.shape
    if h < 2 or w < 2:
        raise ValueError(f"grid too small for a shifted correlation: {(h, w)}")
    out = np.zeros((n, len(RING_OFFSETS)), dtype=np.float64)

    for sl in chunks(n, chunk):
        r = rank_transform(grid[sl], chunk=chunk)
        m = r.shape[0]
        centred = r - r.mean(axis=(1, 2), keepdims=True)
        variance = (centred ** 2).mean(axis=(1, 2))
        variance = np.where(variance > 0, variance, np.nan)
        for k, (dy, dx) in enumerate(RING_OFFSETS):
            ry = slice(max(dy, 0), h + min(dy, 0))
            sy = slice(max(-dy, 0), h + min(-dy, 0))
            rx = slice(max(dx, 0), w + min(dx, 0))
            sx = slice(max(-dx, 0), w + min(-dx, 0))
            prod = centred[:, ry, rx] * centred[:, sy, sx]
            out[sl, k] = np.nan_to_num(prod.mean(axis=(1, 2)) / variance,
                                       nan=0.0)
    return out


def pattern_entropy(hist: np.ndarray) -> np.ndarray:
    """Normalised Shannon entropy of a categorical histogram, in ``[0, 1]``."""
    h = np.asarray(hist, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(h > 0, h * np.log(h), 0.0)
    h_max = np.log(h.shape[-1])
    return -terms.sum(axis=-1) / h_max if h_max > 0 else np.zeros(h.shape[0])


# --------------------------------------------------------------------------- #
# The descriptor
# --------------------------------------------------------------------------- #


def _to_float(images: np.ndarray, dtype: str) -> np.ndarray:
    a = np.asarray(images)
    if a.dtype == np.dtype(dtype):
        return a
    return a.astype(dtype, copy=False)


def _as_image_batch(images: np.ndarray, channels: str) -> np.ndarray:
    """Normalise input to ``(n, h, w, c)`` float array, applying the channel rule."""
    a = np.asarray(images)
    if a.ndim == 2:
        a = a[None, :, :, None]
    elif a.ndim == 3:
        # ambiguous: (n, h, w) or (h, w, c); treat small trailing axis as channels
        if a.shape[-1] in (1, 3, 4) and a.shape[0] != a.shape[-1]:
            a = a[None, :, :, :]
        else:
            a = a[:, :, :, None]
    elif a.ndim == 4:
        pass
    else:
        raise ValueError(f"expected 2, 3 or 4 dimensions, got {a.ndim}")

    c = a.shape[-1]
    if channels == "auto":
        channels = "rgb" if c == 3 else "gray"
    if channels == "gray":
        if c == 1:
            out = a
        elif c in (3, 4):
            # ITU-R BT.601 luminance.  The weights must be applied in floating
            # point: casting them to the (usually uint8) image dtype would round
            # 0.299 and 0.114 to zero and silently return the green channel.
            w = (np.array([0.299, 0.587, 0.114], dtype=np.float64) if c == 3
                 else np.array([0.299, 0.587, 0.114, 0.0], dtype=np.float64))
            out = (a.astype(np.float64, copy=False) @ w)[..., None]
        else:
            raise ValueError(f"cannot convert {c} channels to gray")
    elif channels == "rgb":
        if c not in (3, 4):
            raise ValueError(f"channels='rgb' needs 3 or 4 channels, got {c}")
        out = a[..., :3]
    else:
        raise ValueError(f"unknown channels rule: {channels!r}")
    return out


def valid_strides(shape: Sequence[int], n_scales: int, base_stride: int) -> list[int]:
    """The longest prefix of dyadic strides whose grids are usable."""
    h, w = int(shape[0]), int(shape[1])
    strides: list[int] = []
    for k in range(int(n_scales)):
        s = int(base_stride) * (2 ** k)
        gh = len(range(0, h, s))
        gw = len(range(0, w, s))
        if min(gh, gw) < MIN_GRID:
            break
        strides.append(s)
    return strides


class MSOCD:
    """Multi-Scale Ordinal--Correlation Descriptor.

    Examples
    --------
    >>> import numpy as np
    >>> from msocd import MSOCD
    >>> X = np.random.default_rng(0).integers(0, 256, size=(4, 28, 28)).astype(np.uint8)
    >>> desc = MSOCD(n_scales=3, pyramid_levels=(1,))
    >>> Z = desc.fit_transform(X)
    >>> Z.shape
    (4, 126)
    >>> # exact invariance under a strictly increasing map
    >>> X2 = (X / 255.0) ** 2.2
    >>> np.abs(desc.transform(X2) - Z).max() < 1e-12
    True
    """

    def __init__(self, **kwargs: object) -> None:
        self.config = MSOCDConfig(**kwargs)  # type: ignore[arg-type]
        self.strides_: list[int] = []
        self.layout_: list[list[tuple[int, int, int, int, int, int]]] = []
        self.per_stride_: list[int] = []
        self.channels_: str = self.config.channels
        self.n_features_: int = 0
        self._fitted = False

    # -- sklearn-ish plumbing -------------------------------------------------

    def get_params(self) -> dict:
        return dict(self.config.__dict__)

    def set_params(self, **kwargs: object) -> "MSOCD":
        for k, v in kwargs.items():
            setattr(self.config, k, v)
        self._fitted = False
        return self

    def fit(self, images: np.ndarray) -> "MSOCD":
        batch = _as_image_batch(images, self.config.channels)
        self.channels_ = ("rgb" if (self.config.channels == "rgb"
                                    or (self.config.channels == "auto"
                                        and batch.shape[-1] == 3))
                          else "gray")
        h, w = batch.shape[1], batch.shape[2]
        self.strides_ = valid_strides((h, w), self.config.n_scales,
                                      self.config.base_stride)
        if not self.strides_:
            raise ValueError(
                f"image shape {(h, w)} is too small for even one scale")
        # Resolve the pyramid for every scale once, so that transform() only
        # has to slice and concatenate.
        self.layout_ = []
        self.per_stride_ = []
        for stride in self.strides_:
            grid_h = len(range(0, h, stride))
            grid_w = len(range(0, w, stride))
            cells = pyramid_cells(grid_h, grid_w, self.config.pyramid_levels)
            if not cells:
                raise ValueError(
                    f"no pyramid cell at stride {stride} fits in a "
                    f"{grid_h}x{grid_w} grid; lower pyramid_levels")
            self.layout_.append(cells)
            self.per_stride_.append(len(cells) * self.config.per_cell()
                                    + self.config.per_scale_extra())
        n_channels = 1 if self.channels_ == "gray" else batch.shape[-1]
        self.n_features_ = int(sum(self.per_stride_) * n_channels)
        self._fitted = True
        return self

    def transform(self, images: np.ndarray) -> np.ndarray:
        if not self._fitted:
            self.fit(images)
        batch = _to_float(_as_image_batch(images, self.channels_), self.config.dtype)
        n, _, _, c = batch.shape
        cfg = self.config
        out = np.empty((n, self.n_features_), dtype=np.float64)
        col = 0

        for scale_index, stride in enumerate(self.strides_):
            grid = batch[:, ::stride, ::stride, :]
            cells = self.layout_[scale_index]
            for ch in range(c):
                g = grid[..., ch]
                piece: list[np.ndarray] = []
                global_hist: np.ndarray | None = None
                for (level, i, j, y0, y1, x0, x1) in cells:
                    cell = g[:, y0:y1, x0:x1]
                    if cfg.block:
                        hist = block_ordinal_histograms(cell, cfg.chunk)
                        piece.append(hist)
                        if level == 1:
                            global_hist = hist
                    if cfg.exceed:
                        piece.append(exceedance_histograms(cell, cfg.chunk))
                if cfg.rankac:
                    piece.append(rank_autocorrelations(g, cfg.chunk))
                if cfg.entropy:
                    if global_hist is None:
                        global_hist = block_ordinal_histograms(g, cfg.chunk)
                    piece.append(pattern_entropy(global_hist)[:, None])
                assert piece, "no descriptor block enabled"
                stacked = np.concatenate(piece, axis=1)
                expected = self.per_stride_[scale_index]
                assert stacked.shape[1] == expected, (stacked.shape, expected)
                out[:, col:col + expected] = stacked
                col += expected
            del grid
        assert col == out.shape[1], (col, out.shape)
        return out

    def fit_transform(self, images: np.ndarray) -> np.ndarray:
        return self.fit(images).transform(images)

    # -- introspection --------------------------------------------------------

    def get_feature_names_out(self) -> list[str]:
        if not self._fitted:
            raise RuntimeError("call fit before requesting feature names")
        return feature_names(self.strides_, self.config, self.layout_,
                             n_channels=1 if self.channels_ == "gray" else 3)

    def describe(self) -> dict:
        """Dimensionality bookkeeping, for logging and the paper's tables."""
        return {
            "config": self.config.__dict__,
            "strides": list(self.strides_),
            "channels": self.channels_,
            "pyramid_cells_per_scale": [len(c) for c in self.layout_],
            "features_per_scale_per_channel": list(self.per_stride_),
            "n_features": self.n_features_,
            "blocks": self.config.blocks_enabled(),
        }

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        c = self.config
        return (f"MSOCD(n_scales={c.n_scales}, base_stride={c.base_stride}, "
                f"pyramid={c.pyramid_levels}, blocks={c.blocks_enabled()}, "
                f"channels={c.channels!r}, strides={self.strides_}, "
                f"n_features={self.n_features_})")


class QuantizedMSOCD(MSOCD):
    """MSOCD computed after rounding intensities to fixed levels.

    This is a *non-invariant sibling* of MSOCD used only as a control in the
    simulation: the architecture, scales, pyramid and blocks are identical,
    but the fixed intensity grid means a monotone tone map can move pixels
    across level boundaries and change the resulting ordering.
    """

    def __init__(self, levels: int = 16, **kwargs: object) -> None:
        self.levels = int(levels)
        super().__init__(**kwargs)

    def _quantise(self, images: np.ndarray) -> np.ndarray:
        a = np.asarray(images, dtype=np.float64)
        if a.size and a.max() > 1.0:
            a = a / 255.0
        a = np.clip(a, 0.0, 1.0)
        q = np.rint(a * (self.levels - 1)) / max(self.levels - 1, 1)
        return q

    def fit(self, images: np.ndarray) -> "QuantizedMSOCD":
        return super().fit(self._quantise(images))

    def transform(self, images: np.ndarray) -> np.ndarray:
        return super().transform(self._quantise(images))

    def fit_transform(self, images: np.ndarray) -> np.ndarray:
        return self.fit(images).transform(images)


def feature_names(strides: Iterable[int], config: MSOCDConfig,
                  layout: Iterable[Iterable[tuple[int, int, int, int, int, int]]],
                  n_channels: int = 1) -> list[str]:
    """Human readable name for every coordinate produced by :class:`MSOCD`."""
    names: list[str] = []
    channel_labels = ["y"] if n_channels == 1 else ["r", "g", "b"]
    for stride, cells in zip(strides, layout):
        for ch in range(n_channels):
            prefix = f"s{stride}"
            if n_channels > 1:
                prefix += f"_{channel_labels[ch]}"
            for (level, i, j, *_rest) in cells:
                cell = f"{prefix}_L{level}c{i}{j}"
                if config.block:
                    names += [f"bop_{cell}_p{k:02d}" for k in range(BLOCK_FEATURES)]
                if config.exceed:
                    names += [f"exc_{cell}_k{k}" for k in range(EXCEED_FEATURES)]
            if config.rankac:
                names += [f"rac_{prefix}_dy{dy:+d}dx{dx:+d}"
                          for dy, dx in RING_OFFSETS]
            if config.entropy:
                names += [f"ent_{prefix}"]
    return names
