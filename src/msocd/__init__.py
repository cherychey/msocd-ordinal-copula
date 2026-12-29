"""MSOCD -- Multi-Scale Ordinal--Correlation Descriptor for invariant clustering.

The package implements a training-free feature map for images whose coordinates
are ordinal (rank) statistics of local intensity patterns, evaluated over a
dyadic family of scales.  Because ranks are preserved by every strictly
increasing intensity map ``g``, the descriptor satisfies ``MSOCD(g . I) ==
MSOCD(I)`` exactly, a property that pixel-based and gradient-based descriptors
do not share.

Public API
----------
``MSOCD``            the descriptor itself (``fit_transform`` / ``transform``)
``MSOCDConfig``      configuration dataclass
``feature_names``    human readable names of every output coordinate
``BASELINES``        registry of the competing descriptors used in the paper

See ``paper/main.tex`` for the statistical treatment and ``experiments/`` for
the reproduction scripts.
"""

from __future__ import annotations

__version__ = "1.0.0"

from .descriptors import MSOCD, MSOCDConfig, feature_names  # noqa: F401

__all__ = ["MSOCD", "MSOCDConfig", "feature_names", "__version__"]
