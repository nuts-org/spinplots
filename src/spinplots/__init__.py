"""
SpinPlots: A Python package for plotting NMR data.

This package provides tools for loading NMR data from various providers
and visualizing it with customizable plots.
"""

from __future__ import annotations

from spinplots.io import read_nmr
from spinplots.plot import (
    bruker1d,
    bruker1d_grid,
    bruker2d,
    bruker2d_grid,
    df2d,
    dmfit1d,
    dmfit1d_grid,
    dmfit2d,
    dmfit2d_grid,
)
from spinplots.readers import (
    READERS,
    SpectrumData,
    detect_provider,
    normalize_nucleus,
    register_reader,
    validate_spectrum,
)
from spinplots.spin import Spin, SpinCollection
from spinplots.utils import calculate_projections

__version__ = "0.2.2"

__all__ = [
    "READERS",
    "SpectrumData",
    "Spin",
    "SpinCollection",
    "bruker1d",
    "bruker1d_grid",
    "bruker2d",
    "bruker2d_grid",
    "calculate_projections",
    "detect_provider",
    "df2d",
    "dmfit1d",
    "dmfit1d_grid",
    "dmfit2d",
    "dmfit2d_grid",
    "normalize_nucleus",
    "read_nmr",
    "register_reader",
    "validate_spectrum",
]
