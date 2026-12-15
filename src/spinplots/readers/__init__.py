"""NMR spectrum readers, schema definitions, and provider registry."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from spinplots.readers.bruker import read_bruker
from spinplots.readers.dmfit import read_dmfit
from spinplots.readers.schema import (
    REQUIRED_SPECTRUM_KEYS,
    SpectrumData,
    normalize_nucleus,
    validate_spectrum,
)

ReaderFunc = Callable[..., SpectrumData]

READERS: dict[str, ReaderFunc] = {
    "bruker": read_bruker,
    "dmfit": read_dmfit,
}

_BRUKER_MARKERS = ("1r", "2rr", "procs")
_DMFIT_SUFFIXES = frozenset({".ppm", ".asc"})


def register_reader(name: str, reader: ReaderFunc) -> None:
    """Register a custom NMR reader function under *name*.

    Parameters
    ----------
    name : str
        Provider name (stored lowercased). Cannot be empty or ``'auto'``.
    reader : Callable[..., SpectrumData]
        Callable accepting ``(path, **kwargs)`` and returning a ``SpectrumData``
        dictionary.

    Raises
    ------
    ValueError
        If *name* is empty or ``'auto'``.
    TypeError
        If *reader* is not callable.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Reader name must be a non-empty string.")
    key = name.strip().lower()
    if key == "auto":
        raise ValueError("'auto' is reserved for automatic provider detection.")
    if not callable(reader):
        raise TypeError(f"Reader must be callable, got {type(reader).__name__}.")
    READERS[key] = reader


def detect_provider(path: str | Path) -> str:
    """Auto-detect the NMR data provider for *path*.

    Detects Bruker processed directories (containing ``1r``, ``2rr``, or
    ``procs``) and DMFit export files (``.ppm`` or ``.asc``).

    Parameters
    ----------
    path : str or Path
        Path to an NMR data directory or file.

    Returns
    -------
    str
        Detected provider name (e.g. ``'bruker'`` or ``'dmfit'``).

    Raises
    ------
    ValueError
        If *path* does not exist or cannot be matched to a known provider.
    """
    p = Path(path)
    if not p.exists():
        raise ValueError(
            f"Could not auto-detect NMR provider: path does not exist: {path!r}."
        )

    if p.is_dir():
        if any((p / marker).is_file() for marker in _BRUKER_MARKERS):
            return "bruker"
        raise ValueError(f"Could not auto-detect NMR provider for directory: {path!r}.")

    if p.is_file() and p.suffix.lower() in _DMFIT_SUFFIXES:
        return "dmfit"

    raise ValueError(f"Could not auto-detect NMR provider for path: {path!r}.")


__all__ = [
    "READERS",
    "REQUIRED_SPECTRUM_KEYS",
    "ReaderFunc",
    "SpectrumData",
    "detect_provider",
    "normalize_nucleus",
    "read_bruker",
    "read_dmfit",
    "register_reader",
    "validate_spectrum",
]
