"""Public I/O entry points for reading NMR datasets into SpinCollection objects."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from spinplots.readers import READERS, detect_provider, validate_spectrum
from spinplots.spin import Spin, SpinCollection


def read_nmr(
    path: str | Path | list[str | Path],
    provider: str = "bruker",
    tags: str | list[str] | None = None,
    **kwargs: Any,
) -> SpinCollection:
    """
    Read NMR data from a path or list of paths and return a ``SpinCollection``.

    Parameters
    ----------
    path : str, Path, or list of str/Path
        Path or list of paths to the NMR data file(s) or directory(ies).
    provider : str, optional
        The NMR data provider (``'bruker'``, ``'dmfit'``, any registered custom
        provider, or ``'auto'`` to infer the provider from the path).
        Default is ``'bruker'``.
    tags : str, list of str, or None, optional
        Tag(s) to identify each spectrum. A single string is accepted for a
        single path (e.g. ``tags="glycine"``). For multiple paths, pass a list
        matching the number of paths (e.g. ``tags=["glycine", "alanine"]``).
    **kwargs : Any
        Additional provider-specific keyword arguments forwarded to the reader
        (e.g. ``homonuclear=True`` for Bruker 2D, ``nuclei=("1H", "13C")`` for
        DMFit 2D).

    Returns
    -------
    SpinCollection
        A ``SpinCollection`` containing the loaded spectra.

    Raises
    ------
    ValueError
        If *provider* is unsupported, auto-detection fails, or *tags* length
        does not match the number of paths.
    OSError
        If there are problems reading the underlying files.
    """
    provider = provider.strip().lower()

    if provider != "auto" and provider not in READERS:
        supported = ", ".join(repr(p) for p in sorted(READERS))
        raise ValueError(
            f"Unsupported provider: {provider}. Supported providers: {supported}."
        )

    paths_to_read = path if isinstance(path, list) else [path]

    if isinstance(tags, str):
        tags = [tags]

    if tags is not None and len(tags) != len(paths_to_read):
        raise ValueError("Length of tags must match the number of paths.")

    spins: list[Spin] = []

    for i, p in enumerate(paths_to_read):
        resolved_provider = detect_provider(p) if provider == "auto" else provider
        reader = READERS[resolved_provider]
        spectrum_data = validate_spectrum(reader(str(p), **kwargs))

        tag = tags[i] if tags is not None else None
        spin = Spin(spectrum_data=spectrum_data, provider=resolved_provider, tag=tag)
        spins.append(spin)

    return SpinCollection(spins)


__all__ = ["read_nmr"]
