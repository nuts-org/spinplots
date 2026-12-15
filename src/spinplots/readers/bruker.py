"""Bruker processed NMR data reader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import nmrglue as ng
import numpy as np

from spinplots._helpers import _validate_kwargs, _warn
from spinplots.readers.schema import (
    SpectrumData,
    normalize_nucleus,
    validate_spectrum,
)

_VALID_BRUKER_KWARGS: frozenset[str] = frozenset({"homonuclear", "homo"})

_EXPERIMENT_PATTERNS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("mqmas", "3qmas", "5qmas"), "mqmas"),
    (("stmas",), "stmas"),
    (("hetcor",), "hetcor"),
    (("exsy",), "exsy"),
    (("noesy",), "noesy"),
    (("hsqc",), "hsqc"),
    (("hmbc",), "hmbc"),
    (("cosy",), "cosy"),
    (("tocsy",), "tocsy"),
    (("inadequate",), "inadequate"),
    (("redor",), "redor"),
    (("cpmas",), "cp"),
)


def _positive_float(value: Any) -> float | None:
    """Convert *value* to a positive float, or return None if unavailable."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if num > 0 else None


def _extract_frequency_mhz(
    dic: dict[str, Any], udic: dict[Any, Any], ndim: int
) -> float | tuple[float, float] | None:
    """Extract spectrometer Larmor frequency in MHz from Bruker metadata."""
    procs_sf = _positive_float(dic.get("procs", {}).get("SF"))
    if ndim == 1:
        return procs_sf or _positive_float(udic.get(0, {}).get("obs"))

    f1_sf = _positive_float(dic.get("proc2s", {}).get("SF")) or _positive_float(
        udic.get(0, {}).get("obs")
    )
    f2_sf = procs_sf or _positive_float(udic.get(1, {}).get("obs"))
    if f1_sf is not None and f2_sf is not None:
        return (f1_sf, f2_sf)
    return None


def _extract_spinrate_hz(dic: dict[str, Any]) -> float | None:
    """Extract MAS spinning rate in Hz from Bruker ``acqus['MASR']``."""
    return _positive_float(dic.get("acqus", {}).get("MASR"))


def _infer_experiment_type(dic: dict[str, Any]) -> str | None:
    """Infer a lightweight experiment hint from Bruker ``acqus['PULPROG']``."""
    pulprog = dic.get("acqus", {}).get("PULPROG")
    if not isinstance(pulprog, str):
        return None
    pp = pulprog.strip().lower()
    if not pp:
        return None

    for tokens, exp_type in _EXPERIMENT_PATTERNS:
        if any(tok in pp for tok in tokens):
            return exp_type

    if pp == "cp" or pp.startswith(("cp.", "cp_", "cp-")):
        return "cp"
    return None


def read_bruker(path: str | Path, **kwargs: Any) -> SpectrumData:
    """Read a single 1D or 2D Bruker processed NMR dataset (``pdata`` directory).

    Parameters
    ----------
    path : str or Path
        Path to the Bruker processed data directory (e.g. ``'exp/pdata/1'``).
    **kwargs : Any
        Optional Bruker-specific arguments:

        - ``homonuclear`` (bool): Alias ``homo``. For 2D homonuclear spectra,
          set the indirect-dimension nucleus label equal to the direct dimension.

    Returns
    -------
    SpectrumData
        Validated spectrum dictionary conforming to the unified schema.

    Raises
    ------
    OSError
        If nmrglue fails to read the Bruker directory.
    ValueError
        If the dataset dimensionality is not 1 or 2.
    """
    _validate_kwargs(kwargs, _VALID_BRUKER_KWARGS, "read_bruker")
    path_str = str(path)

    try:
        dic, data = ng.bruker.read_pdata(path_str)
    except OSError as e:
        raise OSError(f"Problem processing Bruker data at {path_str}: {e}") from e

    udic = ng.bruker.guess_udic(dic, data)
    ndim = udic["ndim"]

    if ndim not in (1, 2):
        raise ValueError(
            f"Unsupported NMR dimensionality: {ndim} found in {path_str}. "
            "Only 1D and 2D are supported."
        )

    max_val = np.max(data)
    norm_max_data = data / max_val if max_val != 0 else data.copy()
    norm_scans_data: np.ndarray | None = None

    if ndim == 1:
        try:
            ns = dic["acqus"]["NS"]
            if ns is not None and ns > 0:
                norm_scans_data = data / ns
            else:
                _warn(
                    f"NS parameter is zero or missing in {path_str}. "
                    "Cannot normalize by scans.",
                )
        except KeyError:
            _warn(
                f"'acqus' or 'NS' key missing in metadata for {path_str}. "
                "Cannot normalize by scans.",
            )

        uc = ng.fileiobase.uc_from_udic(udic, dim=0)
        ppm_scale: np.ndarray | tuple[np.ndarray, np.ndarray] = uc.ppm_scale()
        hz_scale: np.ndarray | tuple[np.ndarray, np.ndarray] = uc.hz_scale()
        nuclei: str | tuple[str, str] = normalize_nucleus(udic[0]["label"])
        projections: dict[str, np.ndarray] | None = None
    else:
        homo = kwargs.get("homonuclear", kwargs.get("homo", False))
        nuclei_x = normalize_nucleus(udic[1]["label"])
        nuclei_y = nuclei_x if homo else normalize_nucleus(udic[0]["label"])
        nuclei = (nuclei_y, nuclei_x)

        uc_y = ng.fileiobase.uc_from_udic(udic, dim=0)
        uc_x = ng.fileiobase.uc_from_udic(udic, dim=1)
        ppm_scale = (uc_y.ppm_scale(), uc_x.ppm_scale())
        hz_scale = (uc_y.hz_scale(), uc_x.hz_scale())
        projections = {
            "f1": np.max(data, axis=1),
            "f2": np.max(data, axis=0),
        }

    spectrum_data: dict[str, Any] = {
        "path": path_str,
        "metadata": dic,
        "ndim": ndim,
        "data": data,
        "ppm_scale": ppm_scale,
        "hz_scale": hz_scale,
        "nuclei": nuclei,
        "projections": projections,
        "norm_max": norm_max_data,
        "norm_scans": norm_scans_data,
        "frequency_mhz": _extract_frequency_mhz(dic, udic, ndim),
        "spinrate_hz": _extract_spinrate_hz(dic),
        "experiment_type": _infer_experiment_type(dic),
        "processing_steps": None,
        "fit": None,
    }
    return validate_spectrum(spectrum_data)
