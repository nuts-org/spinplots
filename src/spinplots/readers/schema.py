"""Unified spectrum schema, validation, and nucleus normalization."""

from __future__ import annotations

import re
from numbers import Real
from typing import TYPE_CHECKING, Any, TypedDict

import numpy as np

if TYPE_CHECKING:
    import pandas as pd


class _SpectrumDataCore(TypedDict):
    """Required core keys present on every spectrum dictionary."""

    path: str
    metadata: dict[str, Any]
    ndim: int
    data: np.ndarray
    ppm_scale: np.ndarray | tuple[np.ndarray, np.ndarray]
    hz_scale: np.ndarray | tuple[np.ndarray, np.ndarray] | None
    nuclei: str | tuple[str, str]
    projections: dict[str, np.ndarray] | None
    norm_max: np.ndarray | None
    norm_scans: np.ndarray | None


class SpectrumData(_SpectrumDataCore, total=False):
    """Canonical dictionary schema returned by all SpinPlots NMR readers.

    Core keys (always present):
        path : str
            Source file or directory path.
        metadata : dict[str, Any]
            Provider-specific raw metadata dictionary.
        ndim : int
            Spectrum dimensionality (``1`` or ``2``).
        data : np.ndarray
            Raw spectral intensity array (1D or 2D).
        ppm_scale : np.ndarray | tuple[np.ndarray, np.ndarray]
            Chemical shift axis in ppm (1D array, or ``(f1_ppm, f2_ppm)`` tuple).
        hz_scale : np.ndarray | tuple[np.ndarray, np.ndarray] | None
            Frequency axis in Hz (1D array, ``(f1_hz, f2_hz)`` tuple, or ``None``).
        nuclei : str | tuple[str, str]
            Normalized isotope label (e.g. ``'13C'``) or ``(f1_nucleus, f2_nucleus)``.
        projections : dict[str, np.ndarray] | None
            ``{'f1': ndarray, 'f2': ndarray}`` for 2D spectra, ``None`` for 1D.
        norm_max : np.ndarray | None
            Intensity array normalized by maximum intensity.
        norm_scans : np.ndarray | None
            Intensity array normalized by number of scans (NS), if available.

    GUI / processing-ready optional keys (present on reader outputs, defaulting to ``None``):
        frequency_mhz : float | tuple[float, float] | None
            Spectrometer Larmor frequency in MHz (scalar for 1D, ``(f1, f2)`` for 2D).
        spinrate_hz : float | None
            Magic-angle spinning rate in Hz, if known and > 0.
        experiment_type : str | None
            Lightweight experiment hint inferred from pulse program (e.g. ``'mqmas'``,
            ``'stmas'``, ``'hetcor'``, ``'exsy'``), or ``None`` if unknown.
        processing_steps : list[dict[str, Any]] | None
            Structured log of processing steps applied (``None`` for pre-processed data).
        fit : dict[str, Any] | None
            Structured fit payload, if present.

    Provider-specific optional keys:
        dmfit_dataframe : pd.DataFrame
            Parsed DMFit 1D table (experimental spectrum, model, and line components).
    """

    frequency_mhz: float | tuple[float, float] | None
    spinrate_hz: float | None
    experiment_type: str | None
    processing_steps: list[dict[str, Any]] | None
    fit: dict[str, Any] | None
    dmfit_dataframe: pd.DataFrame


REQUIRED_SPECTRUM_KEYS: frozenset[str] = frozenset(
    {
        "path",
        "metadata",
        "ndim",
        "data",
        "ppm_scale",
        "hz_scale",
        "nuclei",
        "projections",
        "norm_max",
        "norm_scans",
    }
)

_SPECIAL_NUCLEUS_NAMES: dict[str, str] = {
    "proton": "1H",
    "deuterium": "2H",
    "deuteron": "2H",
    "tritium": "3H",
    "triton": "3H",
    "d": "2H",
}

_ELEMENT_SYMBOLS: dict[str, str] = {
    sym.lower(): sym
    for sym in (
        "H",
        "He",
        "Li",
        "Be",
        "B",
        "C",
        "N",
        "O",
        "F",
        "Ne",
        "Na",
        "Mg",
        "Al",
        "Si",
        "P",
        "S",
        "Cl",
        "Ar",
        "K",
        "Ca",
        "Sc",
        "Ti",
        "V",
        "Cr",
        "Mn",
        "Fe",
        "Co",
        "Ni",
        "Cu",
        "Zn",
        "Ga",
        "Ge",
        "As",
        "Se",
        "Br",
        "Kr",
        "Rb",
        "Sr",
        "Y",
        "Zr",
        "Nb",
        "Mo",
        "Tc",
        "Ru",
        "Rh",
        "Pd",
        "Ag",
        "Cd",
        "In",
        "Sn",
        "Sb",
        "Te",
        "I",
        "Xe",
        "Cs",
        "Ba",
        "La",
        "Ce",
        "Pr",
        "Nd",
        "Pm",
        "Sm",
        "Eu",
        "Gd",
        "Tb",
        "Dy",
        "Ho",
        "Er",
        "Tm",
        "Yb",
        "Lu",
        "Hf",
        "Ta",
        "W",
        "Re",
        "Os",
        "Ir",
        "Pt",
        "Au",
        "Hg",
        "Tl",
        "Pb",
        "Bi",
        "Po",
        "At",
        "Rn",
        "Fr",
        "Ra",
        "Ac",
        "Th",
        "Pa",
        "U",
    )
}

_ELEMENT_NAMES: dict[str, str] = {
    "hydrogen": "H",
    "helium": "He",
    "lithium": "Li",
    "beryllium": "Be",
    "boron": "B",
    "carbon": "C",
    "nitrogen": "N",
    "oxygen": "O",
    "fluorine": "F",
    "neon": "Ne",
    "sodium": "Na",
    "magnesium": "Mg",
    "aluminum": "Al",
    "aluminium": "Al",
    "silicon": "Si",
    "phosphorus": "P",
    "sulfur": "S",
    "sulphur": "S",
    "chlorine": "Cl",
    "argon": "Ar",
    "potassium": "K",
    "calcium": "Ca",
    "scandium": "Sc",
    "titanium": "Ti",
    "vanadium": "V",
    "chromium": "Cr",
    "manganese": "Mn",
    "iron": "Fe",
    "cobalt": "Co",
    "nickel": "Ni",
    "copper": "Cu",
    "zinc": "Zn",
    "gallium": "Ga",
    "germanium": "Ge",
    "arsenic": "As",
    "selenium": "Se",
    "bromine": "Br",
    "krypton": "Kr",
    "rubidium": "Rb",
    "strontium": "Sr",
    "yttrium": "Y",
    "zirconium": "Zr",
    "niobium": "Nb",
    "molybdenum": "Mo",
    "ruthenium": "Ru",
    "rhodium": "Rh",
    "palladium": "Pd",
    "silver": "Ag",
    "cadmium": "Cd",
    "indium": "In",
    "tin": "Sn",
    "antimony": "Sb",
    "tellurium": "Te",
    "iodine": "I",
    "xenon": "Xe",
    "cesium": "Cs",
    "caesium": "Cs",
    "barium": "Ba",
    "lanthanum": "La",
    "hafnium": "Hf",
    "tantalum": "Ta",
    "tungsten": "W",
    "rhenium": "Re",
    "osmium": "Os",
    "iridium": "Ir",
    "platinum": "Pt",
    "gold": "Au",
    "mercury": "Hg",
    "thallium": "Tl",
    "lead": "Pb",
    "bismuth": "Bi",
}

_MASS_FIRST_RE = re.compile(r"^(\d+)[-\s_]*([A-Za-z]+)$")
_ELEM_FIRST_RE = re.compile(r"^([A-Za-z]+)[-\s_]*(\d+)$")


def normalize_nucleus(label: str) -> str:
    """Normalize a vendor nucleus label into canonical isotope notation.

    Converts JEOL full element names (``'Carbon13'``, ``'Proton'``,
    ``'Deuterium'``, ``'Aluminum27'``), reversed isotope strings (``'C13'``,
    ``'H1'``), and Bruker angle-bracketed strings (``'<13C>'``) into canonical
    notation such as ``'13C'``, ``'1H'``, ``'2H'``, ``'27Al'``. Already
    canonical labels and ``'Unknown'`` are returned unchanged.

    Parameters
    ----------
    label : str
        Raw nucleus label string from an NMR data file or user input.

    Returns
    -------
    str
        Canonical isotope string (e.g. ``'13C'``) or ``'Unknown'``.
    """
    cleaned = str(label).strip().strip("<>").strip()
    if not cleaned or cleaned.lower() == "unknown":
        return "Unknown"

    lower = cleaned.lower()
    if lower in _SPECIAL_NUCLEUS_NAMES:
        return _SPECIAL_NUCLEUS_NAMES[lower]

    mass: str | None = None
    elem: str | None = None

    if match := _MASS_FIRST_RE.match(cleaned):
        mass, elem = match.group(1), match.group(2)
    elif match := _ELEM_FIRST_RE.match(cleaned):
        elem, mass = match.group(1), match.group(2)

    if mass is not None and elem is not None:
        elem_lower = elem.lower()
        symbol = _ELEMENT_NAMES.get(elem_lower) or _ELEMENT_SYMBOLS.get(elem_lower)
        if symbol is not None:
            return f"{mass}{symbol}"

    return cleaned


def _is_real_number(value: Any) -> bool:
    """Return True for finite real numbers, including numpy scalars, but not bools."""
    return (
        isinstance(value, Real | np.integer | np.floating)
        and not isinstance(value, bool | np.bool_)
        and bool(np.isfinite(value))
    )


def _is_positive_number(value: Any) -> bool:
    return _is_real_number(value) and value > 0


def _is_nonnegative_number(value: Any) -> bool:
    return _is_real_number(value) and value >= 0


def validate_spectrum(spectrum: dict[str, Any]) -> SpectrumData:
    """Validate that a spectrum dictionary conforms to the ``SpectrumData`` schema.

    Parameters
    ----------
    spectrum : dict[str, Any]
        Spectrum dictionary produced by a reader or constructed manually.

    Returns
    -------
    SpectrumData
        The validated spectrum dictionary.

    Raises
    ------
    TypeError
        If *spectrum* is not a dictionary.
    ValueError
        If required keys are missing or field types/shapes are inconsistent.
    """
    if not isinstance(spectrum, dict):
        raise TypeError(f"Spectrum must be a dict, got {type(spectrum).__name__}.")

    missing = REQUIRED_SPECTRUM_KEYS - set(spectrum.keys())
    if missing:
        raise ValueError(
            f"Spectrum missing required key(s): {', '.join(sorted(missing))}."
        )

    if not isinstance(spectrum["path"], str):
        raise ValueError(
            f"Spectrum 'path' must be a str, got {type(spectrum['path']).__name__}."
        )

    if not isinstance(spectrum["metadata"], dict):
        raise ValueError(
            f"Spectrum 'metadata' must be a dict, got {type(spectrum['metadata']).__name__}."
        )

    ndim = spectrum["ndim"]
    if (
        not isinstance(ndim, int | np.integer)
        or isinstance(ndim, bool | np.bool_)
        or ndim not in (1, 2)
    ):
        raise ValueError(f"Spectrum 'ndim' must be 1 or 2, got {ndim!r}.")

    data = spectrum["data"]
    if not isinstance(data, np.ndarray):
        raise ValueError(
            f"Spectrum 'data' must be a numpy.ndarray, got {type(data).__name__}."
        )
    if data.ndim != ndim:
        raise ValueError(
            f"Spectrum 'data' has {data.ndim} dimensions, expected {ndim}."
        )

    for norm_key in ("norm_max", "norm_scans"):
        norm_val = spectrum[norm_key]
        if norm_val is not None:
            if not isinstance(norm_val, np.ndarray):
                raise ValueError(
                    f"Spectrum '{norm_key}' must be a numpy.ndarray or None, "
                    f"got {type(norm_val).__name__}."
                )
            if norm_val.shape != data.shape:
                raise ValueError(
                    f"Spectrum '{norm_key}' shape {norm_val.shape} does not match "
                    f"data shape {data.shape}."
                )

    ppm_scale = spectrum["ppm_scale"]
    hz_scale = spectrum["hz_scale"]
    nuclei = spectrum["nuclei"]
    projections = spectrum["projections"]

    if ndim == 1:
        if not isinstance(ppm_scale, np.ndarray) or ppm_scale.ndim != 1:
            raise ValueError("For 1D spectra, 'ppm_scale' must be a 1D numpy.ndarray.")
        if len(ppm_scale) != data.shape[0]:
            raise ValueError(
                f"1D 'ppm_scale' length ({len(ppm_scale)}) does not match "
                f"data length ({data.shape[0]})."
            )
        if hz_scale is not None:
            if not isinstance(hz_scale, np.ndarray) or hz_scale.ndim != 1:
                raise ValueError(
                    "For 1D spectra, 'hz_scale' must be a 1D numpy.ndarray or None."
                )
            if len(hz_scale) != data.shape[0]:
                raise ValueError(
                    f"1D 'hz_scale' length ({len(hz_scale)}) does not match "
                    f"data length ({data.shape[0]})."
                )
        if not isinstance(nuclei, str):
            raise ValueError(
                f"For 1D spectra, 'nuclei' must be a str, got {type(nuclei).__name__}."
            )
        if projections is not None:
            raise ValueError("For 1D spectra, 'projections' must be None.")
    else:
        if (
            not isinstance(ppm_scale, tuple)
            or len(ppm_scale) != 2
            or not all(isinstance(ax, np.ndarray) and ax.ndim == 1 for ax in ppm_scale)
        ):
            raise ValueError(
                "For 2D spectra, 'ppm_scale' must be a 2-tuple of 1D numpy.ndarrays."
            )
        if len(ppm_scale[0]) != data.shape[0] or len(ppm_scale[1]) != data.shape[1]:
            raise ValueError(
                f"2D 'ppm_scale' lengths ({len(ppm_scale[0])}, {len(ppm_scale[1])}) "
                f"do not match data shape {data.shape}."
            )
        if hz_scale is not None:
            if (
                not isinstance(hz_scale, tuple)
                or len(hz_scale) != 2
                or not all(
                    isinstance(ax, np.ndarray) and ax.ndim == 1 for ax in hz_scale
                )
            ):
                raise ValueError(
                    "For 2D spectra, 'hz_scale' must be a 2-tuple of 1D numpy.ndarrays or None."
                )
            if len(hz_scale[0]) != data.shape[0] or len(hz_scale[1]) != data.shape[1]:
                raise ValueError(
                    f"2D 'hz_scale' lengths ({len(hz_scale[0])}, {len(hz_scale[1])}) "
                    f"do not match data shape {data.shape}."
                )
        if (
            not isinstance(nuclei, tuple)
            or len(nuclei) != 2
            or not all(isinstance(n, str) for n in nuclei)
        ):
            raise ValueError(
                "For 2D spectra, 'nuclei' must be a 2-tuple of str (f1, f2)."
            )
        if projections is not None:
            if (
                not isinstance(projections, dict)
                or "f1" not in projections
                or "f2" not in projections
            ):
                raise ValueError(
                    "For 2D spectra, 'projections' must be a dict with 'f1' and 'f2' keys, or None."
                )
            proj_f1 = projections["f1"]
            proj_f2 = projections["f2"]
            if not isinstance(proj_f1, np.ndarray) or proj_f1.ndim != 1:
                raise ValueError("Projection 'f1' must be a 1D numpy.ndarray.")
            if not isinstance(proj_f2, np.ndarray) or proj_f2.ndim != 1:
                raise ValueError("Projection 'f2' must be a 1D numpy.ndarray.")
            if len(proj_f1) != data.shape[0] or len(proj_f2) != data.shape[1]:
                raise ValueError(
                    f"Projection lengths ({len(proj_f1)}, {len(proj_f2)}) do not match "
                    f"data shape {data.shape}."
                )

    freq = spectrum.get("frequency_mhz")
    if freq is not None:
        if ndim == 1:
            if not _is_positive_number(freq):
                raise ValueError(
                    f"For 1D spectra, 'frequency_mhz' must be a positive number or None, got {freq!r}."
                )
        elif (
            not isinstance(freq, tuple)
            or len(freq) != 2
            or not all(_is_positive_number(f) for f in freq)
        ):
            raise ValueError(
                f"For 2D spectra, 'frequency_mhz' must be a 2-tuple of positive numbers or None, got {freq!r}."
            )

    spinrate = spectrum.get("spinrate_hz")
    if spinrate is not None and not _is_nonnegative_number(spinrate):
        raise ValueError(
            f"Spectrum 'spinrate_hz' must be a non-negative number or None, got {spinrate!r}."
        )

    exp_type = spectrum.get("experiment_type")
    if exp_type is not None and not isinstance(exp_type, str):
        raise ValueError(
            f"Spectrum 'experiment_type' must be a str or None, got {type(exp_type).__name__}."
        )

    steps = spectrum.get("processing_steps")
    if steps is not None and (
        not isinstance(steps, list) or not all(isinstance(s, dict) for s in steps)
    ):
        raise ValueError("Spectrum 'processing_steps' must be a list of dicts or None.")

    fit = spectrum.get("fit")
    if fit is not None and not isinstance(fit, dict):
        raise ValueError(
            f"Spectrum 'fit' must be a dict or None, got {type(fit).__name__}."
        )

    return spectrum  # type: ignore[return-value]
