"""DMFit 1D and 2D spectrum reader."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from spinplots._helpers import _validate_kwargs, _warn
from spinplots.readers.schema import (
    SpectrumData,
    normalize_nucleus,
    validate_spectrum,
)

_VALID_DMFIT_KWARGS: frozenset[str] = frozenset({"nuclei"})
_NUMBER_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def _read_text_single_pass(path: Path) -> str:
    """Read a text file once as bytes; decode UTF-8 (BOM-safe), else Latin-1."""
    raw = path.read_bytes()
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _parse_dmfit_2d(path_str: str, lines: list[str], **kwargs: Any) -> SpectrumData:
    """Parse a 2D DMFit ASCII/ppm export from already-loaded text lines."""
    params: dict[str, str] = {}
    data_start_line: int | None = None
    for i, line in enumerate(lines):
        if "##DATA##" in line:
            data_start_line = i + 1
            break
        if line.startswith("##"):
            parts = line.strip().split("=", 1)
            if len(parts) == 2:
                params[parts[0]] = parts[1]

    if data_start_line is None:
        raise ValueError(f"No '##DATA##' marker found in 2D DMFit file {path_str}.")

    n_f2 = int(float(params.get("##N_F2", "512")))
    n_f1 = int(float(params.get("##N_F1", "512")))

    x0_f2 = float(params.get("##X0_F2", "0"))
    dx_f2 = float(params.get("##dX_F2", "1"))
    x0_f1 = float(params.get("##X0_F1", "0"))
    dx_f1 = float(params.get("##dX_F1", "1"))

    x_axis = np.array([x0_f2 + i * dx_f2 for i in range(n_f2)])
    y_axis = np.array([x0_f1 + i * dx_f1 for i in range(n_f1)])

    data_values: list[float] = []
    for line in lines[data_start_line:]:
        if line.strip():
            data_values.extend(float(val) for val in _NUMBER_RE.findall(line))

    expected_points = n_f1 * n_f2
    if len(data_values) < expected_points:
        _warn(
            f"Expected {expected_points} data points, but found {len(data_values)}. "
            "Padding with zeros.",
        )
        data_values.extend([0.0] * (expected_points - len(data_values)))
    elif len(data_values) > expected_points:
        _warn(
            f"Found {len(data_values)} data points, but expected {expected_points}. "
            "Trimming extra values.",
        )
        data_values = data_values[:expected_points]

    data_matrix = np.array(data_values).reshape(n_f1, n_f2)

    max_val = np.max(data_matrix)
    norm_max = data_matrix / max_val if max_val != 0 else data_matrix.copy()

    raw_nuclei = kwargs.get("nuclei", ("Unknown", "Unknown"))
    if isinstance(raw_nuclei, str):
        norm_nuc = normalize_nucleus(raw_nuclei)
        nuclei: tuple[str, str] = (norm_nuc, norm_nuc)
    else:
        raw_seq = list(raw_nuclei)
        if len(raw_seq) != 2:
            raise ValueError(
                f"Expected 2 nuclei for 2D DMFit spectrum, got {len(raw_seq)}."
            )
        nuclei = (normalize_nucleus(raw_seq[0]), normalize_nucleus(raw_seq[1]))

    spectrum_data: dict[str, Any] = {
        "path": path_str,
        "metadata": {"provider_type": "dmfit", "params": params},
        "ndim": 2,
        "data": data_matrix,
        "ppm_scale": (y_axis, x_axis),
        "hz_scale": None,
        "nuclei": nuclei,
        "projections": {
            "f1": np.max(data_matrix, axis=1),
            "f2": np.max(data_matrix, axis=0),
        },
        "norm_max": norm_max,
        "norm_scans": None,
        "frequency_mhz": None,
        "spinrate_hz": None,
        "experiment_type": None,
        "processing_steps": None,
        "fit": None,
    }
    return validate_spectrum(spectrum_data)


def _parse_dmfit_1d(path_str: str, text: str, **kwargs: Any) -> SpectrumData:
    """Parse a 1D DMFit ASCII/ppm export from already-loaded text."""
    try:
        dmfit_df = pd.read_csv(io.StringIO(text), sep="\t", skiprows=2)
    except Exception as e:
        raise OSError(f"Error reading DMfit data at path {path_str}: {e}") from e

    dmfit_df.columns = dmfit_df.columns.str.replace("##col_ ", "")

    ppm_scale = dmfit_df["ppm"].to_numpy()
    spectrum_data_values = dmfit_df["Spectrum"].to_numpy()

    max_val = np.max(spectrum_data_values)
    norm_max = (
        spectrum_data_values / max_val if max_val != 0 else spectrum_data_values.copy()
    )

    raw_nuclei = kwargs.get("nuclei", "Unknown")
    if not isinstance(raw_nuclei, str):
        raise TypeError(
            "For 1D DMFit spectra, 'nuclei' must be a str, "
            f"got {type(raw_nuclei).__name__}."
        )
    nuclei = normalize_nucleus(raw_nuclei)

    spectrum_data: dict[str, Any] = {
        "path": path_str,
        "metadata": {"provider_type": "dmfit"},
        "ndim": 1,
        "data": spectrum_data_values,
        "ppm_scale": ppm_scale,
        "hz_scale": None,
        "nuclei": nuclei,
        "projections": None,
        "norm_max": norm_max,
        "norm_scans": None,
        "frequency_mhz": None,
        "spinrate_hz": None,
        "experiment_type": None,
        "processing_steps": None,
        "fit": None,
        "dmfit_dataframe": dmfit_df,
    }
    return validate_spectrum(spectrum_data)


def read_dmfit(path: str | Path, **kwargs: Any) -> SpectrumData:
    """Read a single 1D or 2D DMFit ASCII/ppm export file in a single pass.

    Parameters
    ----------
    path : str or Path
        Path to the DMFit export file (``.ppm`` or ``.asc``).
    **kwargs : Any
        Optional DMFit-specific arguments:

        - ``nuclei`` (str or sequence of 2 str): Nucleus label(s) to assign to
          the spectrum (defaults to ``'Unknown'`` for 1D or
          ``('Unknown', 'Unknown')`` for 2D).

    Returns
    -------
    SpectrumData
        Validated spectrum dictionary conforming to the unified schema.
    """
    _validate_kwargs(kwargs, _VALID_DMFIT_KWARGS, "read_dmfit")
    file_path = Path(path)
    path_str = str(path)

    try:
        text = _read_text_single_pass(file_path)
    except OSError as e:
        raise OSError(f"Error reading DMfit data at path {path_str}: {e}") from e

    lines = text.splitlines()
    first_lines = "\n".join(lines[:10])
    is_2d = "##N_F1" in first_lines or "##N_F2" in first_lines

    if is_2d:
        return _parse_dmfit_2d(path_str, lines, **kwargs)
    return _parse_dmfit_1d(path_str, text, **kwargs)
