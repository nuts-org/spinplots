from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from spinplots import (
    READERS,
    SpectrumData,
    detect_provider,
    normalize_nucleus,
    read_nmr,
    register_reader,
    validate_spectrum,
)
from spinplots.plot import bruker2d, bruker2d_grid
from spinplots.readers.bruker import _infer_experiment_type, read_bruker
from spinplots.readers.dmfit import read_dmfit
from spinplots.readers.schema import REQUIRED_SPECTRUM_KEYS
from spinplots.spin import Spin

DATA_DIR_1D_1 = "data/1D/glycine/pdata/1"
DATA_DIR_2D = "data/2D/16/pdata/1"
DATA_DIR_DM_1D = "data/DMFit/overlapping_spe_fit.ppm"
DATA_DIR_DM_2D = "data/DMFit/hetcor_spectrum.ppm"

GUI_KEYS = {
    "frequency_mhz",
    "spinrate_hz",
    "experiment_type",
    "processing_steps",
    "fit",
}


@pytest.fixture(autouse=True)
def configure_matplotlib_and_close_plots():
    mpl.use("Agg")
    yield
    plt.close("all")


def _make_valid_1d() -> SpectrumData:
    data = np.array([1.0, 2.0, 4.0])
    return {
        "path": "synthetic/1d",
        "metadata": {},
        "ndim": 1,
        "data": data,
        "ppm_scale": np.array([10.0, 5.0, 0.0]),
        "hz_scale": np.array([1000.0, 500.0, 0.0]),
        "nuclei": "13C",
        "projections": None,
        "norm_max": data / 4.0,
        "norm_scans": data / 2.0,
        "frequency_mhz": 100.6,
        "spinrate_hz": 5000.0,
        "experiment_type": None,
        "processing_steps": None,
        "fit": None,
    }


def _make_valid_2d() -> SpectrumData:
    data = np.arange(12, dtype=float).reshape(3, 4)
    return {
        "path": "synthetic/2d",
        "metadata": {},
        "ndim": 2,
        "data": data,
        "ppm_scale": (np.linspace(10, 0, 3), np.linspace(200, 0, 4)),
        "hz_scale": None,
        "nuclei": ("1H", "13C"),
        "projections": {
            "f1": np.max(data, axis=1),
            "f2": np.max(data, axis=0),
        },
        "norm_max": data / np.max(data),
        "norm_scans": None,
        "frequency_mhz": (400.0, 100.6),
        "spinrate_hz": 10000.0,
        "experiment_type": "hetcor",
        "processing_steps": None,
        "fit": None,
    }


# ---------------------------------------------------------------------------
# SpectrumData & validate_spectrum
# ---------------------------------------------------------------------------


def test_validate_spectrum_accepts_valid_1d_and_2d():
    s1 = _make_valid_1d()
    s2 = _make_valid_2d()
    assert validate_spectrum(s1) is s1
    assert validate_spectrum(s2) is s2


def test_validate_spectrum_rejects_non_dict():
    with pytest.raises(TypeError, match="Spectrum must be a dict"):
        validate_spectrum("not a dict")  # type: ignore[arg-type]


def test_validate_spectrum_rejects_missing_required_keys():
    s = _make_valid_1d()
    del s["ppm_scale"]  # type: ignore[misc]
    with pytest.raises(ValueError, match="missing required key"):
        validate_spectrum(s)


@pytest.mark.parametrize(
    ("field", "bad_value", "match"),
    [
        ("path", 123, "'path' must be a str"),
        ("metadata", [], "'metadata' must be a dict"),
        ("ndim", 3, "'ndim' must be 1 or 2"),
        ("ndim", True, "'ndim' must be 1 or 2"),
        ("data", [1.0, 2.0, 3.0], "'data' must be a numpy.ndarray"),
        ("data", np.zeros((2, 2)), "has 2 dimensions, expected 1"),
        ("ppm_scale", np.zeros(5), "length .* does not match"),
        ("hz_scale", np.zeros(5), "length .* does not match"),
        ("nuclei", ("13C",), "'nuclei' must be a str"),
        ("projections", {"f1": np.zeros(3)}, "'projections' must be None"),
        ("norm_max", np.zeros(5), "shape .* does not match"),
        ("norm_scans", [1.0, 2.0, 3.0], "must be a numpy.ndarray or None"),
        ("frequency_mhz", -100.0, "'frequency_mhz' must be a positive number"),
        ("spinrate_hz", -10.0, "'spinrate_hz' must be a non-negative number"),
        ("experiment_type", 42, "'experiment_type' must be a str or None"),
        (
            "processing_steps",
            ["not-a-dict"],
            "'processing_steps' must be a list of dicts",
        ),
        ("fit", "bad", "'fit' must be a dict or None"),
    ],
)
def test_validate_spectrum_1d_invalid_fields(field, bad_value, match):
    s = _make_valid_1d()
    s[field] = bad_value  # type: ignore[literal-required]
    with pytest.raises(ValueError, match=match):
        validate_spectrum(s)


@pytest.mark.parametrize(
    ("field", "bad_value", "match"),
    [
        ("ppm_scale", np.zeros(3), "2-tuple of 1D"),
        ("ppm_scale", (np.zeros(2), np.zeros(4)), "do not match data shape"),
        ("hz_scale", (np.zeros(3), np.zeros(2)), "do not match data shape"),
        ("nuclei", ["1H", "13C"], "2-tuple of str"),
        ("projections", {"f1": np.zeros(3)}, "dict with 'f1' and 'f2'"),
        (
            "projections",
            {"f1": np.zeros(99), "f2": np.zeros(4)},
            "Projection lengths",
        ),
        ("frequency_mhz", 400.0, "2-tuple of positive numbers"),
    ],
)
def test_validate_spectrum_2d_invalid_fields(field, bad_value, match):
    s = _make_valid_2d()
    s[field] = bad_value  # type: ignore[literal-required]
    with pytest.raises(ValueError, match=match):
        validate_spectrum(s)


def test_all_readers_return_unified_schema_keys():
    b1 = read_bruker(DATA_DIR_1D_1)
    b2 = read_bruker(DATA_DIR_2D)
    d1 = read_dmfit(DATA_DIR_DM_1D)
    d2 = read_dmfit(DATA_DIR_DM_2D)

    expected_keys = REQUIRED_SPECTRUM_KEYS | GUI_KEYS
    for spec in (b1, b2, d1, d2):
        assert expected_keys.issubset(spec.keys())
        validate_spectrum(spec)

    # DMFit 2D shares exact same schema keys as Bruker 2D
    assert set(d2.keys()) == set(b2.keys())
    assert d2["hz_scale"] is None
    assert d2["norm_scans"] is None
    assert d2["norm_max"] is not None
    assert np.isclose(np.max(d2["norm_max"]), 1.0)
    assert isinstance(d2["nuclei"], tuple)
    assert d2["nuclei"] == ("Unknown", "Unknown")

    # DMFit 1D keeps dmfit_dataframe
    assert "dmfit_dataframe" in d1
    assert isinstance(d1["dmfit_dataframe"], pd.DataFrame)


# ---------------------------------------------------------------------------
# Bruker metadata extraction & fast 2D projections
# ---------------------------------------------------------------------------


def test_bruker_metadata_extraction():
    b1 = read_bruker(DATA_DIR_1D_1)
    assert b1["frequency_mhz"] == pytest.approx(100.62811303442)
    assert b1["spinrate_hz"] == pytest.approx(5000.0)
    assert b1["experiment_type"] == "cp"
    assert b1["processing_steps"] is None
    assert b1["fit"] is None

    b2 = read_bruker(DATA_DIR_2D)
    assert isinstance(b2["frequency_mhz"], tuple)
    assert b2["frequency_mhz"][0] == pytest.approx(400.046498372454)
    assert b2["frequency_mhz"][1] == pytest.approx(100.611785545351)
    assert b2["spinrate_hz"] == pytest.approx(5000.0)


@pytest.mark.parametrize(
    ("pulprog", "expected"),
    [
        ("mp3qmas", "mqmas"),
        ("mqmas_zfilt", "mqmas"),
        ("stmas_dqf", "stmas"),
        ("lghetcor", "hetcor"),
        ("noesyexsy", "exsy"),
        ("cp", "cp"),
        ("cp.lu", "cp"),
        ("zg30", None),
        (None, None),
    ],
)
def test_infer_experiment_type(pulprog, expected):
    assert _infer_experiment_type({"acqus": {"PULPROG": pulprog}}) == expected


def test_bruker_2d_fast_projections_are_ndarrays():
    b2 = read_bruker(DATA_DIR_2D)
    proj = b2["projections"]
    assert proj is not None
    assert isinstance(proj["f1"], np.ndarray)
    assert isinstance(proj["f2"], np.ndarray)
    np.testing.assert_array_equal(proj["f1"], np.max(b2["data"], axis=1))
    np.testing.assert_array_equal(proj["f2"], np.max(b2["data"], axis=0))


def test_bruker2d_accepts_legacy_dataframe_projections():
    b2 = dict(read_bruker(DATA_DIR_2D))
    ppm_y, ppm_x = b2["ppm_scale"]
    b2["projections"] = {
        "f1": pd.DataFrame(
            {"1H ppm": ppm_y, "F1 projection": np.max(b2["data"], axis=1)}
        ),
        "f2": pd.DataFrame(
            {"13C ppm": ppm_x, "F2 projection": np.max(b2["data"], axis=0)}
        ),
    }
    ax_dict = bruker2d([b2], contour_start=1e5, contour_num=4, return_fig=True)
    assert len(ax_dict["a"].get_lines()) == 1
    assert len(ax_dict["b"].get_lines()) == 1

    fig, axes = bruker2d_grid(
        [b2], subplot_dims=(1, 1), contour_start=1e5, contour_num=4, return_fig=True
    )
    assert fig is not None
    assert len(axes[0]["top"].get_lines()) == 1
    assert len(axes[0]["left"].get_lines()) == 1


# ---------------------------------------------------------------------------
# normalize_nucleus
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Carbon13", "13C"),
        ("Carbon-13", "13C"),
        ("Proton", "1H"),
        ("proton", "1H"),
        ("Deuterium", "2H"),
        ("Nitrogen15", "15N"),
        ("Aluminum27", "27Al"),
        ("Aluminium27", "27Al"),
        ("Silicon29", "29Si"),
        ("Phosphorus31", "31P"),
        ("Sodium23", "23Na"),
        ("Fluorine19", "19F"),
        ("Boron11", "11B"),
        ("Oxygen17", "17O"),
        ("C13", "13C"),
        ("H1", "1H"),
        ("<13C>", "13C"),
        (" <27AL> ", "27Al"),
        ("13C", "13C"),
        ("1H", "1H"),
        ("2H", "2H"),
        ("Unknown", "Unknown"),
        ("unknown", "Unknown"),
        ("", "Unknown"),
        ("CustomAxis", "CustomAxis"),
    ],
)
def test_normalize_nucleus(raw, expected):
    assert normalize_nucleus(raw) == expected


def test_dmfit_normalizes_nuclei_kwargs():
    d1 = read_dmfit(DATA_DIR_DM_1D, nuclei="Carbon13")
    assert d1["nuclei"] == "13C"

    d2 = read_dmfit(DATA_DIR_DM_2D, nuclei=("Proton", "<13C>"))
    assert d2["nuclei"] == ("1H", "13C")

    d2_single = read_dmfit(DATA_DIR_DM_2D, nuclei="Aluminum27")
    assert d2_single["nuclei"] == ("27Al", "27Al")


# ---------------------------------------------------------------------------
# Reader registry & custom reader registration
# ---------------------------------------------------------------------------


def test_reader_registry_and_custom_registration(monkeypatch):
    assert "bruker" in READERS
    assert "dmfit" in READERS

    monkeypatch.setitem(READERS, "bruker", READERS["bruker"])

    def dummy_reader(path: str, **_kwargs) -> SpectrumData:
        s = _make_valid_1d()
        s["path"] = path
        return s

    try:
        register_reader("MockVendor", dummy_reader)
        assert "mockvendor" in READERS

        coll = read_nmr("fake/path", provider="mockvendor", tags="sample1")
        assert coll.provider == "mockvendor"
        assert coll.ndim == 1
        assert coll.tag == "sample1"

        spin = Spin(_make_valid_1d(), provider="mockvendor")
        assert spin.provider == "mockvendor"
    finally:
        READERS.pop("mockvendor", None)


def test_register_reader_validation():
    with pytest.raises(ValueError, match="non-empty"):
        register_reader("", lambda _p: _make_valid_1d())
    with pytest.raises(ValueError, match="reserved"):
        register_reader("auto", lambda _p: _make_valid_1d())
    with pytest.raises(TypeError, match="callable"):
        register_reader("bad", "not_callable")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# provider="auto" & detect_provider
# ---------------------------------------------------------------------------


def test_provider_auto_detection(tmp_path):
    assert detect_provider(DATA_DIR_1D_1) == "bruker"
    assert detect_provider(DATA_DIR_2D) == "bruker"
    assert detect_provider(DATA_DIR_DM_1D) == "dmfit"
    assert detect_provider(DATA_DIR_DM_2D) == "dmfit"

    asc_file = tmp_path / "spectrum.asc"
    asc_file.write_text(
        "header\n##freq 1\n##col_ ppm\tSpectrum\tModel\n1\t2\t2\n", encoding="utf-8"
    )
    assert detect_provider(asc_file) == "dmfit"

    s_b1 = read_nmr(DATA_DIR_1D_1, provider="auto", tags="gly")
    assert s_b1.provider == "bruker"
    assert s_b1.ndim == 1

    s_b2 = read_nmr(DATA_DIR_2D, provider="auto", tags="2d")
    assert s_b2.provider == "bruker"
    assert s_b2.ndim == 2

    s_d1 = read_nmr(DATA_DIR_DM_1D, provider="auto", tags="dm1")
    assert s_d1.provider == "dmfit"
    assert s_d1.ndim == 1

    s_d2 = read_nmr(DATA_DIR_DM_2D, provider="auto", tags="dm2")
    assert s_d2.provider == "dmfit"
    assert s_d2.ndim == 2


def test_provider_auto_unknown_path_errors(tmp_path):
    with pytest.raises(ValueError, match="Could not auto-detect"):
        detect_provider(tmp_path / "does_not_exist")

    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="Could not auto-detect"):
        detect_provider(empty_dir)

    unknown_file = tmp_path / "notes.txt"
    unknown_file.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="Could not auto-detect"):
        read_nmr(str(unknown_file), provider="auto")


# ---------------------------------------------------------------------------
# Unknown kwargs warning & stacklevel
# ---------------------------------------------------------------------------


def test_read_nmr_unknown_kwargs_warns_at_caller():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        read_nmr(DATA_DIR_DM_1D, provider="dmfit", tags="fit", homonuclear=True)

    msgs = [w for w in caught if "homonuclear" in str(w.message)]
    assert len(msgs) == 1
    assert msgs[0].filename == __file__

    with warnings.catch_warnings(record=True) as caught_b:
        warnings.simplefilter("always")
        read_nmr(DATA_DIR_1D_1, provider="bruker", tags="gly", unknown_opt=123)

    msgs_b = [w for w in caught_b if "unknown_opt" in str(w.message)]
    assert len(msgs_b) == 1
    assert msgs_b[0].filename == __file__


# ---------------------------------------------------------------------------
# Single-pass DMFit reading with Latin-1 fallback
# ---------------------------------------------------------------------------


def test_dmfit_latin1_fallback(tmp_path):
    dm1 = tmp_path / "latin1_1d.ppm"
    content_1d = (
        "ppm scale - échan\ttemp 25°C µs\n"
        "##freq 1\n"
        "##col_ ppm\tSpectrum\tModel\tLine#1\n"
        "10.0\t1.0\t1.0\t1.0\n"
        "5.0\t2.0\t2.0\t2.0\n"
    )
    dm1.write_bytes(content_1d.encode("latin-1"))
    spec_1d = read_dmfit(dm1)
    assert spec_1d["ndim"] == 1
    assert len(spec_1d["data"]) == 2

    dm2 = tmp_path / "latin1_2d.ppm"
    content_2d = (
        "##2D##2 2#Comment éàü\n"
        "##N_F2=2\n"
        "##N_F1=2\n"
        "##X0_F2=10\n"
        "##dX_F2=-1\n"
        "##X0_F1=20\n"
        "##dX_F1=-1\n"
        "##DATA##\n"
        "1.0\t2.0\n"
        "3.0\t4.0\n"
    )
    dm2.write_bytes(content_2d.encode("latin-1"))
    spec_2d = read_dmfit(dm2)
    assert spec_2d["ndim"] == 2
    assert spec_2d["data"].shape == (2, 2)


def _minimal_1d(**extra):
    return {
        "path": "x",
        "metadata": {},
        "ndim": 1,
        "data": np.arange(3.0),
        "ppm_scale": np.arange(3.0),
        "hz_scale": None,
        "nuclei": "1H",
        "projections": None,
        "norm_max": None,
        "norm_scans": None,
        **extra,
    }


def test_validate_accepts_numpy_scalars():
    validate_spectrum(
        _minimal_1d(frequency_mhz=np.float32(400.0), spinrate_hz=np.int64(10000))
    )


@pytest.mark.parametrize(
    "bad", [True, np.bool_(True), "400", -1.0, float("inf"), np.inf, float("nan")]
)
def test_validate_rejects_non_numeric_frequency(bad):
    with pytest.raises(ValueError, match="frequency_mhz"):
        validate_spectrum(_minimal_1d(frequency_mhz=bad))


@pytest.mark.parametrize("bad", [float("inf"), np.inf, float("nan"), -5.0])
def test_validate_rejects_invalid_spinrate(bad):
    with pytest.raises(ValueError, match="spinrate_hz"):
        validate_spectrum(_minimal_1d(spinrate_hz=bad))


def test_spin_strips_provider_whitespace():
    s = Spin(_minimal_1d(), provider=" bruker ")
    assert s.provider == "bruker"


def test_custom_registered_provider_can_plot(monkeypatch):
    mpl.use("Agg")
    monkeypatch.setitem(READERS, "custom_plot_test", lambda _p, **_kw: _minimal_1d())
    coll = read_nmr("dummy", provider="custom_plot_test", tags="demo")
    fig, ax = coll.plot(return_fig=True)
    assert fig is not None
    assert ax is not None
    fig2, ax2 = coll[0].plot(return_fig=True)
    assert fig2 is not None
    assert ax2 is not None
    plt.close("all")


def test_dmfit_1d_nuclei_must_be_str():
    with pytest.raises(TypeError, match="nuclei"):
        read_dmfit(DATA_DIR_DM_1D, nuclei=["1H"])


def test_dmfit_2d_missing_data_marker(tmp_path):
    f = tmp_path / "bad.ppm"
    f.write_text("##2D##2 2#c\nx\n##N_F2=2\n##N_F1=2\n1 2\n3 4\n")
    with pytest.raises(ValueError, match="##DATA##"):
        read_dmfit(f)


def test_dmfit_utf8_bom(tmp_path):
    src = Path(DATA_DIR_DM_1D).read_bytes()
    f = tmp_path / "bom.ppm"
    f.write_bytes(b"\xef\xbb\xbf" + src)
    spec = read_dmfit(f)
    assert "ppm" in spec["dmfit_dataframe"].columns
