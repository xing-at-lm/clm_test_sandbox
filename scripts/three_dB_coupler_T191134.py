"""Fitted insertion loss of the T191134 fused SMF 3 dB coupler.

The Luna path depends only on NumPy. keysight_tls also reads the two OSA CSVs.

The coefficients are the least-squares fit to time-gated Luna OVA data
(Kaiser gate 0.143 ns, 1300–1320 nm), referenced to 1310 nm. Bar paths are
white-white and blue-red. Cross paths are white-red and blue-white.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

_TLS_CAL_DIR = Path(r"C:\Users\MountainViewLabUser\gitrepos\optical power calibration")
#_TLS_WHITE_RED = _TLS_CAL_DIR / "2_by_2_insertion_loss_white_to_red_OSA.csv"
#_TLS_BLUE_RED = _TLS_CAL_DIR / "2_by_2_insertion_loss_blue_to_red_OSA.csv"
# 2x2 coupler used in reverse, so the call file changes'
_TLS_WHITE_RED = _TLS_CAL_DIR / "2_by_2_insertion_loss_white_to_blue_OSA.csv"
_TLS_BLUE_RED = _TLS_CAL_DIR / "2_by_2_insertion_loss_red_to_blue_OSA.csv"
_TLS_FLAT_DB = 3.5
_tls_tables: dict[str, tuple[np.ndarray, np.ndarray]] | None = None


def _load_tls_table(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Wavelength (nm) and insertion loss (dB) from a Keysight TLS CSV."""
    if not path.is_file():
        raise FileNotFoundError(f"Keysight TLS coupler file not found: {path}")
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    if data.ndim != 2 or data.shape[1] < 4:
        raise ValueError(f"{path.name} must have wavelength_nm and insertion_loss_dB columns.")
    order = np.argsort(data[:, 0])
    return data[order, 0], data[order, 3]


def _keysight_tls_tables() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    global _tls_tables
    if _tls_tables is None:
        _tls_tables = {
            "white_red": _load_tls_table(_TLS_WHITE_RED),
            "blue_red": _load_tls_table(_TLS_BLUE_RED),
        }
    return _tls_tables


def coupler_insertion_loss_db(
    wavelength_nm: float | np.ndarray,
    cal_source: str = "keysight_tls",
) -> list[float] | list[np.ndarray]:
    """Insertion loss of the fused SMF 2×2 coupler, in dB.

    ``wavelength_nm`` is one wavelength or an array of wavelengths, in nm.
    A single wavelength returns four floats. An array returns four arrays of
    the same shape.

    ``cal_source='luna'`` uses the Luna OVA fit. The four values are
    white-white, white-red, blue-white, blue-red. Insertion loss is
    ``IL = -10 log10(T)``.

    ``cal_source='keysight_tls'`` reads insertion_loss_dB from the Keysight
    TLS CSVs. The four values are white-red, blue-red, 3.5 dB, 3.5 dB.
    Wavelengths between table rows are linearly interpolated.
    """
    source = str(cal_source).strip().lower()
    if source not in ("luna", "keysight_tls"):
        raise ValueError("cal_source must be 'luna' or 'keysight_tls'.")
    wavelength = np.asarray(wavelength_nm, dtype=float)
    scalar = wavelength.ndim == 0
    if source == "keysight_tls":
        tables = _keysight_tls_tables()
        white_nm, white_db = tables["white_red"]
        blue_nm, blue_db = tables["blue_red"]
        white_red = np.interp(wavelength, white_nm, white_db)
        blue_red = np.interp(wavelength, blue_nm, blue_db)
        flat = np.full_like(wavelength, _TLS_FLAT_DB, dtype=float)
        losses = [white_red, blue_red, flat, flat.copy()]
        if scalar:
            return [float(value) for value in losses]
        return losses
    delta_nm = wavelength - 1310.0

    # Effective input throughput at 1310 nm, and its natural-log slope per nm.
    g_white = 0.9744008942504716 * np.exp(0.0005427807875566681 * delta_nm)
    g_blue = 0.9887745271735727 * np.exp(6.091144868185035e-05 * delta_nm)
    # Output factor and its slope. The red output is the reciprocal gauge.
    o_white = 0.9875815343377361 * np.exp(7.6130021562314284e-06 * delta_nm)
    o_red = 1.0 / o_white
    # Supermode beat phase at 1310 nm, and its slope, both in radians.
    theta = 0.7985731814296588 + 0.0015318850091198548 * delta_nm
    bar = np.cos(theta) ** 2
    cross = np.sin(theta) ** 2

    power = (
        g_white * o_red * cross,
        g_blue * o_red * bar,
        g_white * o_white * bar,
        g_blue * o_white * cross,
    )
    losses = [-10.0 * np.log10(np.clip(np.asarray(value, dtype=float), 1e-30, None)) for value in power]
    if scalar:
        return [float(value) for value in losses]
    return [np.asarray(value, dtype=float) for value in losses]
