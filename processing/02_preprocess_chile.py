"""Prepare the Chile earthquake records and one-dimensional synthetic waveforms.

The inputs are the MiniSEED and StationXML pairs in data/raw/chile_fdsn,
the Syngine batches in data/external/krischer2017 and data/product/chile_stations.csv.
All products keep that station order. Missing or rejected traces become NaN
rows, with the reason in data/product/chile_waveforms.csv.

We allow up to five seconds of gaps in the padded window. Longer interpolated
segments can distort a wave group. Ten minutes of padding at either end keep
edge effects outside the 30-minute record. We remove the instrument response
to obtain velocity (m/s). The pre-filter brackets the 50–200 s analysis band,
cuts off below the output Nyquist frequency and limits long-period noise.
A 60 dB water level limits amplification where the response is weak.

chile_waveforms.npz contains the velocity at 10 Hz and time since origin (s).
chile_measurements.npz contains envelope peaks and group speeds (km/s) for
both records and PREM displacement synthetics. We compare relative amplitudes
within each dataset. chile_measurements_fine.npz samples the records every
10 s in period for Figure 4.
"""

import csv
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.signal.windows import tukey
from obspy import Stream, UTCDateTime, read, read_inventory

ROOT = Path(__file__).resolve().parents[1]
STATIONS = ROOT / "data" / "product" / "chile_stations.csv"
RAW = ROOT / "data" / "raw" / "chile_fdsn"
DEFAULT_OUTPUT = ROOT / "data" / "product" / "chile_waveforms.npz"

ORIGIN = UTCDateTime("2024-07-19T01:50:48.57")  # USGS origin time
GRID_START = UTCDateTime("2024-07-19T02:28:40.000")  # first sample of the common grid
FS = 10.0  # Hz
NPTS = 18000
MARGIN = 600.0  # s of record required before and after the output window

UNIT = "VEL"
WATER_LEVEL = 60.0  # dB
GAP_FILL_MAX = 5.0  # s, total length of gaps filled within the span
PRE_FILT = (0.002, 0.004, 4.0, 4.5)  # Hz
LANCZOS_A = 20
PROCESSES = 4


def read_stations():
    with open(STATIONS) as f:
        rows = list(csv.DictReader(f))
    names = np.array([r["station"] for r in rows])
    lon = np.array([float(r["longitude"] or "nan") for r in rows])
    lat = np.array([float(r["latitude"] or "nan") for r in rows])
    return names, lon, lat, [r["channel"] for r in rows]


def process_station(station, channel):
    """Velocity record of one station on the output grid, or None, and a table row."""
    # Keep the preprint selection even when the local archive has more stations.
    if not channel:
        return None, dict(station=station, channel="", status="no data",
                          reason="no waveform and response pair in this selection")
    pattern = f"{station}.*.mseed" if channel == "*" else f"{channel}.mseed"
    files = sorted((RAW / "mseed").glob(pattern))
    xml = RAW / "stationxml" / f"{station}.xml"
    if not files or not xml.exists():
        return None, dict(station=station, channel="", status="no data",
                          reason="no downloaded record")
    seed_id = files[0].stem
    row = dict(station=station, channel=seed_id, status="ok", reason="")

    st = read(files[0]).select(id=seed_id)
    span0 = GRID_START - MARGIN
    span1 = GRID_START + (NPTS - 1) / FS + MARGIN
    gap_total = sum(min(g[5], span1) - max(g[4], span0) for g in st.get_gaps()
                    if g[6] > 0 and g[5] > span0 and g[4] < span1)
    fill = gap_total <= GAP_FILL_MAX
    st.merge(method=1, fill_value="interpolate" if fill else None)
    seg = [tr for tr in st.split() if tr.stats.starttime <= span0 and tr.stats.endtime >= span1]
    if not seg:
        reason = (f"gaps of {gap_total:.2f} s in total within 28-78 min after the origin"
                  if not fill else "record ends within 28-78 min after the origin")
        return None, dict(row, status="rejected", reason=reason)
    if gap_total > 0:
        row["reason"] = f"gaps of {gap_total:.2f} s filled by linear interpolation"
    tr = seg[0].copy()
    tr.data = tr.data.astype(np.float64)
    tr.detrend("demean")
    tr.detrend("linear")

    nyquist = tr.stats.sampling_rate / 2
    pre_filt = PRE_FILT[:2] + (min(PRE_FILT[2], 0.8 * nyquist), min(PRE_FILT[3], 0.9 * nyquist))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            tr.remove_response(inventory=read_inventory(xml), output=UNIT, pre_filt=pre_filt,
                               water_level=WATER_LEVEL, zero_mean=True, taper=True,
                               taper_fraction=0.05)
        except Exception as e:
            return None, dict(row, status="rejected",
                              reason=f"response removal failed: {type(e).__name__}: {e}")
    notes = [row["reason"]] + sorted({str(w.message).splitlines()[0] for w in caught})
    row["reason"] = "; ".join(n for n in notes if n)

    tr.interpolate(FS, method="lanczos", starttime=GRID_START, npts=NPTS, a=LANCZOS_A)
    if not np.isfinite(tr.data).all():
        return None, dict(row, status="rejected", reason="non-finite samples")
    return tr.data.astype(np.float64), row


def prepare_waveforms(output):
    names, lon, lat, channels = read_stations()
    with Pool(PROCESSES) as pool:
        results = pool.starmap(process_station, zip(names, channels), chunksize=8)

    data = np.full((len(names), NPTS), np.nan)
    for i, (x, _) in enumerate(results):
        if x is not None:
            data[i] = x
    t = GRID_START - ORIGIN + np.arange(NPTS) / FS

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, station=names, longitude=lon, latitude=lat, data=data, t=t, fs=FS)
    with open(output.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, ["station", "channel", "status", "reason"], lineterminator="\n")
        w.writeheader()
        w.writerows(row for _, row in results)

    status = [row["status"] for _, row in results]
    selected = sum(bool(c) for c in channels)
    missing = selected - status.count("ok") - status.count("rejected")
    print(f"{output}: {len(names)} stations, {status.count('ok')} with data, "
          f"{status.count('rejected')} rejected, {missing} missing, "
          f"{len(names) - selected} outside selection; "
          f"{NPTS} samples at {FS:g} Hz, t = {t[0]:.2f}-{t[-1]:.2f} s after the origin")


SYNTHETICS = ROOT / "data" / "external" / "krischer2017"

R_EARTH = 6371.0  # km
EQ_SOURCE = (-67.72, -23.14)  # GCMT centroid (lon, lat)
PERIODS = [50.0, 75.0, 100.0, 125.0, 150.0, 175.0, 200.0]
PERIODS_FINE = [float(T) for T in range(50, 201, 10)]
WINDOW = (38 * 60, 66 * 60)  # s after the origin
REL_WIDTH = 0.2  # full width at half maximum of the Gaussian filter relative to f0
EDGE = 180.0  # s


def gauss_sigma(f0, rel=REL_WIDTH):
    """Standard deviation (Hz) of the Gaussian filter with FWHM rel * f0."""
    return rel * f0 / (2 * np.sqrt(2 * np.log(2)))


def analytic(x, fs, f0, rel=REL_WIDTH, taper=0.1, pad=4):
    """Narrowband analytic signal: Tukey taper, Gaussian filter around f0 applied to the
    positive frequencies only. |analytic| is the envelope, .real the narrowband waveform."""
    x = np.atleast_2d(np.asarray(x, float))
    x = x - x.mean(axis=-1, keepdims=True)
    nt = x.shape[-1]
    n = int(2 ** np.ceil(np.log2(nt * pad)))
    spec = np.fft.fft(x * tukey(nt, taper)[None], n=n, axis=-1)
    f = np.fft.fftfreq(n, 1 / fs)
    w = np.where(f > 0, 2 * np.exp(-0.5 * ((f - f0) / gauss_sigma(f0, rel)) ** 2), 0)
    return np.fft.ifft(spec * w[None], axis=-1)[:, :nt]


def envelope_peak(env, t, tmin=None, tmax=None, edge=0.0):
    """Peak envelope amplitude and time (parabolic refinement) between tmin and tmax.
    Peaks within `edge` seconds of the window limits are returned as NaN."""
    tmin = t[0] if tmin is None else tmin
    tmax = t[-1] if tmax is None else tmax
    w = np.where((t >= tmin) & (t <= tmax))[0]
    e = env[:, w]
    i = np.clip(e.argmax(axis=1), 1, e.shape[1] - 2)
    r = np.arange(len(e))
    y0, y1, y2 = e[r, i - 1], e[r, i], e[r, i + 1]
    denom = y0 - 2 * y1 + y2
    di = np.where(denom != 0, 0.5 * (y0 - y2) / np.where(denom != 0, denom, 1), 0)
    dt = t[1] - t[0]
    tp = t[w][i] + di * dt
    amp = y1 - 0.25 * (y0 - y2) * di
    bad = (tp < tmin + edge) | (tp > tmax - edge)
    return np.where(bad, np.nan, amp), np.where(bad, np.nan, tp)


def gc_dist(lon1, lat1, lon2, lat2):
    """Great-circle distance in km (broadcasting)."""
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * R_EARTH * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def measure(x, t, fs, dist, periods):
    """Peak group amplitude and group velocity at each period: {T: (amp, U)}.
    The records are cut to WINDOW before filtering."""
    w = (t >= WINDOW[0]) & (t <= WINDOW[1])
    out = {}
    for T in periods:
        env = np.abs(analytic(x[:, w], fs, 1 / T))
        amp, tp = envelope_peak(env, t[w], edge=EDGE)
        out[T] = (amp, dist / tp)
    return out


def synthetics():
    """PREM synthetics in station order; time in s after their origin time."""
    st = Stream()
    for name in (STATIONS.parent / "chile_synthetics.txt").read_text().split():
        chunk = read(SYNTHETICS / name)
        chunk.traces.sort(key=lambda tr: tr.stats.station)  # S0001, S0002, ... = request order
        st += chunk
    # Syngine only received sites with a StationXML position. Restore the
    # full row order so station masks work for observations and synthetics.
    _, lon, lat, _ = read_stations()
    selected = np.isfinite(lon) & np.isfinite(lat)
    if len(st) != selected.sum():
        raise ValueError("Synthetic receiver count differs from the station table")
    x = np.full((len(lon), len(st[0].data)), np.nan)
    x[selected] = np.array([tr.data for tr in st], float)
    t = np.arange(x.shape[1]) * st[0].stats.delta
    return x, t, 1 / st[0].stats.delta


def measure_periods(input_path, output, output_fine):
    z = np.load(input_path)
    dist = gc_dist(*EQ_SOURCE, z["longitude"], z["latitude"])
    x, t, fs = z["data"], z["t"], float(z["fs"])
    with STATIONS.open() as stream:
        target = [row["station"] for row in csv.DictReader(stream)]
    np.testing.assert_array_equal(z["station"], target)
    usable = np.isfinite(x).all(axis=1)
    if not usable.all():
        print("Partial coverage. See chile_waveforms.csv for each station.")
    if usable.sum() < 11:
        raise SystemExit("Too few records for the ten-neighbour check.")
    syn = synthetics()
    assert len(syn[0]) == len(x), "synthetics and records differ in station count"

    res = {"data": measure(x, t, fs, dist, PERIODS), "syn": measure(*syn, dist, PERIODS)}
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **{f"{key}_{q}_{T}": res[key][T][i] for key in res for T in PERIODS
                        for i, q in enumerate(("amp", "vel"))})
    fine = measure(x, t, fs, dist, PERIODS_FINE)
    np.savez(output_fine, **{f"{q}_{T}": fine[T][i] for T in PERIODS_FINE
                             for i, q in enumerate(("amp", "vel"))})
    n_ok = {T: int(np.isfinite(res["data"][T][0]).sum()) for T in PERIODS}
    print(f"{output}: stations with a data amplitude per period {n_ok}")
    print(f"{output_fine}: {len(PERIODS_FINE)} periods")


if __name__ == "__main__":
    prepare_waveforms(DEFAULT_OUTPUT)
    measure_periods(DEFAULT_OUTPUT, DEFAULT_OUTPUT.with_name("chile_measurements.npz"),
                    DEFAULT_OUTPUT.with_name("chile_measurements_fine.npz"))
