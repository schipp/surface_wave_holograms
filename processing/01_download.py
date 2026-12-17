"""Download European records of the Chile earthquake, responses and PREM synthetics.

Channel identifiers fix the preprint selection. StationXML provides the
station positions at the time of the earthquake. The station table and
synthetic batch list in data/product connect the two processing steps.
"""

import csv
import hashlib
import time
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import requests
from obspy import UTCDateTime, read, read_inventory
from obspy.clients.fdsn.mass_downloader import GlobalDomain, MassDownloader, Restrictions

ROOT = Path(__file__).resolve().parents[1]
SELECTION = ROOT / "meta" / "chile_channels.txt"
PRODUCT = ROOT / "data" / "product"

# In November 2026, 231 of the 1,548 target stations had no public
# waveform/response pair in our download. Most were under embargo.
# Set INCLUDE_REMAINING to True to retry them after the AdriaArray release.
# Existing pairs are reused. The station table records the chosen channels.
INCLUDE_REMAINING = False
REMAINING = """
1Y.GR01 1Y.GR02 1Y.GR03 1Y.GR04 1Y.GR05 1Y.GR06 1Y.GR07 1Y.GR09 1Y.GR10 1Y.GR11 1Y.GR12
1Y.GR13 1Y.GR14 1Y.GR15 1Y.GR16 1Y.GR17 1Y.GR19B 1Y.GR20 1Y.GR22 1Y.GR23 1Y.GR24 1Y.GR26
1Y.GR27 1Y.GR28 1Y.GR29 1Y.GR30 1Y.GR31 1Y.GR32 1Y.GR33 2Y.A300A 2Y.A301A 2Y.A302A 2Y.A303A
3D.OEM4 5B.RP05B 9H.HR01A 9H.HR02A 9H.HR03A 9H.HR04A 9H.HR07A 9H.HR08A 9H.HR11A 9H.HR12A
1Y.GR18 CL.MALA CR.BATN CR.KRK04 HL.THVA MK.SKO RD.MTLF Y8.BG08A Y8.PL11A Y8.RO07B Y8.RO36A
Z6.A033A Z6.A143A Z6.AL03A Z6.CP11A Z6.HU13A TV.SF11 Y8.AVR Y8.BG01A Y8.BG04A Y8.BG05A
Y8.BG06A Y8.BG09A Y8.BG10A Y8.BG11A Y8.BG12A Y8.BG13A Y8.BG14A Y8.BG15A Y8.BG18A Y8.BG19A
Y8.BG20A Y8.BG21A Y8.BG22A Y8.DIM Y8.PL01A Y8.PL02A Y8.PL05A Y8.PL08A Y8.PL09A Y8.PL10A
Y8.PL12A Y8.PL13A Y8.PL14A Y8.PL15A Y8.PL17A Y8.PL18A Y8.PL21A Y8.PL22A Y8.PL23A Y8.PL24A
Y8.PL26A Y8.PL27A Y8.PL30A Y8.PL32A Y8.PL33A Y8.RO01A Y8.RO02A Y8.RO03A Y8.RO04A Y8.RO05A
Y8.RO09A Y8.RO10A Y8.RO11A Y8.RO13A Y8.RO14A Y8.RO16A Y8.RO17A Y8.RO18A Y8.RO23A Y8.RO26A
Y8.RO27A Y8.RO28A Y8.RO29A Y8.RO30A Y8.RO31A Y8.RO32A Y8.RO35A Y8.RO37A Y8.RO38B Y8.RO39A
Y8.RO43A Y8.RO44A Y8.RO45B Y8.RO46A Y8.VLD Z6.A015A Z6.A023A Z6.A025A Z6.A026A Z6.A027A
Z6.A028B Z6.A029A Z6.A030A Z6.A031A Z6.A034A Z6.A036A Z6.A077A Z6.A079A Z6.A080A Z6.A081A
Z6.A082A Z6.A083A Z6.A084A Z6.A085A Z6.A087A Z6.A088B Z6.A089A Z6.A104C Z6.A141A Z6.A145A
Z6.A146A Z6.A148B Z6.A260A Z6.A261A Z6.A263A Z6.A264A Z6.A265A Z6.A266A Z6.A267A Z6.A271A
Z6.A272A Z6.A273A Z6.A365A Z6.AL01A Z6.AL02A Z6.AL04A Z6.AL05A Z6.AL06A Z6.AL07A Z6.AL08A
Z6.BRY Z6.CP00A Z6.CP01A Z6.CP02A Z6.CP03A Z6.CP04A Z6.CP05A Z6.CP06A Z6.CP07A Z6.CP08A
Z6.CP09A Z6.CP10A Z6.CP12A Z6.CP13A Z6.CP14A Z6.CP15A Z6.CP16A Z6.CP17A Z6.HU01A Z6.HU02A
Z6.HU03A Z6.HU04B Z6.HU05A Z6.HU06A Z6.HU07A Z6.HU08A Z6.HU09A Z6.HU10A Z6.HU11A Z6.HU12A
Z6.HU14A Z6.HU21A Z6.HU22A Z6.HU24A Z6.KKS Z6.ME01A Z6.ME02A Z6.ME03A Z6.ME05A Z6.NKME Z6.PEJK
Z6.PVY Z6.SK03A Z6.SK04A Z6.SK05A Z6.SK07A Z6.SK08A Z6.SK11A Z6.SK12A Z6.SK14B Z6.SK15A
Z6.SK16A Z6.SK17A Z6.SK18A Z6.SK19A Z6.SK20A Z6.SK22A
""".split()

RAW = ROOT / "data" / "raw" / "chile_fdsn"
ORIGIN = UTCDateTime("2024-07-19T01:50:48.57")
CHANNELS = ("BHZ", "HHZ", "LHZ", "EHZ", "SHZ")
LOCATIONS = ("", "00", "10", "01", "20", "02", "*")

# Global CMT solution C202407190150A. The tensor is in N m.
OUT = ROOT / "data" / "external" / "krischer2017"

URL = "https://service.earthscope.org/irisws/syngine/1/query"
HEADER = """model=prem_a_10s
format=miniseed
components=Z
units=displacement
dt=1.0
sourcelatitude=-23.14
sourcelongitude=-67.72
sourcedepthinmeters=137000
sourcemomenttensor=-0.80e20,-0.19e20,0.98e20,0.24e20,-0.79e20,-0.35e20
origintime=2024-07-19T01:50:48
starttime=2024-07-19T01:50:48
endtime=10800
"""
CHUNK = 100


def store(path, content):
    """Keep acquisitions immutable and record a checksum for each new file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise FileExistsError(f"Different content at {path}")
        return
    with path.open("xb") as stream:
        stream.write(content)
    path.chmod(0o444)
    with (ROOT / "data" / "checksums.sha256").open("a") as log:
        print(hashlib.sha256(content).hexdigest(), path.relative_to(ROOT), sep="  ", file=log)


def has_record(row):
    code = row["station"]
    seed = row["channel"]
    pattern = f"{code}.*.mseed" if seed == "*" else f"{seed}.mseed"
    return (RAW / "stationxml" / f"{code}.xml").exists() and any(
        (RAW / "mseed").glob(pattern)
    )


def download_records(rows):
    # A single MassDownloader shares its clients across all channel selections.
    groups = {}
    for row in rows:
        seed = row["channel"]
        if not seed or has_record(row):
            continue
        if seed == "*":
            loc, cha = None, None
        else:
            code, loc, cha = seed.rsplit(".", 2)
            if code != row["station"]:
                raise ValueError(f"{seed} belongs to a different station")
        groups.setdefault((loc, cha), set()).add(tuple(row["station"].split(".")))
    if not groups:
        return
    downloader = MassDownloader()
    for (loc, cha), sites in groups.items():
        download_group(downloader, sites, loc, cha)


def download_group(downloader, sites, loc, cha):
    # Keep even close neighbours to resolve spatial variations in amplitude.
    restrictions = Restrictions(
        starttime=ORIGIN - 600, endtime=ORIGIN + 7200,
        network=",".join(sorted({net for net, sta in sites})),
        minimum_interstation_distance_in_m=0,
        reject_channels_with_gaps=False, minimum_length=0.0,
        # Request only the published channel from the station service.
        # ObsPy uses priorities only for the unpinned locations and channels.
        location=loc, channel=cha,
        channel_priorities=CHANNELS, location_priorities=LOCATIONS,
    )
    # ObsPy stores the inventory filter as a set of (network, station) pairs.
    # We only know these identifiers until the responses have arrived.
    restrictions.limit_stations_to_inventory = sites
    with TemporaryDirectory(dir=ROOT / "data") as tmp:
        downloader.download(
            GlobalDomain(), restrictions,
            mseed_storage=str(Path(tmp) / "waveforms"),
            stationxml_storage=str(Path(tmp) / "responses"),
            threads_per_client=2, download_chunk_size_in_mb=20,
        )
        for path in sorted((Path(tmp) / "waveforms").glob("*.mseed")):
            trace = read(path, headonly=True)[0]
            net, sta, location, channel = trace.id.split(".")
            if cha is not None and (location, channel) != (loc, cha):
                continue
            code = f"{net}.{sta}"
            xml = Path(tmp) / "responses" / f"{code}.xml"
            if (net, sta) not in restrictions.limit_stations_to_inventory or not xml.exists():
                continue
            try:
                read_inventory(xml).get_response(trace.id, ORIGIN + 3000)
            except Exception as error:
                print(f"{code}: unusable response ({error})")
                continue
            store(RAW / "mseed" / f"{trace.id}.mseed", path.read_bytes())
            store(RAW / "stationxml" / xml.name, xml.read_bytes())


def download_synthetics(rows):
    receivers = [f"{r['latitude']} {r['longitude']}" for r in rows]
    files = []
    for i in range(0, len(rows), CHUNK):
        batch = receivers[i:i + CHUNK]
        body = HEADER + "\n".join(batch) + "\n"
        # A change in the receivers or source must never reuse an old batch.
        key = hashlib.sha256(body.encode()).hexdigest()[:16]
        path = OUT / f"chunk_{i:05d}_{key}.mseed"
        files.append(path.name)
        if path.exists():
            continue
        for attempt in range(3):
            try:
                response = requests.post(URL, data=body, timeout=600)
                response.raise_for_status()
                if not response.content:
                    raise ValueError(f"No synthetics returned for batch {i}")
                traces = read(BytesIO(response.content), format="MSEED", headonly=True)
                if len(traces) != len(batch):
                    raise ValueError(f"Incomplete synthetic batch at station {i}")
                store(path, response.content)
                break
            except (requests.RequestException, ValueError):
                if attempt == 2:
                    raise
                time.sleep(10 * (attempt + 1))
    return files


def station_table():
    channels = SELECTION.read_text().split()
    rows = [dict(station=seed.rsplit(".", 2)[0], channel=seed) for seed in channels]
    rows.extend(dict(station=code, channel="*" if INCLUDE_REMAINING else "") for code in REMAINING)
    if len({r["station"] for r in rows}) != len(rows):
        raise ValueError("Duplicate station in the selection")

    download_records(rows)
    for row in rows:
        code = row["station"]
        seed = row["channel"]
        if not seed:
            continue
        if not has_record(row):
            print(f"{code}: waveform or response unavailable")
            row["channel"] = ""
            continue
        if seed == "*":
            seed = sorted((RAW / "mseed").glob(f"{code}.*.mseed"))[0].stem
            row["channel"] = seed
        net, sta, loc, cha = seed.split(".")
        inventory = read_inventory(RAW / "stationxml" / f"{code}.xml")
        active = inventory.select(network=net, station=sta, location=loc, channel=cha,
                                  time=ORIGIN + 3000)
        # One network code can have several entries for the same station epoch.
        positions = {(s.longitude, s.latitude) for network in active for s in network}
        if len(positions) != 1:
            raise ValueError(f"{seed}: expected one station position in StationXML")
        lon, lat = positions.pop()
        row.update(longitude=f"{lon:.4f}", latitude=f"{lat:.4f}")
    return rows


if __name__ == "__main__":
    PRODUCT.mkdir(parents=True, exist_ok=True)
    rows = station_table()
    selected = [r for r in rows if r["channel"]]
    if not selected:
        raise SystemExit("No waveform and response pairs available.")
    print(f"{len(selected)} waveform and response pairs")
    batches = download_synthetics(selected)
    with (PRODUCT / "chile_stations.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, ["station", "channel", "longitude", "latitude"],
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (PRODUCT / "chile_synthetics.txt").write_text("".join(name + "\n" for name in batches))
