"""Spatiotemporal rainfall integration (paper Section 3.1.4, Fig. 3).

Workflow reproduced here:

  text summary -> extract location + date -> human review -> geocode with
  OpenStreetMap Nominatim -> build a date window around the event -> retrieve
  rainfall for nearby points -> plot and compare against the event date.

DATA SOURCE NOTE
----------------
The paper retrieves raingauge records from the Hong Kong CSDI (Common Spatial
Data Infrastructure). CSDI historical raingauge series are not available
through an open, key-free HTTP API, so this project offers:

  1. **CSV upload** - the faithful path. Export raingauge data from CSDI (or
     any other authority) and upload it. Columns: ``date``, ``rainfall_mm``,
     optional ``station``.
  2. **Open-Meteo ERA5 archive** - a live, free, key-free reanalysis archive
     covering 1940 to the present. This is real data, but it is *reanalysis on
     a coarse grid*, which smooths localised convective extremes compared with
     a nearby raingauge. The app states this wherever ERA5 data is shown.
  3. **Bundled sample CSVs** - cached ERA5 responses, for offline demos.

No rainfall value is ever synthesised.
"""
from __future__ import annotations

import json
import logging
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import date, timedelta

from config.settings import Settings, get_settings

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Step 1: extract location and date from the generated summary
# --------------------------------------------------------------------------- #
@dataclass
class EventLocation:
    location: str | None
    event_date: date | None
    source: str              # "llm" | "deterministic" | "manual"
    confidence: str = "medium"
    notes: list[str] = field(default_factory=list)


RECOGNISER_SYSTEM = (
    "You extract structured metadata from landslide investigation summaries. "
    "You return strict JSON and never guess: if a field is absent, return null."
)

RECOGNISER_USER = """Extract the landslide location and occurrence date from the summary below.

Return JSON: {{"date": "YYYYMMDD" or null, "location": "<place name>" or null}}

The location should be a geocodable place name (estate, street, district, city),
exactly as the summary states it. Do not invent a location.

SUMMARY:
{summary}
"""

_PROPER_NOUN_RE = re.compile(
    r"\b(?:below|at|near|in|on|of)\s+((?:[A-Z][\w'\-]+\s+){1,4}"
    r"(?:Lau|Road|Street|Estate|Avenue|Lane|Terrace|Hill|Path|Court|Garden|Village|Bay|Island))\b"
)


def extract_event_metadata_deterministic(summary_text: str) -> EventLocation:
    """Rule-based location/date extraction (Local Mode)."""
    from core.temporal import infer_event_date, parse_date

    notes: list[str] = []
    event_date = infer_event_date(summary_text.splitlines()) or parse_date(summary_text)

    counts: dict[str, int] = {}
    for m in _PROPER_NOUN_RE.finditer(summary_text):
        name = re.sub(r"\s+", " ", m.group(1)).strip()
        counts[name] = counts.get(name, 0) + 1
    location = max(counts, key=counts.get) if counts else None
    if location is None:
        notes.append(
            "No place name matching a street/estate pattern was found. Enter the location manually."
        )
    return EventLocation(
        location=location,
        event_date=event_date,
        source="deterministic",
        confidence="low" if location is None else "medium",
        notes=notes,
    )


def extract_event_metadata(summary_text: str, client=None) -> EventLocation:
    """Extract with the LLM recogniser when available, else deterministically."""
    if client is not None and client.available:
        data, resp = client.chat_json(
            RECOGNISER_SYSTEM, RECOGNISER_USER.format(summary=summary_text[:16000]),
            temperature=0.0,
        )
        if data:
            raw_date = data.get("date")
            parsed: date | None = None
            if raw_date:
                digits = re.sub(r"\D", "", str(raw_date))
                if len(digits) == 8:
                    try:
                        parsed = date(int(digits[:4]), int(digits[4:6]), int(digits[6:8]))
                    except ValueError:
                        parsed = None
            return EventLocation(
                location=(data.get("location") or None),
                event_date=parsed,
                source="llm",
                confidence="medium",
                notes=["Review and correct these values before retrieving rainfall data."],
            )
        logger.warning("LLM recogniser failed: %s", resp.error)
    return extract_event_metadata_deterministic(summary_text)


# --------------------------------------------------------------------------- #
# Step 2: geocoding (OpenStreetMap Nominatim, as in the paper)
# --------------------------------------------------------------------------- #
@dataclass
class GeocodeResult:
    query: str
    latitude: float
    longitude: float
    display_name: str
    provider: str = "OpenStreetMap Nominatim"
    licence: str = ""


_GEOCODE_CACHE: dict[str, GeocodeResult] = {}


def clear_geocode_cache() -> int:
    """Clear remembered map lookups and return how many entries were dropped."""
    removed = len(_GEOCODE_CACHE)
    _GEOCODE_CACHE.clear()
    return removed


def geocode(query: str, settings: Settings | None = None) -> GeocodeResult:
    """Resolve a place name to coordinates. Raises on failure."""
    settings = settings or get_settings()
    cache_key = f"{settings.nominatim_url}|{query.strip().lower()}"
    if cache_key in _GEOCODE_CACHE:
        return _GEOCODE_CACHE[cache_key]
    url = f"{settings.nominatim_url}?" + urllib.parse.urlencode(
        {"q": query, "format": "json", "limit": 1}
    )
    req = urllib.request.Request(url, headers={"User-Agent": settings.http_user_agent})
    with urllib.request.urlopen(req, timeout=settings.network_timeout_s) as resp:
        payload = json.load(resp)
    if not payload:
        raise LookupError(f"Nominatim returned no match for {query!r}.")
    first = payload[0]
    result = GeocodeResult(
        query=query,
        latitude=float(first["lat"]),
        longitude=float(first["lon"]),
        display_name=str(first.get("display_name", query)),
        licence=str(first.get("licence", "")),
    )
    if len(_GEOCODE_CACHE) >= 64:
        _GEOCODE_CACHE.clear()
    _GEOCODE_CACHE[cache_key] = result
    return result


# --------------------------------------------------------------------------- #
# Step 3: date window
# --------------------------------------------------------------------------- #
def build_date_window(event_date: date, days: int = 14) -> tuple[date, date]:
    """Window of +/- ``days`` around the event (the paper uses two weeks)."""
    if days < 1:
        raise ValueError("window must be at least one day")
    return event_date - timedelta(days=days), event_date + timedelta(days=days)


# --------------------------------------------------------------------------- #
# Step 4: rainfall retrieval
# --------------------------------------------------------------------------- #
@dataclass
class RainfallSeries:
    station: str
    latitude: float | None
    longitude: float | None
    distance_km: float | None
    dates: list[date]
    values_mm: list[float]
    source: str
    source_detail: str = ""

    @property
    def total_mm(self) -> float:
        return float(sum(v for v in self.values_mm if v is not None))

    @property
    def average_daily_mm(self) -> float:
        """Mean daily rainfall across non-null days."""
        vals = [v for v in self.values_mm if v is not None]
        return float(sum(vals) / len(vals)) if vals else 0.0

    @property
    def median_daily_mm(self) -> float:
        """Middle daily rainfall value across non-null days."""
        vals = sorted(v for v in self.values_mm if v is not None)
        if not vals:
            return 0.0
        mid = len(vals) // 2
        if len(vals) % 2 == 1:
            return float(vals[mid])
        return float((vals[mid - 1] + vals[mid]) / 2.0)

    @property
    def max_daily_mm(self) -> float:
        """Highest single-day rainfall value in this series."""
        pk = self.peak()
        return float(pk[1]) if pk else 0.0

    def peak(self) -> tuple[date, float] | None:
        pairs = [(d, v) for d, v in zip(self.dates, self.values_mm) if v is not None]
        return max(pairs, key=lambda p: p[1]) if pairs else None

    def wet_days_count(self, threshold_mm: float = 1.0) -> int:
        """Count days with rainfall at or above ``threshold_mm``."""
        return sum(1 for v in self.values_mm if v is not None and v >= threshold_mm)

    def dry_days_count(self, threshold_mm: float = 1.0) -> int:
        """Count days with rainfall strictly below ``threshold_mm``."""
        return sum(1 for v in self.values_mm if v is not None and v < threshold_mm)

    @property
    def date_range(self) -> tuple[date, date] | None:
        """Return the first and last dates covered by this series."""
        if not self.dates:
            return None
        return min(self.dates), max(self.dates)


@dataclass
class RainfallBundle:
    series: list[RainfallSeries]
    source: str
    available: bool
    detail: str
    event_date: date | None = None
    window: tuple[date, date] | None = None
    caveats: list[str] = field(default_factory=list)


# The Open-Meteo ERA5 archive serves an effective cell of roughly 0.25 degrees
# (~25-30 km). Smaller offsets resolve to the SAME cell and return identical
# series, so the offsets below are spaced to hit genuinely distinct cells.
ERA5_CELL_DEG = 0.25
_GRID_OFFSETS = [
    (0.00, 0.00),
    (ERA5_CELL_DEG, 0.00), (-ERA5_CELL_DEG, 0.00),
    (0.00, ERA5_CELL_DEG), (0.00, -ERA5_CELL_DEG),
    (ERA5_CELL_DEG, ERA5_CELL_DEG), (-ERA5_CELL_DEG, -ERA5_CELL_DEG),
    (ERA5_CELL_DEG, -ERA5_CELL_DEG), (-ERA5_CELL_DEG, ERA5_CELL_DEG),
]


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    import math

    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def fetch_open_meteo(
    latitude: float,
    longitude: float,
    start: date,
    end: date,
    *,
    n_points: int = 5,
    settings: Settings | None = None,
) -> RainfallBundle:
    """Retrieve daily precipitation from the Open-Meteo ERA5 archive.

    Several surrounding grid points are queried so the spatial variability can
    be inspected, mirroring the paper's "five nearest raingauges" view. These
    are ERA5 grid points, NOT raingauges, and are labelled as such.
    """
    settings = settings or get_settings()
    caveats = [
        "Source: Open-Meteo ERA5 reanalysis archive (free, no API key).",
        "ERA5 is a gridded reanalysis, not a gauge record. It smooths localised "
        "convective extremes, so daily peaks are typically LOWER than a nearby "
        "raingauge would record. For quantitative work, upload the authority's "
        "raingauge CSV instead.",
        "These are ERA5 grid points, not physical raingauges. Distinct values appear "
        "only about 0.25 degrees (~25-30 km) apart in this archive, so the "
        "surrounding points are far coarser than a municipal raingauge network.",
    ]

    from concurrent.futures import ThreadPoolExecutor

    offsets = _GRID_OFFSETS[: max(1, n_points)]

    def _fetch_point(idx_offset: tuple[int, tuple[float, float]]) -> tuple[RainfallSeries | None, str | None]:
        i, (dlat, dlon) = idx_offset
        lat, lon = latitude + dlat, longitude + dlon
        params = urllib.parse.urlencode({
            "latitude": f"{lat:.6f}", "longitude": f"{lon:.6f}",
            "start_date": start.isoformat(), "end_date": end.isoformat(),
            "daily": "precipitation_sum", "timezone": "auto",
        })
        url = f"{settings.open_meteo_url}?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": settings.http_user_agent})
        try:
            with urllib.request.urlopen(req, timeout=settings.network_timeout_s) as resp:
                payload = json.load(resp)
        except Exception as exc:  # noqa: BLE001
            return None, str(exc)

        daily = payload.get("daily") or {}
        times = daily.get("time") or []
        values = daily.get("precipitation_sum") or []
        if not times:
            return None, None
        glat, glon = float(payload.get("latitude", lat)), float(payload.get("longitude", lon))
        return (
            RainfallSeries(
                station=f"ERA5 grid {i + 1} ({glat:.3f}, {glon:.3f})",
                latitude=glat, longitude=glon,
                distance_km=round(_haversine_km(latitude, longitude, glat, glon), 2),
                dates=[date.fromisoformat(t) for t in times],
                values_mm=[float(v) if v is not None else 0.0 for v in values],
                source="open-meteo-era5",
                source_detail="ERA5 reanalysis via the Open-Meteo archive API.",
            ),
            None,
        )

    series: list[RainfallSeries] = []
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=min(5, len(offsets))) as pool:
        for item, err in pool.map(_fetch_point, enumerate(offsets)):
            if item is not None:
                series.append(item)
            elif err is not None:
                errors.append(err)

    # Different offsets can land in the same ERA5 cell while the API echoes back
    # slightly different coordinates, so de-duplicate on the returned VALUES.
    unique: dict[tuple, RainfallSeries] = {}
    for item in series:
        key = tuple(round(v, 3) for v in item.values_mm)
        existing = unique.get(key)
        if existing is None or (item.distance_km or 0) < (existing.distance_km or 0):
            unique[key] = item
    series = sorted(unique.values(), key=lambda it: it.distance_km or 0.0)
    for rank, item in enumerate(series, start=1):
        item.station = f"ERA5 cell {rank} ({item.latitude:.2f}, {item.longitude:.2f})"

    if not series:
        return RainfallBundle(
            [], "open-meteo-era5", False,
            "Could not retrieve ERA5 rainfall data. " + ("; ".join(errors[:2]) if errors else ""),
            caveats=caveats,
        )

    if len(series) < n_points:
        caveats.append(
            f"{len(series)} distinct ERA5 grid cell(s) resolved from {n_points} requested "
            "sample points (neighbouring offsets fall in the same cell)."
        )

    return RainfallBundle(
        series, "open-meteo-era5", True,
        f"Retrieved {len(series)} ERA5 grid series from the Open-Meteo archive.",
        window=(start, end), caveats=caveats,
    )


def load_rainfall_csv(file_or_path, *, source_label: str = "user CSV upload") -> RainfallBundle:
    """Load rainfall from a CSV with columns: date, rainfall_mm, [station]."""
    import pandas as pd

    df = pd.read_csv(file_or_path)
    cols = {c.lower().strip(): c for c in df.columns}

    date_col = next((cols[c] for c in ("date", "day", "datetime", "time") if c in cols), None)
    value_col = next(
        (cols[c] for c in ("rainfall_mm", "rainfall", "precipitation_mm", "precipitation",
                           "rain_mm", "value", "mm") if c in cols),
        None,
    )
    station_col = next((cols[c] for c in ("station", "gauge", "raingauge", "name") if c in cols), None)

    if date_col is None or value_col is None:
        raise ValueError(
            "CSV must contain a date column ('date') and a rainfall column "
            f"('rainfall_mm'). Found: {list(df.columns)}"
        )

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    before = len(df)
    df = df.dropna(subset=[date_col])
    dropped = before - len(df)

    series: list[RainfallSeries] = []
    groups = df.groupby(station_col) if station_col else [("Uploaded series", df)]
    for name, sub in groups:
        sub = sub.sort_values(date_col)
        series.append(
            RainfallSeries(
                station=str(name),
                latitude=None, longitude=None, distance_km=None,
                dates=[d.date() for d in sub[date_col]],
                values_mm=[float(v) if v == v else 0.0 for v in sub[value_col]],
                source="csv",
                source_detail=source_label,
            )
        )

    caveats = [f"Source: {source_label}. Values are used exactly as supplied."]
    if dropped:
        caveats.append(f"{dropped} row(s) with unparseable dates were skipped.")
    return RainfallBundle(
        series, "csv", True, f"Loaded {len(series)} series from CSV.", caveats=caveats
    )


# --------------------------------------------------------------------------- #
# Step 5: peak detection and event comparison
# --------------------------------------------------------------------------- #
@dataclass
class RainfallPeak:
    station: str
    date: date
    value_mm: float
    days_from_event: int | None


def find_peaks(
    bundle: RainfallBundle, event_date: date | None, *, top_n: int = 3, min_mm: float = 1.0
) -> list[RainfallPeak]:
    """Return the largest daily totals per series, with their offset from the event."""
    if top_n <= 0:
        return []
    peaks: list[RainfallPeak] = []
    for s in bundle.series:
        pairs = sorted(
            ((d, v) for d, v in zip(s.dates, s.values_mm) if v is not None and v >= min_mm),
            key=lambda p: -p[1],
        )
        for d, v in pairs[:top_n]:
            peaks.append(
                RainfallPeak(
                    station=s.station, date=d, value_mm=float(v),
                    days_from_event=(d - event_date).days if event_date else None,
                )
            )
    return sorted(peaks, key=lambda p: -p.value_mm)


def antecedent_totals(
    series: RainfallSeries, event_date: date, windows: tuple[int, ...] = (1, 3, 7, 14, 15)
) -> dict[str, float]:
    """Rolling rainfall totals before and including the event day."""
    lookup: dict[date, float] = {}
    for d, v in zip(series.dates, series.values_mm):
        lookup[d] = lookup.get(d, 0.0) + (v or 0.0)
    out: dict[str, float] = {}
    for w in windows:
        total = sum(lookup.get(event_date - timedelta(days=i), 0.0) for i in range(w))
        out[f"{w}-day antecedent (to event day)"] = round(total, 1)
    out["Event day"] = round(lookup.get(event_date, 0.0), 1)
    return out


def summarise_rainfall(bundle: RainfallBundle, event_date: date | None) -> list[str]:
    """Plain-language findings, stated only where the data supports them."""
    if not bundle.available or not bundle.series:
        return ["No rainfall data is available, so no rainfall interpretation is offered."]

    lines: list[str] = []
    nearest = bundle.series[0]
    peak = nearest.peak()
    if peak:
        lines.append(
            f"At {nearest.station}, the largest daily total in the window was "
            f"{peak[1]:.1f} mm on {peak[0].strftime('%d %B %Y')}."
        )
    if event_date:
        totals = antecedent_totals(nearest, event_date)
        lines.append(
            f"Rainfall on the event day ({event_date.strftime('%d %B %Y')}) was "
            f"{totals['Event day']:.1f} mm; the 3-day antecedent total was "
            f"{totals['3-day antecedent (to event day)']:.1f} mm and the 14-day total "
            f"{totals['14-day antecedent (to event day)']:.1f} mm."
        )
        if peak:
            offset = (peak[0] - event_date).days
            if offset == 0:
                lines.append("The largest daily rainfall in the window fell on the event day itself.")
            elif -3 <= offset < 0:
                lines.append(
                    f"The largest daily rainfall fell {abs(offset)} day(s) BEFORE the landslide, "
                    "consistent with failure following a period of intense rainfall."
                )
            elif 0 < offset <= 3:
                lines.append(
                    f"The largest daily rainfall fell {offset} day(s) AFTER the landslide, so the "
                    "peak in this window did not trigger the event."
                )
            else:
                lines.append(
                    f"The largest daily rainfall in the window is {abs(offset)} day(s) from the "
                    "event and is unlikely to be directly related."
                )
    lines.extend(bundle.caveats)
    return lines


def rolling_cumulative_max(series: RainfallSeries, window_days: int = 3) -> tuple[date, float] | None:
    """Return ``(end_date, max_total_mm)`` for the wettest ``window_days``-day stretch."""
    if window_days < 1 or not series.dates or not series.values_mm:
        return None
    pairs = sorted(zip(series.dates, series.values_mm), key=lambda p: p[0])
    if len(pairs) < window_days:
        return (pairs[-1][0], float(sum(v for _, v in pairs)))
    running = sum(v for _, v in pairs[:window_days])
    best_total = running
    best_end = pairs[window_days - 1][0]
    for i in range(window_days, len(pairs)):
        running += pairs[i][1] - pairs[i - window_days][1]
        if running > best_total:
            best_total = running
            best_end = pairs[i][0]
    return (best_end, float(best_total))


def rainfall_intensity_label(daily_mm: float) -> str:
    """Plain-language label for a daily rainfall total in millimetres."""
    if daily_mm < 1.0:
        return "Dry"
    if daily_mm < 10.0:
        return "Light"
    if daily_mm < 35.0:
        return "Moderate"
    if daily_mm < 65.0:
        return "Heavy"
    if daily_mm < 115.0:
        return "Very heavy"
    return "Extreme"


def compute_event_window_stats(series: RainfallSeries, event_date: date) -> dict[str, float]:
    """Split rainfall totals into before, on, and after the event date."""
    before = 0.0
    on_day = 0.0
    after = 0.0
    for d, v in zip(series.dates, series.values_mm):
        amount = float(v or 0.0)
        if d < event_date:
            before += amount
        elif d == event_date:
            on_day += amount
        else:
            after += amount
    total = before + on_day + after
    return {
        "before_mm": round(before, 1),
        "event_day_mm": round(on_day, 1),
        "after_mm": round(after, 1),
        "total_mm": round(total, 1),
    }


def rainfall_summary_to_csv(bundle: RainfallBundle) -> str:
    """Export per-station rainfall summary stats as a CSV string."""
    import csv
    import io

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "station", "distance_km", "total_mm", "average_daily_mm",
        "wet_days", "dry_days", "peak_date", "peak_mm", "peak_intensity",
    ])
    for s in bundle.series:
        pk = s.peak()
        writer.writerow([
            s.station,
            f"{s.distance_km:.2f}" if s.distance_km is not None else "",
            f"{s.total_mm:.1f}",
            f"{s.average_daily_mm:.2f}",
            s.wet_days_count(),
            s.dry_days_count(),
            pk[0].isoformat() if pk else "",
            f"{pk[1]:.1f}" if pk else "",
            rainfall_intensity_label(pk[1]) if pk else "",
        ])
    return buf.getvalue()


def longest_wet_streak(series: RainfallSeries, threshold_mm: float = 1.0) -> int:
    """Return the longest run of back-to-back days at or above ``threshold_mm``."""
    pairs = sorted(zip(series.dates, series.values_mm), key=lambda p: p[0])
    best = 0
    current = 0
    prev_date: date | None = None
    for d, v in pairs:
        if v is not None and v >= threshold_mm:
            if prev_date is not None and (d - prev_date).days == 1:
                current += 1
            else:
                current = 1
            if current > best:
                best = current
            prev_date = d
        else:
            current = 0
            prev_date = None
    return best


def longest_dry_streak(series: RainfallSeries, threshold_mm: float = 1.0) -> int:
    """Return the longest run of back-to-back days below ``threshold_mm``."""
    pairs = sorted(zip(series.dates, series.values_mm), key=lambda p: p[0])
    best = 0
    current = 0
    prev_date: date | None = None
    for d, v in pairs:
        if v is not None and v < threshold_mm:
            if prev_date is not None and (d - prev_date).days == 1:
                current += 1
            else:
                current = 1
            if current > best:
                best = current
            prev_date = d
        else:
            current = 0
            prev_date = None
    return best


def event_day_share_pct(series: RainfallSeries, event_date: date) -> float:
    """Percentage of the window's total rainfall that fell on the event day."""
    stats = compute_event_window_stats(series, event_date)
    total = stats["total_mm"]
    if total <= 0:
        return 0.0
    return round(100.0 * stats["event_day_mm"] / total, 1)


def station_spread_summary(bundle: RainfallBundle) -> dict[str, float]:
    """Compare total rainfall across all loaded stations or grid cells."""
    if not bundle.series:
        return {"min_mm": 0.0, "max_mm": 0.0, "mean_mm": 0.0, "spread_mm": 0.0}
    totals = [s.total_mm for s in bundle.series]
    low = min(totals)
    high = max(totals)
    return {
        "min_mm": round(low, 1),
        "max_mm": round(high, 1),
        "mean_mm": round(sum(totals) / len(totals), 1),
        "spread_mm": round(high - low, 1),
    }


def daily_rainfall_to_csv(bundle: RainfallBundle, event_date: date | None = None) -> str:
    """Export every daily rainfall row across all stations as a CSV string."""
    import csv
    import io

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["station", "date", "days_from_event", "rainfall_mm", "intensity"])
    for s in bundle.series:
        for d, v in sorted(zip(s.dates, s.values_mm), key=lambda p: p[0]):
            amount = float(v or 0.0)
            offset = (d - event_date).days if event_date else ""
            writer.writerow([
                s.station,
                d.isoformat(),
                offset,
                f"{amount:.1f}",
                rainfall_intensity_label(amount),
            ])
    return buf.getvalue()


def check_rainfall_thresholds(series: RainfallSeries, event_date: date) -> list[str]:
    """Check if rainfall around the event crossed common heavy-rain levels."""
    totals = antecedent_totals(series, event_date, windows=(1, 3, 7))
    notes: list[str] = []
    if totals["Event day"] >= 65.0:
        notes.append(f"Event day rain was {totals['Event day']:.1f} mm (above 65 mm heavy rain mark).")
    if totals["3-day antecedent (to event day)"] >= 150.0:
        notes.append(
            f"3-day total was {totals['3-day antecedent (to event day)']:.1f} mm "
            "(above 150 mm 3-day mark)."
        )
    if totals["7-day antecedent (to event day)"] >= 250.0:
        notes.append(
            f"7-day total was {totals['7-day antecedent (to event day)']:.1f} mm "
            "(above 250 mm 7-day mark)."
        )
    if not notes:
        notes.append("Rainfall stayed below the preset heavy-rain marks in this window.")
    return notes


def peak_day_context(series: RainfallSeries, event_date: date | None = None) -> dict | None:
    """Return the wettest day, its intensity label, days from event, and 3-day total."""
    peak = series.peak()
    if peak is None:
        return None
    pk_date, pk_mm = peak
    totals = antecedent_totals(series, pk_date, windows=(3,))
    return {
        "date": pk_date.isoformat(),
        "rainfall_mm": round(float(pk_mm), 1),
        "intensity": rainfall_intensity_label(pk_mm),
        "days_from_event": (pk_date - event_date).days if event_date else None,
        "three_day_total_mm": totals["3-day antecedent (to event day)"],
    }


def cumulative_series(series: RainfallSeries) -> tuple[list[date], list[float]]:
    """Return sorted dates and running total rainfall in millimetres."""
    pairs = sorted(zip(series.dates, series.values_mm), key=lambda p: p[0])
    dates_out: list[date] = []
    totals: list[float] = []
    running = 0.0
    for d, v in pairs:
        running += float(v or 0.0)
        dates_out.append(d)
        totals.append(round(running, 1))
    return dates_out, totals


def rolling_sum_series(
    series: RainfallSeries, window_days: int = 3
) -> tuple[list[date], list[float]]:
    """Return sorted dates and rolling ``window_days`` rainfall totals."""
    if window_days < 1:
        raise ValueError("window_days must be at least 1")
    pairs = sorted(zip(series.dates, series.values_mm), key=lambda p: p[0])
    dates_out: list[date] = []
    totals: list[float] = []
    vals = [float(v or 0.0) for _, v in pairs]
    for i, (d, _) in enumerate(pairs):
        start = max(0, i - window_days + 1)
        dates_out.append(d)
        totals.append(round(sum(vals[start : i + 1]), 1))
    return dates_out, totals


def daily_change_mm(series: RainfallSeries) -> list[tuple[date, float]]:
    """Return how much daily rainfall went up or down compared with the day before."""
    pairs = sorted(zip(series.dates, series.values_mm), key=lambda p: p[0])
    if len(pairs) < 2:
        return []
    changes: list[tuple[date, float]] = []
    for i in range(1, len(pairs)):
        prev_val = float(pairs[i - 1][1] or 0.0)
        curr_val = float(pairs[i][1] or 0.0)
        changes.append((pairs[i][0], round(curr_val - prev_val, 1)))
    return changes


def intensity_day_counts(series: RainfallSeries) -> dict[str, int]:
    """Count how many days fall into each plain-language rain level."""
    levels = ["Dry", "Light", "Moderate", "Heavy", "Very heavy", "Extreme"]
    counts = {level: 0 for level in levels}
    for v in series.values_mm:
        if v is None:
            continue
        label = rainfall_intensity_label(float(v))
        counts[label] += 1
    return counts


def find_missing_dates(series: RainfallSeries) -> list[date]:
    """Return calendar dates missing between the first and last recorded day."""
    rng = series.date_range
    if rng is None:
        return []
    start, end = rng
    seen = set(series.dates)
    missing: list[date] = []
    cur = start + timedelta(days=1)
    while cur < end:
        if cur not in seen:
            missing.append(cur)
        cur += timedelta(days=1)
    return missing


def filter_series_by_date(
    series: RainfallSeries, start: date, end: date
) -> RainfallSeries:
    """Return a copy of the rainfall series trimmed to ``start..end`` inclusive."""
    kept = [
        (d, v)
        for d, v in zip(series.dates, series.values_mm)
        if start <= d <= end
    ]
    return RainfallSeries(
        station=series.station,
        latitude=series.latitude,
        longitude=series.longitude,
        distance_km=series.distance_km,
        dates=[d for d, _ in kept],
        values_mm=[v for _, v in kept],
        source=series.source,
        source_detail=series.source_detail,
    )


def rainfall_intensity_guide() -> list[dict[str, str]]:
    """Return a short table explaining each daily rainfall label."""
    return [
        {"Level": "Dry", "Daily rain": "Below 1 mm"},
        {"Level": "Light", "Daily rain": "1 to 9.9 mm"},
        {"Level": "Moderate", "Daily rain": "10 to 34.9 mm"},
        {"Level": "Heavy", "Daily rain": "35 to 64.9 mm"},
        {"Level": "Very heavy", "Daily rain": "65 to 114.9 mm"},
        {"Level": "Extreme", "Daily rain": "115 mm or more"},
    ]


def compare_event_to_average(series: RainfallSeries, event_date: date) -> dict[str, float]:
    """Compare event-day rainfall with the average daily rainfall in the window."""
    totals = antecedent_totals(series, event_date, windows=(1,))
    event_mm = totals["Event day"]
    avg_mm = series.average_daily_mm
    ratio = (event_mm / avg_mm) if avg_mm > 0 else 0.0
    return {
        "event_day_mm": round(event_mm, 1),
        "average_daily_mm": round(avg_mm, 2),
        "ratio_to_average": round(ratio, 2),
    }


def build_rainfall_csv_template(event_date: date | None = None) -> str:
    """Return a small sample CSV template users can fill with local gauge data."""
    base = event_date or date(2024, 7, 15)
    rows = [
        "date,rainfall_mm,station",
        f"{(base - timedelta(days=2)).isoformat()},12.4,Station A",
        f"{(base - timedelta(days=1)).isoformat()},48.0,Station A",
        f"{base.isoformat()},71.5,Station A",
        f"{(base + timedelta(days=1)).isoformat()},6.2,Station A",
    ]
    return "\n".join(rows) + "\n"
