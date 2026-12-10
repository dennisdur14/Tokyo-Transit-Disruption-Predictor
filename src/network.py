"""Which bus routes meet which rail lines -- worked out automatically from names and distance.

    python -m src.network bus-stops   # every Toei bus route and its stops, from Toei's GTFS (no key)
    python -m src.network stations    # rail stations from ODPT (Tokyo Metro etc. need ODPT_API_KEY)
    python -m src.network links       # show the links and compare them with the hand-made ones

Many Toei bus stops are named after the station they serve: 春日駅前 is "in front of Kasuga
Station". A route is linked to a rail line when one of its stops has the same name as one of
the line's stations AND lies within 600 m of it, so a same-named place elsewhere can't match.
Meeting a line at 2+ stations counts as running parallel to it; at 1 station, as crossing it.

Only the standard library and requests are used, so the GitHub Action can run `stations`.
"""
from __future__ import annotations

import argparse
import csv
import io
import math
import re
import unicodedata
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import requests

from src.config import BUS_ROUTES, DATA_DIR, ODPT_API_KEY, ROUTE_RAIL_LINKS, TOEI_BUS_GTFS_URL

REFERENCE_DIR = DATA_DIR / "reference"
BUS_STOPS_CSV = REFERENCE_DIR / "bus_route_stops.csv"
STATIONS_CSV = REFERENCE_DIR / "rail_stations.csv"
MAX_DISTANCE_M = 600
ODPT_STATION_PUBLIC_URL = "https://api-public.odpt.org/api/v4/odpt:Station"
ODPT_STATION_URL = "https://api.odpt.org/api/v4/odpt:Station"
# Toei needs no key. MIR (Tsukuba Express) joined ODPT's train-information feed on 5 Dec 2026.
KEYED_OPERATORS = ["TokyoMetro", "TWR", "MIR", "TamaMonorail", "YokohamaMunicipal"]

_BRACKETS = re.compile(r"[(\[〈《【⟨].*?[)\]〉》】⟩]")
_STATION_SUFFIX = re.compile(r"駅(?:前|[^駅]{0,6}口)?$")  # 駅 / 駅前 / 駅西口 / 駅丸の内南口 / 駅入口
_LINE_PREFIX = re.compile(r"^.{1,8}?線(?=.)")  # りんかい線天王洲アイル -> 天王洲アイル


def place_key(name: str | None) -> str:
    """Comparable form of a station or stop name: 「市ヶ谷駅前」 and 「市ケ谷」 both become 市ケ谷."""
    s = unicodedata.normalize("NFKC", name or "")
    s = _BRACKETS.sub("", s).replace("ヶ", "ケ").replace("ヵ", "カ").replace(" ", "")
    return _STATION_SUFFIX.sub("", s)


def stop_keys(stop_name: str) -> set[str]:
    key = place_key(stop_name)
    return {key, _LINE_PREFIX.sub("", key)} - {""}


def distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6_371_000 * math.asin(math.sqrt(a))


@dataclass(frozen=True, order=True)
class Link:
    route: str  # Toei route_short_name (NFKC), e.g. 都01(T01)
    line_id: str  # ODPT railway ID
    stations: tuple[str, ...]  # shared station names

    @property
    def relation(self) -> str:
        return "parallel" if len(self.stations) >= 2 else "crosses"


def auto_links(bus_stops: list[dict], stations: list[dict], max_distance_m: float = MAX_DISTANCE_M) -> list[Link]:
    """Link routes to lines whose stations share a name with one of the route's stops, nearby."""
    by_key: dict[str, list[dict]] = defaultdict(list)
    for s in stations:
        if s.get("lat") not in (None, "") and s.get("lon") not in (None, ""):
            by_key[place_key(s["name_ja"])].append(s)
    shared: dict[tuple[str, str], set[str]] = defaultdict(set)
    for stop in bus_stops:
        for key in stop_keys(stop["stop_name"]):
            for s in by_key.get(key, []):
                d = distance_m(float(stop["lat"]), float(stop["lon"]), float(s["lat"]), float(s["lon"]))
                if d <= max_distance_m:
                    shared[(stop["route"], s["line_id"])].add(s["name_ja"])
    return sorted(Link(route, line, tuple(sorted(names))) for (route, line), names in shared.items())


# ----------------------------------------------------------------------------------------
# Building the reference files
# ----------------------------------------------------------------------------------------
def bus_route_stops(gtfs_zip: Path) -> list[dict]:
    """Every (route, stop) pair served by any trip in Toei's GTFS timetable."""
    def rows(z, name):
        return csv.DictReader(io.TextIOWrapper(z.open(name), encoding="utf-8-sig"))

    nfkc = lambda s: unicodedata.normalize("NFKC", s or "").strip()  # noqa: E731
    with zipfile.ZipFile(gtfs_zip) as z:
        route_names = {r["route_id"]: nfkc(r["route_short_name"]) for r in rows(z, "routes.txt")}
        trip_route = {r["trip_id"]: r["route_id"] for r in rows(z, "trips.txt")}
        stops = {r["stop_id"]: (nfkc(r["stop_name"]), r["stop_lat"], r["stop_lon"]) for r in rows(z, "stops.txt")}
        pairs = {(trip_route[r["trip_id"]], r["stop_id"]) for r in rows(z, "stop_times.txt") if r["trip_id"] in trip_route}
    return [{"route": route_names[rid], "gtfs_route_id": rid, "stop_id": sid, "stop_name": stops[sid][0],
             "lat": stops[sid][1], "lon": stops[sid][2]} for rid, sid in sorted(pairs) if sid in stops]


def fetch_stations(api_key: str = ODPT_API_KEY) -> list[dict]:
    requests_to_make = [(ODPT_STATION_PUBLIC_URL, {"odpt:operator": "odpt.Operator:Toei"})]
    if api_key:
        requests_to_make += [(ODPT_STATION_URL, {"odpt:operator": f"odpt.Operator:{op}", "acl:consumerKey": api_key})
                             for op in KEYED_OPERATORS]
    else:
        print("ODPT_API_KEY not set: only Toei stations will be fetched.")
    out = []
    for url, params in requests_to_make:
        resp = requests.get(url, params=params, timeout=60)
        resp.raise_for_status()
        for it in resp.json():
            title = it.get("odpt:stationTitle") or {}
            out.append({"line_id": it.get("odpt:railway", ""), "station_id": it.get("owl:sameAs", ""),
                        "name_ja": title.get("ja", it.get("dc:title", "")), "name_en": title.get("en", ""),
                        "lat": it.get("geo:lat", ""), "lon": it.get("geo:long", "")})
    return sorted(out, key=lambda r: (r["line_id"], r["station_id"]))


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {path}")


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_reference(bus_stops_csv: Path = BUS_STOPS_CSV, stations_csv: Path = STATIONS_CSV):
    """(bus_stops, stations) from the committed reference files, or None if they're missing."""
    if not (Path(bus_stops_csv).exists() and Path(stations_csv).exists()):
        return None
    return read_csv(Path(bus_stops_csv)), read_csv(Path(stations_csv))


def compare_with_hand_links(links: list[Link]) -> dict[str, list]:
    """How the automatic links line up with the 24 typed in by hand for the original 8 routes."""
    route_of = {r.route_id: r.gtfs_short_name for r in BUS_ROUTES}
    hand = {(route_of[r], line) for r, line, _ in ROUTE_RAIL_LINKS}
    auto = {(l.route, l.line_id) for l in links if l.route in route_of.values()}
    return {"both": sorted(hand & auto), "hand_only": sorted(hand - auto), "auto_only": sorted(auto - hand)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["bus-stops", "stations", "links"])
    parser.add_argument("--gtfs", help="Toei GTFS zip (downloaded if omitted)")
    parser.add_argument("--out", help="output CSV path")
    args = parser.parse_args()

    if args.command == "bus-stops":
        gtfs = Path(args.gtfs) if args.gtfs else None
        if gtfs is None:
            gtfs = REFERENCE_DIR / "ToeiBus-GTFS.zip"
            gtfs.parent.mkdir(parents=True, exist_ok=True)
            gtfs.write_bytes(requests.get(TOEI_BUS_GTFS_URL, timeout=180).content)
        write_csv(bus_route_stops(gtfs), Path(args.out or BUS_STOPS_CSV))
    elif args.command == "stations":
        write_csv(fetch_stations(), Path(args.out or STATIONS_CSV))
    else:
        ref = load_reference()
        if ref is None:
            raise SystemExit("Reference files missing: run `bus-stops` and `stations` first.")
        links = auto_links(*ref)
        routes = {l.route for l in links}
        print(f"{len(links)} links between {len(routes)} bus routes and {len({l.line_id for l in links})} rail lines "
              f"({sum(l.relation == 'parallel' for l in links)} parallel, {sum(l.relation == 'crosses' for l in links)} crossing)")
        cmp = compare_with_hand_links(links)
        print(f"vs. the 24 hand-made links: {len(cmp['both'])} found automatically, {len(cmp['hand_only'])} missed, "
              f"{len(cmp['auto_only'])} extra")
        for name, items in cmp.items():
            if name != "both":
                for route, line in items:
                    print(f"  {name}: {route} - {line.split(':')[-1]}")


if __name__ == "__main__":
    main()
