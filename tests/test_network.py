"""Automatic bus-route to rail-line linking (src/network.py)."""
from __future__ import annotations

import pytest

from src.network import auto_links, compare_with_hand_links, load_reference, place_key, stop_keys


@pytest.mark.parametrize(
    "name, key",
    [("春日駅前", "春日"), ("広尾駅前(広尾橋)", "広尾"), ("東京駅丸の内南口", "東京"), ("市ヶ谷駅入口", "市ケ谷"),
     ("押上〈スカイツリー前〉", "押上"), ("築地", "築地"), ("王子駅前", "王子"), ("新橋駅北口", "新橋")],
)
def test_place_key(name, key):
    assert place_key(name) == key


def test_line_name_prefix_is_ignored_for_stops():
    assert "天王洲アイル" in stop_keys("りんかい線天王洲アイル駅前")


KASUGA = {"lat": 35.7090, "lon": 139.7524}
HONGO = {"lat": 35.7069, "lon": 139.7600}


def _station(line, name, pos):
    return {"line_id": line, "station_id": f"{line}.{name}", "name_ja": name, "name_en": "", **pos}


def _stop(route, name, pos):
    return {"route": route, "gtfs_route_id": route, "stop_id": f"{route}-{name}", "stop_name": name,
            "lat": pos["lat"] + 0.001, "lon": pos["lon"]}  # ~110 m from the station


def test_links_need_a_name_match_and_closeness():
    stations = [_station("A", "春日", KASUGA), _station("A", "本郷三丁目", HONGO),
                _station("FAR", "春日", {"lat": 35.45, "lon": 139.60})]  # same name, ~30 km away
    stops = [_stop("R1", "春日駅前", KASUGA), _stop("R1", "本郷三丁目駅前", HONGO),
             {**_stop("R2", "春日駅前", KASUGA), "lat": 35.6, "lon": 139.7}]  # same name, far from both
    links = auto_links(stops, stations)
    assert [(l.route, l.line_id, l.relation) for l in links] == [("R1", "A", "parallel")]
    assert links[0].stations == ("春日", "本郷三丁目")


def test_one_shared_station_counts_as_crossing():
    links = auto_links([_stop("R1", "春日駅前", KASUGA)], [_station("A", "春日", KASUGA)])
    assert links[0].relation == "crosses"


@pytest.mark.skipif(load_reference() is None, reason="data/reference files not present")
def test_automatic_links_reproduce_every_hand_made_link():
    comparison = compare_with_hand_links(auto_links(*load_reference()))
    assert comparison["hand_only"] == []
    assert len(comparison["both"]) == 24
