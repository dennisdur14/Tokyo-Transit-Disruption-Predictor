"""The event study: how events are found, how delays are compared, the placebo, and that it finds a
planted effect but nothing in a world without one."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.event_study import (AFTER, BEFORE, STEPS, analyse, collect_paths, curve, excess_delay, find_onsets, load,
                             placebo_pairs, reporting_lag, run, study_events, window_change)
from src.ingest import load_simulation
from src.simulate import SimConfig

STEP = 900
T0 = int(pd.Timestamp("2026-12-09 06:00", tz="Asia/Tokyo").timestamp())  # a Wednesday, 06:00 JST
B0 = T0 + 4 * 3600  # 10:00


def _rail(line: str, states: str, start: int = T0) -> pd.DataFrame:
    """One snapshot every 15 minutes: '.' running normally, 'S' trains stopped, 'F' 振替輸送."""
    return pd.DataFrame([{
        "line_id": line, "observed_epoch": start + STEP * i + 30, "origin_epoch": None,
        "status_category": "suspended" if s == "S" else "normal",
        "is_suspended": int(s == "S"), "has_furikae_yuso": int(s == "F"),
        "parsed_cause": "none" if s == "." else "signal_power_fault",
    } for i, s in enumerate(states)])


def test_a_new_event_needs_an_hour_without_one():
    # 2 h normal | stopped 1 h | 30 min normal | stopped again: the same event | 2 h normal | new event
    rail = _rail("A", "." * 8 + "SSSS" + ".." + "SS" + "." * 8 + "FF" + "....")
    rail.loc[8:11, "origin_epoch"] = T0 + 7 * STEP + 30  # the operator says it began 15 min earlier
    onsets = find_onsets(rail)
    assert onsets["t0"].tolist() == [T0 + 8 * STEP + 30, T0 + 24 * STEP + 30]
    assert onsets["minutes"].tolist() == [60, 30]
    assert onsets["furikae"].tolist() == [False, True]
    assert reporting_lag(onsets) == {"incidents": 1, "median_min": 15.0, "quartiles_min": [15.0, 15.0]}


def test_starts_whose_time_is_unknown_are_skipped():
    just_started = _rail("A", "..SS....")  # collection began only 30 minutes before
    after_gap = pd.concat([_rail("B", "...."), _rail("B", "SS..", start=T0 + 12 * STEP)])  # 2 h with no snapshots
    assert find_onsets(pd.concat([just_started, after_gap])).empty


def test_lines_starting_together_are_one_incident_and_night_starts_are_skipped():
    rail = pd.concat([
        _rail("A", "." * 16 + "SS" + "." * 14 + "SS" + ".."),  # 10:00 and 14:00
        _rail("B", "." * 17 + "SS" + ".."),  # 10:15, like the Fukutoshin and Yurakucho lines sharing track
        _rail("C", "." * 64 + "SS"),  # 22:00: outside bus service hours
        _rail("D", "." * 24 + "SS"),  # no bus route is linked to it
    ])
    events = study_events(find_onsets(rail), linked_lines={"A", "B", "C"})
    assert events["line_id"].tolist() == ["A", "B", "A"]
    assert events["incident"].tolist() == [0, 0, 1]


def test_usual_delay_is_the_median_for_the_same_slot_and_kind_of_day():
    days = [pd.Timestamp(d, tz="Asia/Tokyo") for d in ("2026-12-07 10:00", "2026-12-08 10:00", "2026-12-09 10:00",
                                                       "2026-12-12 10:00")]  # Mon, Tue, Wed, Sat
    bus = pd.DataFrame({"route_id": "R", "bucket_15m_epoch": [int(d.timestamp()) for d in days],
                        "mean_delay_sec": [100.0, 300.0, 120.0, 900.0]})
    assert excess_delay(bus)["excess"].tolist() == [-20.0, 180.0, 0.0, 0.0]  # the Saturday has its own median


def _pairs(n: int) -> pd.DataFrame:
    return pd.DataFrame({"pair_id": range(n), "incident": range(n), "event_id": range(n), "line_id": "A",
                         "route_id": [f"R{i}" for i in range(n)], "relation": "parallel",
                         "b0": [B0 + 86400 * i for i in range(n)]})


def test_change_is_measured_against_each_routes_own_two_hours_before():
    # R0 runs 30 s late, then 150 s late from 15 minutes after the start; R1 is always 300 s late.
    excess = pd.DataFrame([{"route_id": f"R{i}", "bucket_15m_epoch": B0 + 86400 * i + STEP * k,
                            "excess": (150.0 if k >= 1 else 30.0) if i == 0 else 300.0}
                           for i in range(2) for k in STEPS])
    paths = collect_paths(_pairs(2), excess)
    after = window_change(paths, AFTER, BEFORE, n_boot=200)
    assert after["change_sec"] == 60.0 and after["pairs"] == 2 and after["incidents"] == 2
    assert after["leaving_one_incident_out_sec"] == [0.0, 120.0]
    c = curve(paths, n_boot=200).set_index("minutes")
    assert c.loc[-60, "mean"] == 0 and c.loc[30, "mean"] == 60


def test_curve_copes_with_steps_that_only_some_incidents_have():
    """Regression: adding per-incident tables with different steps used to turn every step into NaN."""
    paths = pd.DataFrame({"incident": [0, 0, 0, 1, 1], "pair_id": [0, 0, 0, 1, 1], "k": [-1, 0, 1, -1, 0],
                          "change": [0.0, 10.0, 20.0, 0.0, 30.0]})
    c = curve(paths, n_boot=200).set_index("minutes")
    assert c.loc[0, "mean"] == 20 and c.loc[15, "mean"] == 20  # step +1 has only incident 0
    assert c.loc[15, "low"] == c.loc[15, "high"] == 20
    assert np.isnan(c.loc[-120, "mean"]) and c.loc[-120, "pairs"] == 0


def test_placebo_skips_weeks_with_a_disruption_on_the_routes_lines():
    links = pd.DataFrame({"route_id": ["R0", "R0"], "line_id": ["A", "B"], "relation": ["parallel", "crosses"]})
    rail = _rail("B", "SS", start=B0 - 7 * 86400 + 3600)  # line B stopped during the week-before window
    out = placebo_pairs(_pairs(1), rail, links)
    assert out["shift_days"].tolist() == [7] and out["b0"].tolist() == [B0 + 7 * 86400]


def test_too_few_incidents_stops_with_a_clear_message():
    links = pd.DataFrame({"route_id": ["R0"], "line_id": ["A"], "relation": ["parallel"]})
    bus = pd.DataFrame({"route_id": "R0", "bucket_15m_epoch": [B0], "mean_delay_sec": [60.0]})
    with pytest.raises(SystemExit, match="Keep collecting"):
        analyse(_rail("A", "." * 16 + "SS"), links, bus)


def test_finds_the_planted_effect_and_nothing_in_the_placebo_world(tmp_path):
    reports = {}
    for planted in (True, False):
        db = tmp_path / f"sim_{planted}.db"
        load_simulation(SimConfig(days=28, seed=1, planted_effect=planted), db_path=db)
        reports[planted] = analyse(*load(db), n_boot=300)[0]["after_start"]
    found, none = reports[True], reports[False]
    assert found["linked_routes"]["low_sec"] > 60  # clearly later after the start
    assert found["by_relation"]["parallel"]["change_sec"] > found["by_relation"]["crosses"]["change_sec"]
    assert none["linked_routes"]["low_sec"] < 0 < none["linked_routes"]["high_sec"]
    assert abs(none["linked_routes"]["change_sec"]) < 30
    assert abs(found["placebo"]["change_sec"]) < 30  # weeks without a disruption look ordinary


def test_run_writes_report_curves_and_chart(tmp_path):
    db, art = tmp_path / "sim.db", tmp_path / "artifacts"
    load_simulation(SimConfig(days=14, seed=1), db_path=db)
    report = run(db_path=db, artifacts_dir=art, n_boot=200)
    assert report["data"]["data_source"] == "simulated" and report["incidents_with_bus_data"] >= 3
    assert json.loads((art / "event_study.json").read_text(encoding="utf-8"))["starts"] == report["starts"]
    curves = pd.read_csv(art / "event_study_curves.csv")
    assert set(curves["group"]) == {"linked_routes", "placebo"} and len(curves) == 2 * len(STEPS)
    assert (art / "event_study.png").stat().st_size > 10_000
