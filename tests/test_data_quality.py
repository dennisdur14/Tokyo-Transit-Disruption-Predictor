"""The rule that removes route-days whose delays come from broken trip labels."""
from __future__ import annotations

import pandas as pd

from src.ingest import drop_implausible_route_days

DAY1 = pd.Timestamp("2026-11-24 10:00", tz="Asia/Tokyo")


def _day(route, start, delay_sec, n=40):
    """n consecutive 15-minute buckets from `start` with the same mean delay."""
    epochs = [int((start + pd.Timedelta(minutes=15 * i)).timestamp()) for i in range(n)]
    return pd.DataFrame({"route_id": route, "bucket_15m_epoch": epochs, "n_vehicles": 5,
                         "mean_delay_sec": delay_sec, "p90_delay_sec": delay_sec + 60})


def test_whole_day_of_implausible_delay_is_removed_and_reported():
    bus = pd.concat([
        _day("Broken", DAY1, 25 * 60),  # like 都02 since 24 Nov: ~25 min late all day
        _day("Broken", DAY1 + pd.Timedelta(days=1), 3 * 60),  # next day fine
        _day("Fine", DAY1, 3 * 60),
    ], ignore_index=True)
    kept, excluded = drop_implausible_route_days(bus)
    assert excluded[["route_id", "day"]].values.tolist() == [["Broken", "2026-11-24"]]
    assert excluded["median_min"].tolist() == [25.0]
    assert len(kept) == len(bus) - 40
    assert set(kept.loc[kept["route_id"] == "Broken", "mean_delay_sec"]) == {180}


def test_short_spike_is_kept():
    """A one-hour spillover is exactly what the study looks for -- it must not be removed."""
    normal = _day("R", DAY1, 3 * 60)
    normal.loc[8:11, "mean_delay_sec"] = 30 * 60  # one hour very late
    kept, excluded = drop_implausible_route_days(normal)
    assert excluded.empty and len(kept) == len(normal)


def test_days_with_too_little_daytime_data_are_not_judged():
    kept, excluded = drop_implausible_route_days(_day("R", DAY1, 25 * 60, n=4))
    assert excluded.empty and len(kept) == 4
