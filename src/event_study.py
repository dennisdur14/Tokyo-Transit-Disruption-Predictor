"""Event study: do buses near a rail line run later after a major disruption starts on it?

    python -m src.event_study        # uses the loaded database; report and chart in artifacts/

The forecasting models (src/train.py) ask whether rail bulletins *predict* bus delays. This asks
the more basic question: when trains stop or 振替輸送 is announced, do the linked bus routes
actually get later, and when?

1. Event starts: the first snapshot showing a major disruption (trains stopped or 振替輸送) on a
   rail line after at least an hour without one, between 06:00 and 21:00 JST. The line must have
   been seen running normally in the 30 minutes before, so the start is known to within one
   snapshot. Starts within 30 minutes of each other count as one incident: lines that share
   track, such as the Fukutoshin and Yurakucho lines, report the same incident twice.
2. Every bus route linked to the line is followed from 2 hours before to 3 hours after. Its delay
   is compared with its usual delay (median for the same 15-minute slot on the same kind of day),
   then with its own 2 hours before the start: 0 means "as late as before".
3. Placebo: the same routes at the same clock times one week earlier and later, keeping only
   windows with no major disruption on their lines. This shows what an ordinary day looks like.
4. 95% ranges come from resampling whole incidents (bootstrap): routes hit by the same incident
   move together, so they are not independent observations.
"""
from __future__ import annotations

import argparse
import json
import logging
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import charts
from src.config import ARTIFACTS_DIR, BUCKET_SECONDS, get_connection
from src.ingest import read_metadata
from src.simulate import JST
from src.train import data_label

log = logging.getLogger(__name__)

K_BEFORE, K_AFTER = 8, 12  # 15-minute steps: 2 hours before and 3 hours after the start
STEPS = list(range(-K_BEFORE, K_AFTER + 1))
BEFORE = list(range(-K_BEFORE, 0))
AFTER = list(range(1, 7))  # 15-90 minutes after the start
LEAD_UP_EARLY, LEAD_UP_LATE = list(range(-8, -4)), [-2, -1, 0]  # 2 h-75 min before vs. the last 30 min
QUIET_BEFORE_SEC = 3600  # a new event needs an hour without a major disruption on that line
SEEN_NORMAL_WITHIN_SEC = 1800  # ...and the line seen running normally just before it
SAME_INCIDENT_SEC = 1800  # starts this close together are one incident
SERVICE_HOURS = (6, 21)  # JST: buses run before and after the start
PLACEBO_SHIFT_DAYS = (-7, 7)
MIN_INCIDENTS = 3
N_BOOT = 2000


def is_major(rail: pd.DataFrame) -> pd.Series:
    """Trains stopped or 振替輸送 announced (the parser's reading, or a 'suspended' header)."""
    return (rail["is_suspended"] == 1) | (rail["has_furikae_yuso"] == 1) | (rail["status_category"] == "suspended")


def find_onsets(rail: pd.DataFrame) -> pd.DataFrame:
    """Starts of major disruptions on every line, from rail_alerts rows (one per line per snapshot).

    Columns: line_id, t0 (epoch of the first snapshot showing it), minutes (until the first
    snapshot without it; NaN if still going), furikae (announced at any point), cause, origin_epoch
    (when the operator says the incident began, if it says), start_jst."""
    rail = rail.sort_values(["line_id", "observed_epoch"]).reset_index(drop=True)
    major = is_major(rail).to_numpy()
    t = rail["observed_epoch"].to_numpy()
    furikae = (rail["has_furikae_yuso"] == 1).to_numpy()
    cause = rail["parsed_cause"].to_numpy()
    origin = pd.to_numeric(rail["origin_epoch"], errors="coerce").to_numpy(dtype=float)
    out = []
    for line_id, pos in rail.groupby("line_id", sort=False).indices.items():
        last_major = None
        for n, i in enumerate(pos):
            if not major[i]:
                continue
            new = last_major is None or t[i] - last_major > QUIET_BEFORE_SEC
            last_major = t[i]
            if not new or n == 0:
                continue
            prev = pos[n - 1]
            if major[prev] or t[i] - t[prev] > SEEN_NORMAL_WITHIN_SEC or t[i] - t[pos[0]] < QUIET_BEFORE_SEC:
                continue  # start time unknown: a gap in collection, or collection had only just begun
            rest = pos[n:]
            ended = [j for j in rest if not major[j]]
            end = ended[0] if ended else None
            during = [j for j in rest if end is None or t[j] < t[end]]
            first_hour = [j for j in during if t[j] <= t[i] + 3600]
            origins = [origin[j] for j in first_hour if not np.isnan(origin[j])]
            causes = [cause[j] for j in first_hour if cause[j] not in ("none", "unspecified")]
            out.append({
                "line_id": line_id,
                "t0": int(t[i]),
                "minutes": (t[end] - t[i]) / 60 if end is not None else np.nan,
                "furikae": bool(furikae[during].any()),
                "cause": causes[0] if causes else cause[i],
                "origin_epoch": origins[0] if origins else np.nan,
            })
    cols = ["line_id", "t0", "minutes", "furikae", "cause", "origin_epoch"]
    onsets = pd.DataFrame(out, columns=cols).sort_values("t0", ignore_index=True)
    onsets["start_jst"] = pd.to_datetime(onsets["t0"], unit="s", utc=True).dt.tz_convert(JST)
    return onsets


def study_events(onsets: pd.DataFrame, linked_lines: set[str]) -> pd.DataFrame:
    """Onsets on linked lines during bus service hours, numbered, and grouped into incidents."""
    hour = onsets["start_jst"].dt.hour
    ev = onsets[onsets["line_id"].isin(linked_lines) & (hour >= SERVICE_HOURS[0]) & (hour < SERVICE_HOURS[1])]
    ev = ev.sort_values("t0", ignore_index=True)
    ev["event_id"] = np.arange(len(ev))
    ev["incident"] = (ev["t0"].diff().fillna(np.inf) > SAME_INCIDENT_SEC).cumsum() - 1
    return ev


def excess_delay(bus: pd.DataFrame) -> pd.DataFrame:
    """Each route's delay minus its usual delay: the median for the same route, 15-minute slot of
    the day and kind of day (weekday or weekend)."""
    local = pd.to_datetime(bus["bucket_15m_epoch"], unit="s", utc=True).dt.tz_convert(JST)
    keys = [bus["route_id"], local.dt.hour * 4 + local.dt.minute // 15, local.dt.day_of_week >= 5]
    usual = bus.groupby(keys)["mean_delay_sec"].transform("median")
    return bus[["route_id", "bucket_15m_epoch"]].assign(excess=bus["mean_delay_sec"] - usual)


def route_pairs(events: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    """One (incident, bus route) pair per route linked to a disrupted line. A route linked to several
    lines in one incident counts once: from the earliest start, as 'parallel' if any link is."""
    p = events.merge(links, on="line_id").sort_values("t0")
    p = p.groupby(["incident", "route_id"], as_index=False).agg(
        event_id=("event_id", "first"), line_id=("line_id", "first"), t0=("t0", "first"),
        relation=("relation", lambda r: "parallel" if (r == "parallel").any() else r.iloc[0]))
    p["b0"] = p["t0"] - p["t0"] % BUCKET_SECONDS
    p["pair_id"] = np.arange(len(p))
    return p[["pair_id", "incident", "event_id", "line_id", "route_id", "relation", "b0"]]


def placebo_pairs(pairs: pd.DataFrame, rail: pd.DataFrame, links: pd.DataFrame,
                  shift_days: tuple[int, ...] = PLACEBO_SHIFT_DAYS) -> pd.DataFrame:
    """The same (route, start time) pairs moved by whole weeks, keeping only windows with no major
    disruption on any rail line linked to the route."""
    major = rail[is_major(rail)]
    major_times = {line: np.sort(g["observed_epoch"].to_numpy()) for line, g in major.groupby("line_id")}
    lines_of = links.groupby("route_id")["line_id"].agg(list).to_dict()

    def quiet(route: str, b0: int) -> bool:
        lo = b0 - BUCKET_SECONDS * K_BEFORE - QUIET_BEFORE_SEC
        hi = b0 + BUCKET_SECONDS * (K_AFTER + 1)
        for line in lines_of.get(route, []):
            ts = major_times.get(line)
            if ts is not None and np.searchsorted(ts, lo) < np.searchsorted(ts, hi, side="right"):
                return False
        return True

    shifted = []
    for days in shift_days:
        s = pairs.assign(b0=pairs["b0"] + days * 86400, shift_days=days)
        shifted.append(s[[quiet(r, b) for r, b in zip(s["route_id"], s["b0"])]])
    out = pd.concat(shifted, ignore_index=True)
    out["pair_id"] = np.arange(len(out))
    return out


def collect_paths(pairs: pd.DataFrame, excess: pd.DataFrame) -> pd.DataFrame:
    """One row per pair and 15-minute step that has bus data: the excess delay, and `change`, the
    excess minus the pair's own average over the 2 hours before. Pairs with nothing before drop out."""
    grid = pairs.merge(pd.DataFrame({"k": STEPS}), how="cross")
    grid["bucket_15m_epoch"] = grid["b0"] + BUCKET_SECONDS * grid["k"]
    df = grid.merge(excess, on=["route_id", "bucket_15m_epoch"])
    before = df[df["k"] < 0].groupby("pair_id")["excess"].mean().rename("before")
    df = df.join(before, on="pair_id").dropna(subset=["before"])
    df["change"] = df["excess"] - df["before"]
    return df.drop(columns="before").reset_index(drop=True)


def _bootstrap(sums: np.ndarray, counts: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Means over resampled incidents. sums/counts have one row per incident; returns (n_boot, columns)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    with np.errstate(invalid="ignore", divide="ignore"):
        return sums[idx].sum(axis=1) / counts[idx].sum(axis=1)


def _range95(boot: np.ndarray):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a step with no data in some resamples
        return np.nanpercentile(boot, [2.5, 97.5], axis=0)


def curve(paths: pd.DataFrame, n_boot: int = N_BOOT, seed: int = 0) -> pd.DataFrame:
    """Average change at each step from the start, with a 95% range from resampling incidents."""
    g = paths.groupby(["incident", "k"])["change"].agg(["sum", "count"])
    sums = g["sum"].unstack("k").reindex(columns=STEPS).fillna(0.0)
    counts = g["count"].unstack("k").reindex(columns=STEPS).fillna(0.0)
    n = counts.sum()
    lo, hi = _range95(_bootstrap(sums.to_numpy(), counts.to_numpy(), n_boot, seed))
    return pd.DataFrame({"minutes": np.array(STEPS) * BUCKET_SECONDS // 60,
                         "mean": (sums.sum() / n.where(n > 0)).to_numpy(), "low": lo, "high": hi,
                         "pairs": n.to_numpy().astype(int)})


def _r(x) -> float | None:
    return round(float(x), 1) if x is not None and np.isfinite(x) else None


def window_change(paths: pd.DataFrame, late: list[int], early: list[int], n_boot: int = N_BOOT,
                  seed: int = 1) -> dict[str, Any] | None:
    """Average over pairs of (mean excess in the `late` steps - mean excess in the `early` steps)."""
    per_pair = (paths[paths["k"].isin(late)].groupby(["incident", "pair_id"])["excess"].mean()
                - paths[paths["k"].isin(early)].groupby(["incident", "pair_id"])["excess"].mean()).dropna()
    if per_pair.empty:
        return None
    per_incident = per_pair.groupby(level="incident").agg(["sum", "count"])
    lo, hi = _range95(_bootstrap(per_incident[["sum"]].to_numpy(), per_incident[["count"]].to_numpy(),
                                 n_boot, seed)[:, 0])
    without_one = [per_pair.drop(i, level="incident").mean() for i in per_incident.index]
    return {"change_sec": _r(per_pair.mean()), "low_sec": _r(lo), "high_sec": _r(hi),
            "pairs": int(len(per_pair)), "incidents": int(len(per_incident)),
            "leaving_one_incident_out_sec": [_r(min(without_one)), _r(max(without_one))]
            if len(without_one) > 1 else None}


def reporting_lag(onsets: pd.DataFrame) -> dict[str, Any]:
    """Minutes from when the operator says an incident began to our first snapshot showing it."""
    lag = ((onsets["t0"] - onsets["origin_epoch"]) / 60).dropna()
    lag = lag[(lag >= -15) & (lag <= 360)]  # anything else refers to a different incident
    if lag.empty:
        return {"incidents": 0}
    return {"incidents": int(len(lag)), "median_min": _r(lag.median()),
            "quartiles_min": [_r(lag.quantile(0.25)), _r(lag.quantile(0.75))]}


def load(db_path: str | Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    conn = get_connection(db_path)
    try:
        rail = pd.read_sql_query("SELECT line_id, observed_epoch, origin_epoch, status_category, is_suspended, "
                                 "has_furikae_yuso, parsed_cause FROM rail_alerts", conn)
        links = pd.read_sql_query("SELECT route_id, line_id, relation FROM route_rail_links", conn)
        bus = pd.read_sql_query("SELECT route_id, bucket_15m_epoch, mean_delay_sec FROM bus_telemetry", conn)
    finally:
        conn.close()
    return rail, links, bus


def analyse(rail: pd.DataFrame, links: pd.DataFrame, bus: pd.DataFrame, n_boot: int = N_BOOT
            ) -> tuple[dict[str, Any], pd.DataFrame]:
    """The whole study on loaded tables. Returns (report, curves)."""
    onsets = find_onsets(rail)
    events = study_events(onsets, set(links["line_id"]))
    excess = excess_delay(bus)
    pairs = route_pairs(events, links)
    paths = collect_paths(pairs, excess)
    placebo = collect_paths(placebo_pairs(pairs, rail, links), excess)
    n_incidents = paths["incident"].nunique()
    if n_incidents < MIN_INCIDENTS or placebo.empty:
        raise SystemExit(f"Only {n_incidents} disruption incidents with bus data so far (need {MIN_INCIDENTS}+). "
                         "Keep collecting, then retry.")
    by_relation = {rel: window_change(g, AFTER, BEFORE, n_boot) for rel, g in paths.groupby("relation")
                   if g["incident"].nunique() >= MIN_INCIDENTS}
    used = events[events["incident"].isin(paths["incident"].unique())]
    report = {
        "starts": int(len(events)),
        "lines": int(events["line_id"].nunique()),
        "incidents": int(events["incident"].nunique()),
        "incidents_with_bus_data": int(n_incidents),
        "share_with_furikae": _r(100 * events["furikae"].mean()),
        "pairs": int(paths["pair_id"].nunique()),
        "placebo_pairs": int(placebo["pair_id"].nunique()),
        "after_start": {"linked_routes": window_change(paths, AFTER, BEFORE, n_boot),
                        "placebo": window_change(placebo, AFTER, BEFORE, n_boot),
                        "by_relation": by_relation},
        "lead_up": {"linked_routes": window_change(paths, LEAD_UP_LATE, LEAD_UP_EARLY, n_boot),
                    "placebo": window_change(placebo, LEAD_UP_LATE, LEAD_UP_EARLY, n_boot)},
        "reporting_lag": reporting_lag(onsets),
        "events": [{"start_jst": e.start_jst.strftime("%Y-%m-%d %H:%M"), "line": e.line_id.split(":")[-1],
                    "incident": int(e.incident), "minutes": _r(e.minutes), "furikae": bool(e.furikae),
                    "cause": e.cause} for e in used.itertuples()],
    }
    curves = pd.concat({"linked_routes": curve(paths, n_boot), "placebo": curve(placebo, n_boot)},
                       names=["group"]).reset_index(level="group")
    return report, curves.reset_index(drop=True)


def run(db_path: str | Path | None = None, artifacts_dir: Path = ARTIFACTS_DIR, n_boot: int = N_BOOT
        ) -> dict[str, Any]:
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    report, curves = analyse(*load(db_path), n_boot=n_boot)
    report = {
        "data": read_metadata(db_path),
        "method": {
            "event": "first snapshot with trains stopped or 振替輸送 after an hour without, 06:00-21:00 JST, "
                     "line seen running normally within the 30 minutes before",
            "same_incident_if_within_min": SAME_INCIDENT_SEC // 60,
            "window_min": [STEPS[0] * 15, STEPS[-1] * 15],
            "after_window_min": [AFTER[0] * 15, AFTER[-1] * 15],
            "usual_delay": "median for the same route, 15-minute slot and kind of day (weekday/weekend)",
            "placebo": f"same routes and clock times shifted by {PLACEBO_SHIFT_DAYS} days, no major disruption",
            "range": f"95% bootstrap range over incidents ({n_boot} resamples)",
        },
        **report,
    }
    (artifacts_dir / "event_study.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    curves.round(2).to_csv(artifacts_dir / "event_study_curves.csv", index=False)
    plot(curves, report, artifacts_dir / "event_study.png")
    return report


def plot(curves: pd.DataFrame, report: dict[str, Any], path: Path) -> None:
    fig, (ax,) = charts.figure(width=8.0, height=3.8)
    ax.xaxis.grid(False)
    ax.yaxis.grid(True, color=charts.GRID, linewidth=0.8)
    ax.axhline(0, color=charts.TEXT_SECONDARY, linewidth=0.6)
    ax.axvline(0, color=charts.MUTED, linewidth=0.8, linestyle=(0, (2, 2)))
    ax.text(1, 1.0, " disruption starts", transform=ax.get_xaxis_transform(), fontsize=7.5,
            color=charts.TEXT_SECONDARY, va="top")
    fig.subplots_adjust(top=0.72, right=0.97)
    series = [  # placebo first, so the real line is drawn on top
        ("placebo", "Same routes and times, a week earlier or later (no disruption)", charts.MUTED, (0, (3, 2)), 1.6),
        ("linked_routes", "Bus routes linked to the disrupted line", charts.SERIES[0], "-", 2.2),
    ]
    for group, label, color, style, width in series:
        c = curves[curves["group"] == group]
        ax.fill_between(c["minutes"], c["low"], c["high"], color=color, alpha=0.13, linewidth=0)
        ax.plot(c["minutes"], c["mean"], color=color, linewidth=width, linestyle=style, solid_capstyle="round",
                label=label)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2, fontsize=7.5,
              frameon=False, labelcolor=charts.TEXT, borderaxespad=0, handlelength=1.5)
    ax.set_xticks(range(STEPS[0] * 15, STEPS[-1] * 15 + 1, 30))
    ax.set_xlabel("Minutes from the start of the rail disruption", fontsize=8, color=charts.TEXT_SECONDARY)
    ax.set_ylabel("Change in bus delay (seconds)", fontsize=8, color=charts.TEXT_SECONDARY)
    charts.titles(fig, "Bus delays around major rail disruptions (trains stopped or furikae)",
                  f"{data_label(report['data'])}; {report['incidents_with_bus_data']} incidents. "
                  "0 = as late as in the 2 hours before. Bands = 95% range.")
    charts.save(fig, path)


def _summary(report: dict[str, Any]) -> str:
    def line(name: str, w: dict[str, Any] | None) -> str:
        if not w:
            return f"  {name}: no data"
        return (f"  {name}: {w['change_sec']:+.0f} s (95% range {w['low_sec']:+.0f} to {w['high_sec']:+.0f}), "
                f"{w['pairs']} pairs, {w['incidents']} incidents")
    out = [f"{report['starts']} disruption starts on {report['lines']} lines = {report['incidents']} incidents "
           f"({report['incidents_with_bus_data']} with bus data); {report['share_with_furikae']}% with 振替輸送",
           "Change 15-90 min after the start, vs. the 2 hours before:",
           line("linked routes", report["after_start"]["linked_routes"]),
           *[line(rel, w) for rel, w in report["after_start"]["by_relation"].items()],
           line("placebo", report["after_start"]["placebo"]),
           "Change over the lead-up (last 30 min before the start vs. 2 h-75 min before):",
           line("linked routes", report["lead_up"]["linked_routes"]),
           line("placebo", report["lead_up"]["placebo"]),
           f"Reporting lag (incident start to first snapshot showing it): {report['reporting_lag']}"]
    return "\n".join(out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", default=None, help="SQLite file (default: data/tokyo_transit.db or TRANSIT_DB_PATH)")
    parser.add_argument("--out", default=str(ARTIFACTS_DIR), help="folder for the report and chart")
    args = parser.parse_args()
    print(_summary(run(args.db, Path(args.out))))
