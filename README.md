# Tokyo rail-to-bus spillover

**Question:** when a Tokyo rail line is disrupted, do nearby Toei buses actually run later, and do
the rail operators' Japanese service bulletins help forecast by how much?

When a line stops, operators often announce **振替輸送** (*furikae yusō*): passengers may use their
tickets on other lines and on buses. Stranded riders pile onto parallel bus routes, boarding takes
longer, and delays build. This project collects real-time Tokyo data to test whether that spillover
is measurable, and builds a forecasting pipeline that reads the bulletins.

## Status (18 Dec 2026)

| Part | Status |
|---|---|
| Live collector: every Toei bus with a delay estimate, 20 rail lines' bulletins, weather | ✅ Working; every 15 minutes since 24 Nov (99%+ of runs) |
| Automatic links between all ~130 bus routes and the rail lines they meet | ✅ Working; reproduces all 24 hand-made links |
| Pipeline: SQLite → SQL features → forecasting models → dashboard | ✅ Working and tested |
| Event study: bus delays before and after each major rail disruption | ✅ Working and tested |
| Validation on synthetic data with a planted effect and a placebo | ✅ Done for the forecasts and the event study |
| Parser accuracy on hand-labelled **real** bulletins | ⏳ Labelling in progress |
| Results on **real** data | ⏳ First month done, see [below](#real-data-the-first-month): the bulletins don't improve forecasts, and nearby buses don't get clearly later after a disruption starts. Collecting until early January for the final analysis |

**Real-data results are preliminary:** one month and 17 disruption incidents. The synthetic results
only show that the pipeline behaves correctly.

## How it works

```mermaid
flowchart LR
    subgraph live["Every 15 minutes, GitHub Actions"]
        BUS["Toei bus positions<br/>GTFS-Realtime"] --> COL["src/collect.py<br/>delay of each bus vs. timetable"]
        TT["Toei timetable<br/>GTFS, daily"] --> COL
        RAIL["ODPT rail bulletins<br/>Japanese text"] --> COL
        WX["Open-Meteo weather"] --> COL
        COL --> SNAP[("data branch<br/>gzipped JSON snapshots")]
    end
    SIM["src/simulate.py<br/>synthetic world with a planted<br/>or placebo rail effect"] --> LOAD
    SNAP --> LOAD["src/ingest.py<br/>bulletins read by src/nlp_parser.py"]
    NET["src/network.py<br/>routes linked to rail lines<br/>by stop and station names"] --> LOAD
    LOAD --> DB[("SQLite")]
    DB --> FEAT["sql/features.sql<br/>one row per route per 15 min"]
    FEAT --> TRAIN["src/train.py<br/>models A-F, rolling-origin test"]
    FEAT --> CHECK["src/sanity_check.py<br/>planted vs. placebo"]
    DB --> EVENT["src/event_study.py<br/>delays around each disruption<br/>vs. ordinary weeks"]
    TRAIN --> APP["app.py<br/>Streamlit dashboard"]
```

- **Bus delays from positions.** Toei publishes where each bus is and which stop it is heading to,
  not how late it is. `src/collect.py` matches each bus to its trip in Toei's timetable and measures
  the delay against the midpoint of the scheduled times of the stop it just left and the stop it is
  approaching (accurate to roughly ±1 minute).
- **Reading the bulletins.** `src/nlp_parser.py` is a transparent rule-based reader for Japanese
  bulletins: is the line disrupted, suspended, resuming, is 振替輸送 in effect, and why. It handles
  past-tense notices (「見合わせていましたが、…再開しました」), negations (「振替輸送は実施しておりません」) and
  full-width digits, all of which appear in real ODPT text.
- **Linking routes to rail lines automatically.** Many Toei stops are named after the station they
  serve (春日駅前 = "in front of Kasuga Station"). `src/network.py` links a bus route to a rail line
  when one of its stops has the same name as one of the line's stations *and* lies within 600 m of
  it; two or more shared stations count as running parallel. This links 133 of Toei's routes to 18
  rail lines and reproduces every link that was first worked out by hand for 8 routes.
- **Catching broken data.** Toei's live feed sometimes tags a route's buses with the wrong trips,
  which makes them look 20-30 minutes late all day (都02 has done this every day since 24 Nov 2026).
  Any route-day whose typical 10:00-20:00 delay is 15+ minutes is excluded and logged; a genuine
  disruption spills over for an hour or two, not a whole day.
- **Features in SQL.** `sql/features.sql` builds one row per bus route per 15 minutes with CTEs and
  window functions: a time-based rolling hour (`RANGE`, not `ROWS`), lags and the 30-minute-ahead
  target that check timestamps so gaps can't shift them, the route's linked rail lines' bulletins
  from the past hour, and the most severe recent cause via `ROW_NUMBER()`.
- **Models.** Six forecasts of the delay 30 minutes ahead, each adding one information source:
  A persistence (no model), B time of day + route, C + recent bus delays & weather, D + rail status
  header, E + bulletin text read by the parser, F + TF-IDF text embeddings. Gradient-boosted trees
  (XGBoost) predict the *change* from the current delay. Results are reported for all rows, for rows
  during any rail disruption, and separately for **major** disruptions (trains stopped or 振替輸送),
  the events that should actually push riders onto buses.
- **Event study.** `src/event_study.py` lines up every start of a major disruption and follows each
  linked bus route from 2 hours before to 3 hours after, measured against the route's own delay in
  the 2 hours before. The same routes at the same times a week earlier and later show what an
  ordinary day looks like, and 95% ranges come from resampling whole incidents.

Design choices and their reasons are in [docs/DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md).

## Validation on synthetic data

`src/simulate.py` generates rail incidents, Japanese bulletins about them, and bus delays. How much
an incident delays buses depends on hidden attributes (its phase, 振替輸送, a random size), never on
the bulletin text or the parser, so the pipeline has to recover the effect by reading the text.
Every seed is simulated twice: with the effect **planted**, and as a **placebo** with it switched off
(same weather, incidents, bulletins and bus noise).

![Planted vs. placebo](docs/figures/sanity_check.png)

Across 5 seeds, in rail-disruption windows, compared with model C (no rail information):

- **Placebo:** every model stays within ±2.4% in every seed. Rail features don't "help" when there
  is nothing to find, so no future information is leaking into the features.
- **Planted:** reading the bulletin text (E) cuts forecast error by 18.3% on average. It helps in 4 of
  5 seeds (+11% to +33%) and makes no difference in the fifth (−0.4%), whose first two weeks contained
  only three suspensions to learn from: a preview of what a few weeks of real data may look like.
- The TF-IDF embeddings (F) add nothing beyond the rule-based parser (E).

One run with the default seed (`python -m src.train`):

![Model comparison, seed 42](docs/figures/ablation_comparison.png)

| Model (seed 42, 4 rolling test blocks) | RMSE, all rows | any rail disruption | major disruption |
|---|---:|---:|---:|
| A. Persistence: delay in 30 min = delay now | 52.0 s | 135.9 s | 209.6 s |
| B. Time of day + route | 53.9 s | 135.3 s | 207.1 s |
| C. + recent bus delays & weather | 44.9 s | 119.6 s | 187.2 s |
| D. + rail status header (no text) | 43.3 s | 111.0 s | 174.2 s |
| E. + bulletin text, parsed by rules | 39.5 s | 79.3 s | 114.7 s |
| F. + bulletin text, TF-IDF embeddings | 39.1 s | 77.0 s | 109.0 s |

Seed 42 happens to be one of the favourable seeds; use the 5-seed numbers above as the summary.

The event study gets the same check. In 6 simulations (3 seeds, 14 and 28 days) it finds the planted
effect every time: buses run 129-361 s later after a disruption starts, with every 95% range above
zero, and parallel routes more than crossing ones. In the placebo worlds it stays near zero (−16 to
+4 s). So an effect of the planted size would not be missed on real data.

## Real data: first checks

In the first snapshots (18 Nov 2026, about 10:15-10:40 JST), every bus in Toei's live feed (593 in one
snapshot) matched the published timetable by trip, route and stop, and the median estimated delay was
about 2.5 minutes. Toei's keyless rail feed covers its six lines; its normal-service message is
「現在、１５分以上の遅延はありません。」("no delays of 15 minutes or more"), which a naive keyword
parser misreads as a delay. With an ODPT key (24 Nov 2026) the rail feed adds Tokyo Metro's lines and
a few smaller operators, but no JR East or Tokyu lines, so the project links bus routes only to Toei
and Tokyo Metro lines (plus the Rinkai Line, and the Tsukuba Express, which ODPT added on 5 Dec).

After the first week of 15-minute collection (24 Nov-1 Dec 2026):

- 99%+ of the 15-minute runs arrived and succeeded; about 96 snapshots a day.
- On the rail lines linked to the original 8 routes there was only **one major disruption** in a
  week. Linking all routes automatically turns that into hundreds of bus-route rows during major
  disruptions (632 by 1 Dec), which is why the analysis now covers the whole network.
- Most rail alerts are minor (「一部列車遅延」, some trains delayed). So far the operators always sent
  a status header with them, so any extra value from reading the free text will have to come from
  details such as 振替輸送, suspensions and causes.
- 都02's delays became implausible from 24 Nov (about 25 minutes late every day) while Toei's
  timetable for it stayed identical and a route sharing its streets was unaffected, so its trip
  labels in the live feed are broken. The rule above excludes those route-days.

These are checks that the data supports the plan, not results.

## Real data: the first month

Collected 18 Nov-19 Dec 2026: 2,444 snapshots, 130 linked bus routes with enough data. This is
preliminary; everything will be rerun on the full data in January.

**Do the bulletins improve 30-minute forecasts?** No. Learning from recent bus delays and weather (C)
cuts the error of persistence by 15%. Adding the rail status header, the parsed bulletin text or the
text embeddings changes the error by less than 1% overall, in each of the 4 test blocks, and during
major disruptions. On the 8 hand-checked routes alone it doesn't help either: during their major
disruptions the text models are 2-3% worse.

| Model (4 rolling test blocks, 6-19 Dec, 68,096 rows) | RMSE, all rows | any rail disruption | major disruption |
|---|---:|---:|---:|
| A. Persistence: delay in 30 min = delay now | 121.6 s | 122.1 s | 118.7 s |
| B. Time of day + route | 118.4 s | 119.4 s | 115.7 s |
| C. + recent bus delays & weather | 104.0 s | 104.6 s | 100.6 s |
| D. + rail status header (no text) | 103.8 s | 104.4 s | 100.6 s |
| E. + bulletin text, parsed by rules | 103.9 s | 104.6 s | 101.4 s |
| F. + bulletin text, TF-IDF embeddings | 103.9 s | 104.7 s | 101.4 s |

**Do nearby buses run later when a disruption starts?** The event study (`python -m src.event_study`):

![Bus delays around major rail disruptions](docs/figures/event_study.png)

- 24 starts of a major disruption on 10 lines, which are 17 separate incidents: lines that share
  track, such as the Fukutoshin and Yurakucho lines, report one incident twice. Every one came with
  振替輸送. With their linked bus routes, that makes 613 incident-route pairs.
- **No clear rise after the start.** In the 15-90 minutes after it, linked routes ran 4 s later than
  in the 2 hours before (95% range −7 to +16 s). On ordinary days at the same times the change was
  +2 s. An average rise of more than about 20 s would probably have shown up. Routes that run
  alongside the line (+1 s) reacted no more than routes that only cross it (+5 s).
- **A small rise before the start.** Delays crept up by 12 s over the lead-up (95% range +2 to +21 s;
  +11 to +16 s when any one incident is left out), while ordinary days stayed flat (−1 s). Part of
  this is reporting delay: in the 5 incidents whose bulletin says when it began, the first snapshot
  showing it came a median of 7 minutes later. But the rise starts earlier than that, which points to
  something that delays trains and buses at the same time, such as weather or crowding, or to chance.
- **Together:** by the time a disruption appears in the bulletins, any extra bus delay is already
  visible in the recent bus delays that the models use, so the bulletins have nothing to add.

Caveats: 17 incidents is few. Every major disruption came with 振替輸送, so its effect can't be told
apart from the suspension's. The bulletins in the feed never name the alternatives riders should
take. Links come from stop and station names, not from rider counts.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.ingest simulate    # 28 days of synthetic data (fixed seed: same numbers every run)
python -m src.train              # models A-F with rolling-origin evaluation; charts in artifacts/
python -m src.sanity_check       # planted vs. placebo over 5 seeds (about a minute)
python -m src.event_study        # bus delays around each major rail disruption; chart in artifacts/
pytest                           # test suite
streamlit run app.py             # dashboard
```

## Collecting real data

The workflow in `.github/workflows/collect.yml` runs `src/collect.py` every 15 minutes and commits each
snapshot to a `data` branch, which it creates on the first run. It needs no secrets for Toei data. To
also collect Tokyo Metro's lines, add a free key from [developer.odpt.org](https://developer.odpt.org/)
as a repository secret named `ODPT_API_KEY`.

GitHub's built-in scheduler is unreliable for frequent jobs: on this repository it ran the 15-minute
schedule only about 3-4 times a day. For a steady 15-minute rhythm, have an outside scheduler (for
example cron-job.org) call the workflow's `workflow_dispatch` endpoint, authenticated with a
fine-grained token that has only the Actions permission on this repository.

Rail station lists (used to link routes to lines) are saved in `data/reference/`. To refresh them,
start the workflow by hand with **refresh_stations** ticked; Tokyo Metro's list needs the ODPT key,
which only exists as the repository secret. Then copy `reference/rail_stations.csv` from the `data`
branch into `data/reference/`. `python -m src.network links` shows the resulting links.

To analyse what has been collected so far:

```bash
git clone --branch data --single-branch https://github.com/<you>/<repo>.git ../tokyo-transit-data
python -m src.ingest snapshots --raw-dir ../tokyo-transit-data/raw
python -m src.train
python -m src.event_study
```

To measure the parser on real bulletins, run `python -m src.parser_eval export`, fill in the `label_*`
columns of `data/labels/bulletins.csv`, then run `python -m src.parser_eval score`.

## Database

```mermaid
erDiagram
    RAIL_LINES ||--o{ ROUTE_RAIL_LINKS : "may affect"
    BUS_ROUTES ||--o{ ROUTE_RAIL_LINKS : "is exposed to"
    RAIL_LINES ||--o{ RAIL_ALERTS : "status over time"
    BUS_ROUTES ||--o{ BUS_TELEMETRY : "delay per 15 min"

    RAIL_LINES {
        text line_id PK "ODPT railway ID"
        text operator
        text name_en
        text name_ja
        int needs_key
    }
    BUS_ROUTES {
        text route_id PK
        text route_code "e.g. 都01"
        text gtfs_short_name
        text name_en
        real lat
        real lon
        int hand_checked "1 for the original 8"
    }
    ROUTE_RAIL_LINKS {
        text route_id FK
        text line_id FK
        text relation "parallel, crosses, ..."
        int n_shared_stations
        text source "hand or auto"
    }
    RAIL_ALERTS {
        text alert_id PK
        int observed_epoch
        text line_id FK
        text status_ja
        text text_ja
        int origin_epoch "when it began, if stated"
        text status_category
        int is_disrupted
        int is_suspended
        int has_furikae_yuso
        real severity_score
    }
    BUS_TELEMETRY {
        text route_id FK
        int bucket_15m_epoch
        int n_vehicles
        real mean_delay_sec
        real p90_delay_sec
    }
    WEATHER_HOURLY {
        int hour_epoch PK
        real temp_c
        real precip_mm
        real wind_speed_ms
    }
```

`metadata` records whether the data is simulated or collected; the charts and dashboard label
themselves from it.

## Limitations

- Real-data results cover one month and 17 incidents so far; the synthetic results depend on assumed
  incident rates and effect sizes.
- Major rail disruptions are rare on any one group of lines (about one a week), so the real-data
  answer depends on collecting for several weeks across all linked lines.
- Every major disruption so far came with 振替輸送, so the effects of a suspension and of 振替輸送
  can't be separated, and the bulletins never say which alternatives riders should take.
- Bus delay is estimated from 15-minute position snapshots (about ±1 minute per bus), not measured at stops.
- Route-to-line links come from stop and station names within 600 m. A stop that isn't named after
  its station is missed, and "near a station" doesn't prove riders transfer there; the real-data
  analysis is what tests the links. (The simulation uses the 24 hand-made links in `src/config.py`.)
- Toei's live feed sometimes attaches buses to the wrong trips. Whole route-days with an implausible
  typical delay are excluded, but shorter labelling glitches could still slip through.
- Without an ODPT key only Toei's six rail lines are collected. ODPT's feed has no JR East or Tokyu
  bulletins even with a key, so JR and private-railway disruptions are not covered. The loader warns
  about any linked line it never sees.
- GitHub can delay or skip scheduled runs, so the collected data has gaps. The SQL handles them, but
  they reduce the usable data.
- The parser is keyword rules. Its accuracy on real bulletins is unknown until the labels are done.

## Data sources

- Public Transportation Open Data Center (ODPT), [odpt.org](https://www.odpt.org/): Toei bus GTFS and
  GTFS-Realtime, and rail train information. Toei data is from the Bureau of Transportation, Tokyo
  Metropolitan Government (東京都交通局). Check each dataset's licence on ODPT before republishing raw data.
- Weather: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0).

## Project layout

```
app.py                     Streamlit dashboard
src/config.py              paths, data-source URLs, the 8 hand-checked routes and their links
src/collect.py             one live snapshot (run by GitHub Actions)
src/network.py             links every bus route to the rail lines it meets
src/simulate.py            synthetic world with a planted or placebo effect
src/ingest.py              simulation or snapshots -> SQLite
src/nlp_parser.py          Japanese bulletin rules + TF-IDF embedder
src/train.py               models A-F, rolling-origin evaluation, charts
src/sanity_check.py        planted vs. placebo over several seeds
src/event_study.py         bus delays around each major rail disruption, with a placebo
src/parser_eval.py         export bulletins for labelling; score the parser
src/charts.py              shared chart style
sql/schema.sql             tables
sql/features.sql           feature engineering (CTEs, window functions)
data/reference/            every Toei route's stops; every rail line's stations
tests/                     parser, simulator, no-lookahead, linking, data-quality, event-study, collector and
                           end-to-end tests
docs/MODEL_CARD.md         model card
docs/DESIGN_DECISIONS.md   why things are done the way they are
```
