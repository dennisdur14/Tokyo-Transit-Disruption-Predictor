# Design decisions

Why the project is built the way it is, in plain language.

## The question

**Why buses, and why 振替輸送?** When a rail line stops, operators often announce 振替輸送: other
lines, including buses, accept that line's tickets. Riders then crowd onto parallel bus routes,
boarding takes longer and buses fall behind schedule. Rail bulletins are published in real time,
so if the spillover is real, the bulletins should help forecast bus delays before they build up.

**Why forecast 30 minutes ahead in 15-minute steps?** Thirty minutes is long enough to act on (add a
bus, warn riders) and short enough that the rail disruption is still relevant. Fifteen minutes
matches how often the collector can reasonably run, and averages out single-bus noise.

## Evaluation

**Why not shuffle the data and use k-fold cross-validation?** Neighbouring 15-minute rows are
nearly copies of each other. Shuffling puts 10:00 in training and 10:15 in testing, so the model
"predicts" by remembering its neighbour and the score is far too good. In real use you only ever
have the past, so the test must also be the future.

**Why several test blocks instead of one train/test cut?** With a few weeks of data, a single test
period holds only a handful of rail incidents, and one unusual incident can decide the whole result.
I hit exactly this: one simulated seed's test period contained an incident four times larger than
anything in training. Rolling origin uses 4 successive test blocks, each forecast by models trained
only on data from before it, and reports results per block.

**Why drop the last 30 minutes before each test block from training?** A row's target is the delay
30 minutes later. Training rows just before the cutoff have targets *inside* the test block, so
keeping them would hand the model part of the answer.

**Why compare against persistence?** "The delay in 30 minutes equals the delay now" is free and hard
to beat. The original version only compared against a model that didn't know the current delay,
which persistence already beats. Any claimed gain has to be measured against something sensible.

**Why six models that each add one thing?** It isolates what each information source is worth. The
key comparisons are C → D (does the rail status header help?) and D → E (does reading the *text* add
anything beyond the header?). If the text adds nothing, the NLP isn't worth it, and that's a valid
finding.

**Why predict the change from now rather than the delay itself?** Tree models can only output values
in the range they saw during training. A rare, huge disruption then gets capped at "a typical bad
day". Predicting the change and adding it to the current delay anchors the forecast on what is
happening now. In the 5-seed synthetic test this more than tripled how much of the planted effect
the models recovered.

## Synthetic data

**Why simulate at all?** To test the pipeline on data where the right answer is known before trusting
it on data where it isn't. A simulation result says the code works; it says nothing about Tokyo.

**Why must the simulator never use the parser?** The first version generated bus delays *from the
parser's own severity score*, then "discovered" that the parser's score predicts bus delays. That is
circular. Now delays come from hidden incident attributes, and the text is written to describe them.
A test swaps in a nonsense parser and checks the bus delays don't change.

**Why a placebo?** If rail features "help" in a world where rail has no effect, information is
leaking from the future somewhere. The placebo world is identical except for the effect, so any
gain there is a red flag. Across 5 seeds the placebo gains stay within ±2.4%.

## Data

**How is a bus's delay measured?** Toei's feed gives each bus's position, its trip and the stop it is
heading to. It does not say how late the bus is. The bus has left the previous stop but not reached the
next one, so its delay is measured against the midpoint of the two scheduled times. That is accurate
to about half the gap between stops, roughly ±1 minute. Positions older than 5 minutes are ignored,
and buses at their first stop are skipped because they haven't departed yet.

**Why is the parser rules, not a trained model?** There are no labelled Japanese rail bulletins to
train on, and rules are transparent: every output traces to the words that caused it. Their weak spots
are known (negation, past tense, words inside station names) and are handled and tested. Real accuracy
is measured against hand labels with `src/parser_eval.py`. Labels are written from the text alone,
without looking at the parser's answer first.

**Why keep the status header and the text separate?** The header is a short controlled vocabulary
(運転見合わせ, 遅延 and so on). It's easy structured data, and sometimes missing. Keeping them apart
shows whether reading the free text adds anything beyond the header.

**Why these SQL choices?**
- The rolling hour uses `RANGE BETWEEN 2700 PRECEDING`. A `ROWS`-based window would silently stretch
  across missing buckets (buses don't run at night; collection has gaps).
- `LAG`/`LEAD` return the neighbouring *row*. That row is only 15 or 30 minutes away if nothing is
  missing, so each one checks the timestamp and returns NULL otherwise.
- `LEAD` builds the target and nothing else.
- Weather is joined from the last hour that was complete when the forecast is made. Joining the
  bucket's own hour would use readings from later in that hour. A test scrambles all data after a
  cutoff and checks that no earlier feature changes; putting the old weather join back makes it fail.

**Why SQLite only?** One file, no server, and it's enough for this data size. The original claimed
PostgreSQL support but couldn't actually run on it.

**Why commit snapshots to a git branch?** It's a free, durable store that needs no database server
("git scraping"). A separate `data` branch keeps the main branch's history clean. Each snapshot is
a new file of about 18 KB, so the repository grows by roughly 50 MB a month.

**Why link every bus route automatically instead of studying 8 hand-picked ones?** The first week
of real data showed that big disruptions (a suspension or 振替輸送) happened only once on the 6 lines
linked to the original 8 routes. A few weeks of that is 3-5 events: whatever the result, it could be
luck. The collector already saves every Toei bus, so linking all routes multiplies the usable events
at no cost (632 rows during major disruptions after one week, instead of 39).

**How does the linking work, and why trust it?** Many Toei stops are named after the station they
serve (春日駅前). A route is linked to a line when one of its stops has the same name as one of the
line's stations *and* is within 600 m of it; the distance check stops a same-named place elsewhere
from matching. Two or more shared stations count as "parallel". It reproduces all 24 links first
worked out by hand from the stop lists, and finds none to faraway lines (Yokohama, Tama). The 8
original routes stay flagged as hand-checked, and results are also reported for them alone. Only
Toei and Tokyo Metro lines (plus the Rinkai Line and Tsukuba Express) can be linked, because ODPT's feed has no JR East or
Tokyu bulletins (checked with a key).

**Why drop whole route-days at 15+ minutes?** From 24 Nov 2026, 都02 read about 25 minutes late
every day, including weekends. Its timetable was byte-for-byte unchanged and a route sharing its
streets was unaffected, so Toei's live feed was tagging its buses with the wrong trips. Across all
routes, 910 of 967 route-days had a typical 10:00-20:00 delay under 6 minutes, and a separate cluster
sat at 15-27 minutes. A real disruption spills over for an hour or two, not a whole day, so a whole-day
typical delay of 15+ minutes marks broken data. A test checks that a one-hour spike is kept.

**Why report major disruptions separately?** Most alerts are minor (「一部列車遅延」, some trains a few
minutes late) and unlikely to move riders onto buses. Suspensions and 振替輸送 are the events the
question is about, so they get their own error column instead of being averaged away.

## Event study

**Why an event study as well as the forecasts?** If rail information doesn't improve the forecasts,
there are two possible reasons: buses don't react to rail disruptions at all, or they do react but the
recent bus delays already tell the model. Looking at the delays themselves, and at *when* they change
relative to the disruption, separates the two.

**Why compare each route with its own 2 hours before?** Routes differ in how late they usually run.
The "usual" delay is a median, and averages sit above medians because a few very late buses pull them
up. Measuring the change from the same route's own lead-in removes both effects, so 0 means "as late
as before".

**Why a placebo a week earlier and later?** The same routes, at the same clock time on the same
weekday, without a disruption, show what an ordinary day looks like. Without it, a normal rise into
the evening rush could be mistaken for a rail effect. Windows with a disruption on the route's lines
are skipped.

**Why resample whole incidents for the 95% range?** Routes hit by the same incident move together,
so treating 600 incident-route pairs as independent would make the range far too narrow. Lines that
share track (Fukutoshin and Yurakucho, Namboku and Mita) report one incident twice, so starts within
30 minutes of each other count as one incident, and each route counts once per incident.

**Why must the line be seen running normally just before?** Before 24 Nov, collection ran only a few
times a day, so a disruption's first snapshot could be hours after it began. Requiring a normal
snapshot in the 30 minutes before keeps only starts known to within 15 minutes.

**Does it work?** On simulated data it finds the planted effect in all 6 runs tried (129-361 s, with
parallel routes hit harder than crossing ones, as planted) and stays near zero in the placebo world
(−16 to +4 s). A test checks both.

## What I'd do next

- Test the "shared cause" explanation for the small rise before disruptions: compare disruption days
  with ordinary days on rainfall, and use the bulletins' own start times where they are given.
- A "minutes since the disruption began" feature. Long suspensions behave differently from short ones.
- Weight links by how close the bus stop is to the station, or by how many passengers use the
  station, instead of treating every shared station alike.
- Confidence intervals per test block (bootstrap over days), so a gain can be told apart from noise.
