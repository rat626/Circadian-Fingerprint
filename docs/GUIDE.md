# Sensor Bio Hackathon: Body-Clock State Map

Team guide to what we built, how it works, and how to read the output.
Hackathon: SHP × Sensor Bio "Hack the Waveform" · submissions due **Sun Dec 6, 4 pm** · demos 6 pm · 3-min pitch + 2-min Q&A.

---

## 1. The idea in 30 seconds

> We fit each person's heart-rate rhythm to find when their HR bottoms out. That gives everyone a personal **body clock** (like a moon phase). Mapper lays every hour of data on that clock, then groups hours with similar HR, HRV, steps and temperature. Each dot is a **state**, lines follow the **day**, and where the graph **splits**, people at the same point in their day are in different physiological states.

End goal: a shared "state map" + each person's path through it, then a planner (Google Calendar) that suggests when to schedule demanding work. KSS sleepiness ratings (Google Form linked from Sensor Bio push notifications) = ground truth.

---

## 2. Data

- 8 participants, Nov 30 – Dec 5. Use short IDs (or P1–P8) in anything public. **Never commit `data/` or CSVs.**
- **Raw `bbi_temperature`** (per user): `ts(ns)`, `bbiVal` (beat-to-beat interval, ms, derived from PPG), `temperature_degC`.
- **Computed exports**: activity (steps etc.), sleep sessions (`sleep_onset_time`, `wakeup_time`, …), daily scores.
- Raw IMU/PPG export was broken (2 GB+), so we skipped it and use **steps** instead of accelerometer.

**Timezones:** always
```python
pd.to_datetime(x, utc=True).dt.tz_convert("America/Chicago")
```
A 6-hour UTC mismatch once made everyone's HR low look like noon. Keep timestamps tz-aware everywhere.

---

## 3. Project layout

```
run_pipeline.py              # root entry point; runs preprocessing, Mapper, and export
make_df/
  loader.py                  # read raw participant folders
  process_person.py          # build one participant's hourly dataframe
  get_hourly_metrics.py      # clean beats; calculate HR, RMSSD, temperature, and wear
  plots.py                   # preprocessing quality plots
  make_synthetic.py          # generate fake hourly data for tests and demos
mapper/
  mapper.py                  # current cosinor, body clock, scaling, and Mapper graph
  circadian.py               # circadian helpers shared with planner and live mode
  fatigue.py                 # sleep pressure + body clock = fatigue risk
  planner.py                 # .ics calendar check
  mapper.ipynb               # notebook exploration
application/
  web/                       # website UI
  export_web.py              # build website data from pipeline output
  serve.py, deploy.py        # local hosting and GitHub Pages deploy
  live.py, sensorbio_api.py  # live Sensor Bio API integration
tests/                       # python -m pytest
examples/sample_calendar.ics # fake calendar
```

`run_pipeline.py` is the normal entry point. The folders are importable Python packages; use module commands such as `python -m mapper.planner`. For notebook-style exploring in VS Code, open `mapper/mapper.ipynb` or make a `.py` file with `# %%` cells.

---

## 4. Features (one row = one person-hour)

### Beat cleaning (`clean_bbi`)
- **valid beat:** 300–2000 ms, and no >20% jump from a true previous beat
- **consecutive:** gap between timestamps ≈ the BBI (within 20%), so no missed beats in between
- **clean pair:** both beats valid + consecutive, which is what RMSSD uses

### Hourly features
| Feature | How |
|---|---|
| `hr` | 60000 / mean valid BBI in the hour (bpm) |
| `rmssd` | √(mean of squared successive differences) over clean pairs; beat-to-beat interval variability (an HRV measure) |
| `steps` | sum of steps in the hour |
| `temp` | mean wrist temp while worn |
| `sleep_hours` | last main sleep (≥3 h) before this hour, via `merge_asof` on wake time |
| `night_hrv` | HRV from that last sleep |
| `hours_awake` | hours since that wake-up |

### Quality columns (filters, NOT features)
- `n_pairs`: number of clean beat pairs in the hour. This measures data quality, so it is never clustered on.
- worn: temp > 28 °C; keep hours worn ≥ 75% of the time
- `asleep`: True if the hour (mid-point) falls inside any sleep session, naps included

---

## 5. Circadian model (`mapper/mapper.py`)

Fit per person (all hours, including sleep):

```
HR(t) = a − b · cos(π(t − c)/12) + d · steps
```

- **c** = clock time of that person's HR low (usually the second half of sleep). It is allowed to roam during fitting, then wrapped with `c % 24`.
- `d · steps` removes the effect of movement so it isn't mistaken for rhythm.
- Fitted with `scipy.optimize.curve_fit`.
- The fit adds predicted HR, HR residual (`hr_excess`), and body-clock `clock_cos` / `clock_sin` columns.
- Limitation: a cosine fits the flat "sleep floor" imperfectly (sleep masking). An optional `s·asleep` term is a possible extension.

Earlier fit results (HR low): most people ~3:30–7 am. One late sleeper with afternoon naps fit ~10 am.

### Body clock
```python
body_clock = (hour + 0.5 − c) % 24     # hours since YOUR HR low
clock_cos  = cos(2π · body_clock / 24)
clock_sin  = sin(2π · body_clock / 24)
```
This aligns everyone: 10 am for a late sleeper ≈ 6 am for an early sleeper.

---

## 6. Why cos/sin: the unit circle

A day is a circle (24 h = 0 h). Turn hours into an angle and take the point on the unit circle:

| body_clock | angle | clock_cos (x) | clock_sin (y) | meaning |
|---|---|---|---|---|
| 0 h | 0° | +1 | 0 | at the HR low |
| 6 h | 90° | 0 | +1 | rising half |
| 12 h | 180° | −1 | 0 | HR peak / middle of awake day |
| 18 h | 270° | 0 | −1 | falling half |

- **cos** = how close to the HR low (+1) vs. the peak (−1)
- **sin** = which half: + rising, − falling
- **Quadrants** = 6-h chunks: Q1 (+,+) 0–6 h · Q2 (−,+) 6–12 h · Q3 (−,−) 12–18 h · Q4 (+,−) 18–24 h
- Converting back: `hours = (atan2(sin, cos) in degrees mod 360) / 360 × 24`

**Why not just hours?** As numbers, 23 and 1 look 22 apart; on the circle they're neighbours.

**Moon analogy:** like moon phases, the cycle goes light → dark → light, and waxing vs. waning look alike. You need sin to know which side you're on. Time always moves forward and wraps around; what goes up and down is cos, color brightness, and HR.

---

## 7. Mapper (`mapper/mapper.py`)

### Column roles
| Role | Columns |
|---|---|
| **Features** (clustered) | `z_hr`, `z_ln_rmssd`, `z_temp` |
| **Lens** (slices the map) | `clock_cos`, `clock_sin` |
| **Color options** (not clustered) | `log1p(steps)`, `hours_awake`, sleep pressure `S`, person |
| **Labels only** | person, timestamp, hour, body_clock |

`clean_and_scale` drops incomplete feature rows and, by default, asleep rows. It z-scores HR, log RMSSD, and temperature separately within each person. The lens is built from each person's fitted HR low.

### Steps
1. Fit one HR rhythm per person and add their body-clock coordinates.
2. Keep complete waking rows and z-score `hr`, `ln_rmssd`, and `temp` within each person.
3. Lens = `[clock_cos, clock_sin]`; defaults: `n_cubes=8`, `perc_overlap=0.3`.
4. Cluster inside each cover piece with `DBSCAN(eps=0.8, min_samples=4)`.
5. Save the interactive graph as `output/mapper/mapper.html`.

### How a node is made
1. The cover slices the lens circle into **overlapping arcs of the day**.
2. Inside each arc, DBSCAN groups hours with similar z-scored features.
3. **Each group = a node.** Two groups in one arc = two different states at the same time of day → a **branch**.
4. Arcs overlap, so an hour can be in two nodes. Shared hours = **edge**.

---

## 8. How to read the graph

- **A node is a group of hours, not a person.** Each person's rows are z-scored against their own baseline before clustering.
- **The lens sets the day phase.** `clock_cos` and `clock_sin` put each hour relative to that person's fitted HR low.
- **Color is a selectable measurement**, not the lens: `log1p(steps)`, hours awake, sleep pressure `S`, or person.
- **Layout has no direction.** It only shows connections; follow the lens and selected color to interpret a state.
- The default map includes waking hours only. The optional `include_sleep=True` setting includes sleep rows in the feature data.

### Reading one node in the HTML (left panel)
1. **When:** Projection statistics → clock_cos/clock_sin means → angle → hours. Cross-check with the member distribution bars (10 bins × 2.4 h).
2. **What:** Above/below-average HR, log RMSSD, and temperature. Values are per-person z-scores (+1.2 = 1.2 SD above that person's own average).
3. **Who:** Members, so check whether it's many people or just one. One person = a personal quirk, not a shared state.
4. **Size:** small nodes (≤5 hours) are real but weak evidence.

The **right** "node distribution" panel counts *all nodes* by color, not this node.

---

## 9. Bugs we hit (so nobody repeats them)

- Assigning a resampled (hourly) Series into the beat-level df → all NaN. Keep a separate hourly df.
- Repeated joins → duplicate columns. Use functions, not re-run cells.
- Mixed `worn` / `worn_frac` logic → unified on `worn_frac ≥ 0.75`.
- UTC vs. Chicago mismatch → HR low came out at noon. Convert timestamps to Chicago time before fitting.
- `hours_awake ≤ 20` didn't remove sleep for late sleepers → replaced with the `asleep` flag.

---

## 10. Next steps

Done in this repo: per-person cosinor fits, body-clock alignment, selectable Mapper colorings, two-process fatigue risk, and the `.ics` planner.

1. Run on the real export and explore the branches in `output/mapper/mapper.html`.
2. Compare the two sides of the fork: what separates them (HR? steps? HR excess?).
3. Pick the demo pair: one early sleeper and one night owl, the same `.ics`, opposite advice.
4. Collect KSS / a morning rating to calibrate `CIRCADIAN_WEIGHT` and the 1.0 flag line.
5. Later: journal tags (caffeine, alcohol, workout) to explain "why did I feel like this"; sleep-masking term in the circadian fit.

---

## 11. Q&A prep

1. **What is a node?** A group of person-hours at a similar body-clock phase with similar physiology.
2. **Why a body-clock lens instead of clock time?** People sleep at different times; aligning to each person's HR low compares like with like.
3. **What does a fork mean?** At the same point in their day, hours split into different physiological states, i.e. different routes through the day.
4. **Why per-person z-scores?** Baselines differ (resting HR, HRV), so we compare each person to themselves.
5. **Why Mapper, not clustering alone?** Mapper keeps the *connections* between states, so you can see paths and branches, not just groups.
6. **Limitations?** 8 people, ~5 days; sparse/bursty BBI; cosine fit is imperfect during sleep; small nodes are weak evidence.
