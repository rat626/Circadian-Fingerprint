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
run_pipeline.py              # runs everything below in order
loader.py, process_person.py # raw export -> one hourly table
get_hourly_metrics.py        # beat cleaning -> hourly HR, RMSSD, temp, wear
app/
  web/                       # website UI
  export_web.py              # build website data from pipeline output
  serve.py, deploy.py        # local hosting and GitHub Pages deploy
scripts/
  plots.py                   # plotting helpers used by process_person.py
sensorbio-mapper/
  circadian.py               # fit HR rhythm, body clock, HR excess
  fatigue.py                 # sleep pressure + body clock = fatigue risk
  mapper.py                  # state map, node table, twilight plots
  circadian_card.py          # one figure per person
  planner.py                 # .ics calendar check
scripts/make_synthetic.py    # fake participants for testing
tests/                       # python -m pytest
examples/sample_calendar.ics # fake calendar
```

**Running things:** on Mac use `python3`, not `python`. For notebook-style exploring in VS Code, make a `.py` file with `# %%` cells and click **Run Cell** (needs the Jupyter extension + `ipykernel`).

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
| `rmssd` | √(mean of squared successive differences) over clean pairs (HRV) |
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

## 5. Circadian model (`circadian.py`)

Fit per person (all hours, including sleep):

```
HR(t) = baseline − amp · cos(2π(t − φ)/24) + d · steps
```

- **φ** = clock time of that person's HR low (usually the second half of sleep). One number per person.
- `d · steps` removes the effect of movement so it isn't mistaken for rhythm.
- Fitted with `scipy.optimize.curve_fit`.
- Limitation: a cosine fits the flat "sleep floor" imperfectly (sleep masking). An optional `s·asleep` term is a possible extension.

Earlier fit results (HR low): most people ~3:30–7 am. One late sleeper with afternoon naps fit ~10 am.

### Body clock
```python
body_clock = (hour + 0.5 − φ) % 24     # hours since YOUR HR low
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

## 7. Mapper (`mapper.py`)

### Column roles
| Role | Columns |
|---|---|
| **Features** (clustered) | hr, rmssd, steps, temp, sleep_hours, night_hrv, hours_awake |
| **Lens** (slices the map) | clock_cos, clock_sin |
| **Filters** (which rows kept) | asleep == False, hr < 150, n_pairs ≥ 20 |
| **Labels only** | person, timestamp, hour, body_clock |

Do **not** use `hour`, `n_pairs`, `asleep` or `body_clock` as features: time is already in the lens, and the others are quality or filter columns.

### Steps
1. Filter rows (print the row count after each filter).
2. **Z-score each feature within each person's own rows**, so "high HR" means high for *that* person:
   ```python
   df.groupby("person")[FEATURES].transform(lambda c: (c - c.mean()) / c.std()).fillna(0)
   ```
3. Lens = `[clock_cos, clock_sin]`. Cover: `n_cubes=6`, `perc_overlap=0.4`.
4. Cluster inside each cover piece with `DBSCAN(eps=1.8, min_samples=3)`.
5. Save `node_summary.csv`, `mapper_graph.png`, `mapper.html`.

### How a node is made
1. The cover slices the lens circle into **overlapping arcs of the day**.
2. Inside each arc, DBSCAN groups hours with similar z-scored features.
3. **Each group = a node.** Two groups in one arc = two different states at the same time of day → a **branch**.
4. Arcs overlap, so an hour can be in two nodes. Shared hours = **edge**.

### Settings history
- `EPS=1.0`, strict filters → only 145 rows, 44 nodes, mostly singletons (unreadable)
- `EPS=1.8`, fixed filters → **483 rows, 30 nodes, 35 edges**, one connected graph ✅

### Useful kmapper options
```python
mapper.visualize(graph, ...,
    color_values=df["body_clock"], color_function_name="body clock",
    colorscale=to_kmapper_colorscale("twilight"),   # circular, matches the PNG
    X_names=FEATURES,                               # show "hr" instead of f_0
    custom_tooltips=...)                            # person + hour
```
Helper:
```python
import matplotlib
def to_kmapper_colorscale(cmap_name, n=11):
    cmap = matplotlib.colormaps[cmap_name]
    scale = []
    for i in range(n):
        pos = i / (n - 1)
        r, g, b, _ = cmap(pos)
        scale.append([pos, f"rgb({int(r*255)}, {int(g*255)}, {int(b*255)})"])
    return scale
```

---

## 8. How to read the graph

- **A node is a group of hours, not a person.** 483 person-hours from 8 people → 30 nodes. Each person's hours spread over many nodes; each node mixes people.
- **Color = body clock** (hours since HR low), not heart rate.
- **Layout has no direction.** The spring layout only uses connections, so there's no clockwise; it can be rotated or flipped. Follow **edges + colors** to trace the day.
- **The map isn't a ring** because sleep hours were removed, which cut the night out of the circle.

### Twilight colors (circular)
| Color | Body clock | Part of day |
|---|---|---|
| Light gray/white | ~0 h and ~24 h | near the HR low (very early or very late) |
| Blue | ~3–9 h | morning side (sin +) |
| Purple | ~9–11 h | late morning |
| Darkest | ~12–13 h | middle of awake day |
| Maroon / red | ~14–18 h | afternoon (sin −) |
| Tan / orange | ~18–22 h | evening |

Light → dark → light, not lightest → darkest. Viridis (kmapper's default) is linear, so purple and yellow *look* opposite even though 0 h and 24 h are neighbours. Use twilight.

### Reading one node in the HTML (left panel)
1. **When:** Projection statistics → clock_cos/clock_sin means → angle → hours. Cross-check with the member distribution bars (10 bins × 2.4 h).
2. **What:** Above/below average features. `f_i` = the i-th item in `FEATURES` (f_0 hr, f_1 rmssd, f_2 steps, f_3 temp, f_4 sleep_hours, f_5 night_hrv, f_6 hours_awake). Values are per-person z-scores (+1.2 = 1.2 SD above that person's own average).
3. **Who:** Members, so check whether it's many people or just one. One person = a personal quirk, not a shared state.
4. **Size:** small nodes (≤5 hours) are real but weak evidence.

The **right** "node distribution" panel counts *all nodes* by color, not this node.

### Nodes decoded so far
| Node | When | State |
|---|---|---|
| Big hub, 72 hours | ~8 h after low (cos −0.54, sin +0.82) | **Post-wake ramp:** HR +0.53, RMSSD −0.48, hours_awake −0.83, temp −0.34. Just woke, revved up, low HRV. A bad time for deep focus. |
| Small, 5 hours | ~2.2 h after low (cos 0.82, sin 0.54) | **Rested, just woke, still calm:** hours_awake −1.42, HR −1.37, RMSSD +1.21, night_hrv +0.57, sleep_hours +0.41, warm wrist. Near-sleep physiology after a good night. (Could also be missed sleep, so check members.) |

### Day path on the current graph
light/blue (0–3 h) → blue (5–8 h) → purple (9–11 h) → darkest (12–13 h) → maroon triangle (14–16 h) → red/orange hub (16–19 h, side spurs) → tan (20–22 h). The **fork / branches** are the main finding to explain once named from `node_summary.csv`.

---

## 9. Bugs we hit (so nobody repeats them)

- Assigning a resampled (hourly) Series into the beat-level df → all NaN. Keep a separate hourly df.
- Repeated joins → duplicate columns. Use functions, not re-run cells.
- Mixed `worn` / `worn_frac` logic → unified on `worn_frac ≥ 0.75`.
- UTC vs. Chicago mismatch → φ came out at noon. Fixed with tz-aware loaders.
- `hours_awake ≤ 20` didn't remove sleep for late sleepers → replaced with the `asleep` flag.
- Suspicious HR (e.g. 180 bpm hourly average from 29 pairs) → cap `hr < 150`.
- Filters too strict (`n_pairs ≥ 50`) → only 145 rows. Use `≥ 20`.
- kmapper labels features as f_0…; add `X_names=FEATURES`.

---

## 10. Next steps

Done in this repo: real feature names in the HTML, twilight coloring, HR excess, two-process fatigue risk, circadian cards, `.ics` planner.

1. Run on the real export; open `node_summary.csv` (now also has mean `hr_excess` and `fatigue_risk` per node) and give each branch a one-line name.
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
