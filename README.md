# Circadian Fingerprint

**Everyone's body runs on its own clock.** 2 pm means something different for an early bird and a night owl. This project fits each person's heart-rate rhythm from Sensor Bio wearable data, aligns everyone by their own heart-rate low, maps their physiological states with Mapper (topological data analysis), and uses each person's body clock to flag calendar events at bad times *for them*.

Built for the SHP × Sensor Bio "Hack the Waveform" hackathon (Austin, Dec 2026).

**Try it: [rat626.github.io/Circadian-Fingerprint](https://rat626.github.io/Circadian-Fingerprint/)**. The public demo uses made-up participants to protect the real participants' privacy. It runs the same code as the real analysis; the real-data version runs locally (see *The website* below).

## The pipeline

```
raw export ─► hourly table ─► cosinor fit ─► body clock + HR residual ─► fatigue risk ─┬─► Mapper state map
(PPG beats,   (HR, RMSSD,     (one HR low      (hours since YOUR HR low,  (sleep pressure  └─► calendar planner (.ics)
 temp, steps,  steps, temp,    per person)       predicted HR and residual) + body clock)
 sleep)        sleep, awake)
```

| Step | File | What it does |
|---|---|---|
| 1 | `make_df/` | Clean beat-to-beat intervals → hourly HR, RMSSD (HRV), steps, wrist temp, sleep, and hours awake |
| 2 | `mapper/mapper.py` | Fit each person's HR rhythm; add predicted HR, residual, and body-clock coordinates |
| 3 | `mapper/fatigue.py` | Estimate fatigue from sleep pressure + body clock |
| 4 | `mapper/mapper.py` | Z-score HR, log RMSSD, and temperature per person; build the DBSCAN Mapper graph |
| 5 | `mapper/planner.py` | Read a calendar `.ics`, flag risky times, and suggest better ones |
| 6 | `application/` | Export and serve the frontend; deploy the public build |
| 7 | `application/live.py` | Use the Sensor Bio API to place the newest hour on the map |

## Fatigue risk: sleep pressure + body clock

Borbély's two-process model: alertness depends on **time awake (Process S)** *and* **circadian phase (Process C)**. Most tools only count hours awake. We add each person's own body clock:

```
fatigue_risk = effective_hours_awake / 15.84  +  0.5 · clock_cos
               └── sleep pressure (S) ──────┘    └─ body clock (C) ─┘
```

- `15.84 h`: Van Dongen et al. 2003, critical wake period. Effective hours awake add last night's shortfall against 8.16 h of sleep.
- `clock_cos`: +1 at your HR low (biological night), −1 at your daytime peak.
- `0.5` and the flag line `1.0` are **our choices**, uncalibrated until we have sleepiness ratings.

**Same time, same hours awake, different answer.** Both 15 h awake at 11 pm:

| | HR low | Body clock at 11 pm | clock_cos | Risk |
|---|---|---|---|---|
| Early sleeper | 3 AM | 20 h | +0.50 | **1.20 → flagged** |
| Night owl | 8 AM | 15 h | −0.71 | **0.59 → fine** |

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Real data (stays local, never committed):
python run_pipeline.py /path/to/JID_folder

# No data? Try it on fake participants:
python -m make_df.make_synthetic synthetic_hourly.csv
python run_pipeline.py --hourly synthetic_hourly.csv

# Calendar check, comparing two people:
python -m mapper.planner examples/sample_calendar.ics \
    --person P1 --person P6 \
    --hourly output/hourly_with_risk.csv --fits output/circadian_fits.csv

python -m pytest          # tests (synthetic data only)
```

Everything generated lands in `output/`: the hourly tables, `circadian_fits.csv`, Mapper HTML in `output/mapper/`, and website builds in `output/web/` and `output/site/`.

## Project layout

| Folder/file | Role |
|---|---|
| `make_df/` | Raw exports → hourly dataframe. Contains the loader, per-person preprocessing, beat/temperature helpers, plots, and fake-data generator. |
| `mapper/` | Circadian/body-clock code, fatigue and calendar logic, Mapper implementation, and `mapper.ipynb` for notebook exploration. |
| `application/` | Frontend source, web-data export, local server, deployment, and Sensor Bio live API integration. |
| `tests/`, `docs/`, `examples/` | Tests, project guide, and a sample calendar. |
| `run_pipeline.py` | Root entry point that runs preprocessing (or accepts an hourly CSV), Mapper, and website export. |

`mapper/mapper.py` is the current pipeline's Mapper implementation. `mapper/circadian.py` holds the shared circadian helper used by the live integration and planner.

The fake-data generator follows aggregate study trends (feature relationships, missingness, and hour-to-hour smoothness) without reusing real participant rows or IDs.

## The website

`run_pipeline.py` also builds a website from the results:

```bash
python application/serve.py      # opens http://localhost:8000 (real data stays on your computer)
```

- **Your day, around the clock**: a 24-hour ring (midnight at the top) with your phases, your usual sleep, your plans on the edge, and everyone's low points as dots so you see where you sit. The ring lives in its own file, `application/web/ring.js` (`RingChart.render(element, options)`), so it can be restyled or replaced without touching the rest.
- **Your body clock**: your heart-rate rhythm, low point, usual wake-up, sleep, and steadiest stretch.
- **Plan your day**: say it, type it, or upload a calendar (.ics). Each plan gets *good time / okay / rough time / you're usually asleep* and a better time if it's rough. Compare with a friend to see the same plans land differently.
- **Your day**: a timeline of your phases in clock time with your plans on top.
- **For the curious**: the real Mapper graph (drag, zoom, rotate), with a plain-English breakdown of each node.

### Gemini Live API (voice, text and calendar)

Click **Gemini** and paste a free key from [aistudio.google.com/apikey](https://aistudio.google.com/apikey). It's stored only in that browser (`localStorage`), never in the repo or the site. Then:

- **Voice** streams the microphone (16 kHz PCM) to the Gemini Live API over a WebSocket, showing a live transcript.
- **Text** and **calendar** events are sent to the same Live API as text.
- In every case Gemini answers by calling a `set_plan` function (wake time, sleep time, events with label, start, end and kind), so the page gets structured events, not free text.
- Models are tried in order: `gemini-3.8-live`, `gemini-3.1-flash-live-preview`, `gemini-2.5-flash-native-audio-preview-12-2025`.
- With no key, or if Gemini fails, a basic built-in parser and the browser's speech recognition are used.

Two versions are built:

| Folder | Contains | Use |
|---|---|---|
| `output/web/` | everything, including each person's hour-by-hour data | local only: `python application/serve.py` |
| `output/site/` | group averages and each person's fitted rhythm; **no hour-by-hour data** | shareable: `python application/deploy.py` puts it on GitHub Pages |

`application/deploy.py` publishes only sample data unless you pass `--real-data-ok`, because the repo and the site are public. Check with the participants or organizers first. To publish the made-up demo:

```bash
python -m make_df.make_synthetic synthetic_hourly.csv
python run_pipeline.py --hourly synthetic_hourly.csv --sample
python application/deploy.py
```


## Live from the band

`application/live.py` puts a wearer's newest hour on the map, every 2 minutes:

1. fetch their last 3 days from the Sensor Bio REST API (heart rate and HRV every 5–10 min, hourly steps, sleep sessions)
2. fit **their own** rhythm, giving their low point (or the group's typical one until there's a day of data)
3. place the newest awake hour: Mapper nodes at a similar body-clock time, then the closest match on heart rate, HRV, steps, time awake and sleep (the API has no skin temperature)
4. write `live.json` next to the website. The page shows a "Right now" card, a "You (live)" person, a now-hand on the ring, and outlines the live node in the explorer.

The API only reports a sleep after it ends, so an hour with no steps and heart rate at the wearer's sleeping level is shown as "probably asleep" instead of a rough late-night hour.

```bash
echo 'SENSORBIO_API_KEY=your-organization-key' > .env       # git-ignored; never commit it
python run_pipeline.py /path/to/JID_folder                   # builds output/web
python -m application.live --participant "you@utexas.edu" &   # name, email or user id
python application/serve.py
```

The API client and parsers (`application/sensorbio_api.py`) come from the teammate's `feed` package, which was checked against the live API. Live mode is tested against a fake API with the same response shapes (`tests/test_live.py`).

## Reading the outputs

See [`docs/GUIDE.md`](docs/GUIDE.md) for how the body clock, the cos/sin circle, Mapper nodes and the colors work.

Short version:
- **A Mapper node is a group of person-hours**, not a person. Edges come from overlapping slices of the day; a **branch** means people at the same point in their day are in different physiological states.
- **Color = body clock** (hours after HR low), with a circular *twilight* scale: light at the HR low, darkest mid-day, back to light.
- **The ring comes from the lens by design.** The findings are what happens on it: branches, where it breaks (sleep removed), and where strained hours sit.

## Limitations

- 8 participants × ~5 days; personal baselines are thin.
- φ is a heart-rate proxy for circadian phase (the lab marker is core body temperature). A cosine ignores the evening "second wind" and the post-lunch dip.
- Hourly daytime HRV is noisier than the resting/sleep HRV the sources use.
- **Fatigue risk is not validated.** Next step: morning sleepiness ratings (KSS) to calibrate the weight and threshold.
- The planner reads only the first occurrence of repeating events.

## Data

Participant data and generated outputs are git-ignored. Don't commit them. Use anonymous IDs in anything you share.
