# Circadian Fingerprint

**Everyone's body runs on its own clock.** 2 pm means something different for an early bird and a night owl. This project fits each person's heart-rate rhythm from Sensor Bio wearable data, aligns everyone by their own heart-rate low, maps their physiological states with Mapper (topological data analysis), and uses each person's body clock to flag calendar events at bad times *for them*.

Built for the SHP × Sensor Bio "Hack the Waveform" hackathon (Austin, Dec 2026).

## The pipeline

```
raw export ─► hourly table ─► circadian fit ─► body clock + HR excess ─► fatigue risk ─┬─► Mapper state map
(PPG beats,   (HR, RMSSD,     (cosine, one      (hours since YOUR HR low,  (sleep pressure  ├─► circadian card per person
 temp, steps,  steps, temp,    HR low per        and HR above what your     + body clock)   └─► calendar planner (.ics)
 sleep)        sleep, awake)   person)           clock + steps predict)
```

| Step | File | What it does |
|---|---|---|
| 1 | `loader.py`, `process_person.py`, `sensorbio-mapper/get_hourly_metrics.py` | Clean beat-to-beat intervals → hourly HR, RMSSD (HRV), steps, wrist temp, sleep, hours awake |
| 2 | `sensorbio-mapper/circadian.py` | Fit `HR = baseline − amp·cos(2π(t − φ)/24) + d·steps` per person. φ = clock time of their HR low. Adds `body_clock`, `clock_cos`, `clock_sin`, `hr_excess` |
| 3 | `sensorbio-mapper/fatigue.py` | Two-process fatigue risk: sleep pressure + body clock (below) |
| 4 | `sensorbio-mapper/mapper.py` | Mapper with the body-clock circle as the lens, per-person z-scores, twilight coloring |
| 5 | `sensorbio-mapper/circadian_card.py` | One figure per person: HR rhythm with the HR low marked, plus one day of fatigue risk |
| 6 | `sensorbio-mapper/planner.py` | Read a calendar `.ics`, convert each event to that person's body clock, flag bad times, suggest better ones |
| 7 | `sensorbio-mapper/export_web.py`, `web/index.html` | The website (below) |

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
python scripts/make_synthetic.py synthetic_hourly.csv
python run_pipeline.py --hourly synthetic_hourly.csv

# Calendar check, comparing two people:
python sensorbio-mapper/planner.py examples/sample_calendar.ics \
    --person P1 --person P6 \
    --hourly output/hourly_with_risk.csv --fits output/circadian_fits.csv

python -m pytest          # tests (synthetic data only)
```

Everything lands in `output/`: `circadian_fits.csv`, `hourly_with_risk.csv`, `mapper/` (`mapper.html`, `mapper_graph.png`, `node_summary.csv`), `cards/<person>.png`, and the website in `web/` and `site/`.

Each step also runs on its own, e.g. `python sensorbio-mapper/circadian.py combined_hourly_metrics.csv`.

## The website

`run_pipeline.py` also builds a website from the results:

```bash
python serve.py          # opens http://localhost:8000 (real data stays on your computer)
```

- **Your body clock**: pick yourself to see your heart-rate rhythm, your low point, when you usually get up, and your steadiest stretch.
- **Your day**: your day's phases in clock time, plus how tired you'd likely be each hour.
- **Plan your day**: type or say your routine ("wake up at 8, gym at 5pm, study 10pm to 12:30") or upload a calendar (.ics). Each plan gets *good time / okay / rough time / you're usually asleep*, and a better time if it's rough. Compare with a friend to see the same plans land differently.
- **Where you sit among everyone**: the real Mapper graph laid around the body-clock ring, with labeled phases and their real averages.
- **For the curious**: a draggable, zoomable, rotatable view of the raw Mapper graph. Click a dot for a plain-English breakdown of what makes that group of hours different.

Two versions are built:

| Folder | Contains | Use |
|---|---|---|
| `output/web/` | everything, including each person's hour-by-hour data | local only: `python serve.py` |
| `output/site/` | group averages and each person's fitted rhythm; **no hour-by-hour data** | shareable: `python deploy.py` puts it on GitHub Pages |

`deploy.py` publishes only sample data unless you pass `--real-data-ok`, because the repo and the site are public. Check with the participants or organizers first. To publish the made-up demo:

```bash
python scripts/make_synthetic.py synthetic_hourly.csv
python run_pipeline.py --hourly synthetic_hourly.csv --sample
python deploy.py
```

Voice input uses the browser's own speech recognition (Chrome, Edge or Safari; Chrome sends the audio to Google to transcribe).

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
