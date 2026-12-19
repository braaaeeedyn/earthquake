# SeismicSoCal, explained

A plain-language guide to the whole project: what each part does, why it exists, and which technology does
the work. It follows the path of the data, from the sensors in the ground to the notification on a phone,
then covers how the system is proven, hosted and maintained.

- Want every number and threshold? See `HOW_IT_WORKS.md` (the technical reference).
- Want the short pitch? See `PORTFOLIO.md`.
- Want to deploy it? See `DEPLOY.md`.

---

## 1. The one-minute version

SeismicSoCal listens to **19 seismometers** across Southern California in real time. When the ground starts
shaking, two neural networks answer two questions:

1. **Detect:** is this wiggle an earthquake, or a truck, wind or a glitch?
2. **Size:** how big was it (the magnitude)?

Between those two steps, classic seismology works out **where** the quake is from the order the stations
felt it. People who follow nearby sensors in the Android app get a push alert about 25 to 55 seconds after
the quake begins, first a quick provisional one and then a confirmation (or a retraction if it turned out
small). The app also estimates **how strongly the user's own home shook**, without the home location ever
leaving the phone.

Live at **https://seismicsocal.duckdns.org**. It runs 24/7 on a free cloud server.

What it is **not**:
- Not prediction. It detects quakes after they start.
- Not an official early-warning system. Alerts arrive tens of seconds after the start, usually after the
  shaking has reached you. It is a research demonstration of rapid detection.

---

## 2. Five ideas you need first

These come up everywhere below.

**Seismometers and channels.** A seismometer measures how fast the ground is moving (velocity, in m/s). Each
station records three directions: up-down (Z), north-south (N) and east-west (E). Modern stations record
100 times a second (channel code `HH`); older archives (before ~2010) are 40 times a second (`BH`).

**P waves and S waves.** A quake sends out two main waves. The **P wave** is fast (~6 km/s) and weak; it
arrives first. The **S wave** is slower and does most of the shaking. Because the P wave reaches nearer
stations first, the arrival times at several stations pin down where the quake is. "Picking" means finding
the exact moment the P wave arrives in a recording.

**Magnitude.** A logarithmic measure of the quake's size. Each step of 1 means about 10 times more ground
motion. The system alerts on **M3.0 and up** (a quake most people near it would feel).

**Intensity (MMI).** Magnitude is one number per quake. **Intensity** is how strongly a particular place
shook, on the Modified Mercalli scale (I = not felt, IV = dishes rattle, VII = damage to weak buildings).
The same quake gives different intensities at different places.

**The catalogue.** The USGS publishes a list of every recorded quake (time, place, depth, magnitude). It
arrives too late to alert anyone, but it is the **answer key**: it labels the training data and grades the
live system afterwards.

---

## 3. The big picture

The project has three parts that run in different places.

```
OFFLINE (Windows PC + RTX 4060 GPU)       ONLINE (free Oracle cloud VM)              FRONTEND (browser / Android)
───────────────────────────────────       ──────────────────────────────            ────────────────────────────
USGS catalogue + SCEDC waveform archive   Live stream from 19 stations (SeedLink)   Website (React)
        │                                          │                                 Android app (Capacitor)
        ▼                                          ▼                                         ▲
Build datasets ──► train the models  ──►  The engine: detect → pick → locate         │
        │          (PyTorch, GPU)          → quick size → full size → decide ──► push ─┘
        ▼                                          │                    (Firebase)
Replay real past days to test and                  ▼
calibrate the whole system                 API server ◄──────────────────── the site and app ask it
                                           (stations, recent quakes, health, subscriptions)
```

- **Offline** is where learning and testing happen. It needs a GPU and lots of archived data, so it runs on
  the developer's PC.
- **Online** is the always-on part: it watches the live stream, makes decisions and sends alerts. It needs to
  be cheap and reliable, so it runs on a free cloud server with no GPU (the trained models are small enough
  for a CPU).
- **Frontend** is what people see: a website explaining the evidence, and an Android app that receives
  alerts.

One rule ties the offline and online halves together: **the same code runs in both.** The engine that runs
live (`src/eq/pipeline.py`) is the same engine the offline test replays over past days. So the test measures
what actually runs in production, not a lookalike.

### The life of one earthquake

| Time after the quake starts | What happens |
|---|---|
| 0 s | The fault slips. |
| a few seconds | The P wave reaches the nearest stations. Their data streams to the server with 2–5 s of delay. |
| every 2 s | The detector scores the newest 30 s of each station's recording. A high score triggers a P pick. |
| ~25 s | A third station has picked. The locator finds one spot that fits all three arrival times. The quake is **CONFIRMED**. |
| ~25 s (Fast) / ~31 s (Standard) | A quick size estimate from the first 2 or 4 seconds of P wave. If it says M3+, a **provisional** alert goes out. |
| ~50 s | Enough data has arrived to run the full size model. M3.0+ → **confirmation** alert. Smaller → **retraction**. The second message replaces the first on the phone. |
| later | The event is logged. The website marks the USGS quake as "caught". Every night a job grades the log against USGS. |

The rest of this guide walks through each step.

---

## 4. The sensors

**What.** 19 seismometer stations from the Southern California Seismic Network (network code `CI`), spread
across the LA basin, Inland Empire, San Diego and Imperial Valley, the Mojave, Ridgecrest, Kern County and the
central coast. The list lives in exactly one file, `src/eq/network.py`.

**Why these 19.** Each one had to pass all of these (`scripts/select_network.py` reproduces the choice):
- **Streams live** on the free public relay, so the system can actually hear it in real time.
- **Has history** back to 2010 or earlier, so there are years of quakes to learn from.
- **Is quiet**: low background noise, so small quakes stand out.
- **Is spread out**: at least ~44 km from its neighbours, so two stations can't "confirm" each other on the
  same local noise (a train passing both).
- **Covers** the areas with the most M3+ quakes and the major cities.

**Why one file.** The dataset builder, the live daemon, the API, the scorer and the replay test all import
the same list. An earlier version kept separate copies that drifted apart, and the live system silently ran
on 5 stations instead of 10. Now a trained model even carries its station list, and the daemon refuses a
model trained on a different network.

**Technology.** The live feed comes over **SeedLink**, the standard real-time protocol for seismic data, from
EarthScope's public relay (`rtserve.earthscope.org`, formerly IRIS). The Python client is **ObsPy**'s
`EasySeedLinkClient`.

---

## 5. The data the models learn from

### 5.1 The answer key: the USGS catalogue

**What.** About 424,000 quakes (M1+) in and around Southern California from 2000 to October 2026.
**How.** `src/eq/catalog.py` downloads it from the USGS **FDSN** web service (a standard seismology data API)
month by month. The service refuses requests over 20,000 rows, so a month that's too busy is split in half
and retried. Every chunk is cached on disk.

### 5.2 The recordings: SCEDC waveform archive

**What.** For each chosen quake, the actual ground-motion recordings from every network station in range.
**Where from.** The Southern California Earthquake Data Center (SCEDC), also through FDSN, one request per
quake. About 2 GB once compressed.
**How each recording is prepared** (`src/eq/seismic.py`, using **ObsPy** and **SciPy**):
1. **Remove the instrument response.** Every seismometer distorts the signal in its own way; ObsPy uses the
   station's published calibration to convert raw counts into true ground velocity.
2. **Resample** everything to 100 samples per second.
3. **Low-pass at 18 Hz.** Old 40 Hz data can't contain anything above 20 Hz. Cutting everything at 18 Hz makes
   old and new data look the same to the models. Live data gets the identical filter.
4. **Cut** a window around the P arrival and reject broken traces (gaps, dead channels).
5. **Store compactly** as 16-bit floats with a scale factor.

### 5.3 Four kinds of examples

| Kind | Count | Why it's there |
|---|---|---|
| Quakes M3+ (plus a sample of M2–3) | 6,243 quakes, 37,474 station recordings | Teach the size model, and give the detector positive examples (34,377 windows). |
| Random noise | 14,304 windows | Teach the detector what "nothing happening" looks like. Kept only if no catalogued quake was nearby. |
| **Hard negatives** | 2,062 windows | The previous live system's own false alarms (Sep 22 – Oct 5, 2026). These are exactly the things that fooled it before, so the new detector learns to reject them. |
| Live noise (held out) | 397 windows | Recent real-time data the model never trains on, to check false alarms on today's conditions. |

To stop one big aftershock sequence from dominating, at most 25 quakes per small map cell per month are kept
(the largest ones).

**Technology.** The whole build is `scripts/build_dataset.py` (stages `check → select → fetch → assemble`, about
2 hours, resumable). The result is two **NumPy** `.npz` files: `detection.npz` and `magnitude.npz`.

### 5.4 Splitting by time, never at random

**What.** The oldest 70% of the data trains the models, the next 15% is for tuning (validation), and the newest
15% is the test, touched once.

**Why.** Quakes cluster: an aftershock looks a lot like its mainshock. A random split would put siblings in
both training and test, and the test score would be inflated. Splitting by time mimics real life: train on
the past, predict the future. The hard negatives are split by date the same way.

---

## 6. The rule that holds it together: training input == live input

A model only works live if the live data looks exactly like the training data. The project enforces this by
**sharing code**, never by keeping two versions in sync by hand:

- **One P picker** (`src/eq/locate.py`: `pick_p`) aligns both the training windows and the live windows.
- **One detector input function** (`pipeline.det_prep`) prepares every window everywhere: remove the mean, a
  1 Hz high-pass, scale to unit size.
- **One 18 Hz low-pass** (`seismic.lowpass`) on every trace.
- **Checkpoints carry their normalizers** (the mean and spread used to scale inputs), so nothing is retyped.
- **Everything runs on data time**: the timestamps inside the recordings, never the computer's clock. That's
  why the replay test can feed in an old day and get exactly the live behaviour.

**A real bug this rule caught.** The training quakes were response-corrected, but the noise and live data were
only roughly scaled. Those differ only below about 1 Hz. The detector partly learned to spot *the
preprocessing* instead of the earthquake. Adding the shared 1 Hz high-pass removed that shortcut.

### How the P picker works

**What.** Finds the exact arrival time of the P wave in a window.
**How.** Three classic steps, no machine learning:
1. Band-pass the signal to 2–10 Hz, where P waves are strongest relative to noise.
2. **STA/LTA**: compare the short-term average energy (0.5 s) with the long-term average (5 s). A jump above
   3.5× means something just arrived.
3. **AIC refinement**: a statistical method (Akaike's criterion) that finds the sample where the signal's
   character changes, sharpening the onset.

It also measures the pick's **signal-to-noise ratio** (SNR); weak picks (SNR < 3) are thrown away.

---

## 7. The models

All three are trained on the PC's GPU with **PyTorch** (CUDA). Network code is in `src/eq/models.py`.

### 7.1 Detect: "is this an earthquake?"

**Input.** 30 seconds of the up-down channel from one station.
**Output.** A probability from 0 to 1.

**Architecture: CNN → Transformer.**
- A **CNN** (4 layers of 1-D convolutions) slides small filters along the signal. It learns local shapes:
  the sharp onset of a P wave, the frequency content of a quake versus a truck. Each layer also shrinks the
  sequence, so the next stage sees a short summary instead of 3,000 samples.
- A **Transformer** (2 layers) looks across that whole summary at once and relates parts of it to each other,
  like "a sharp onset followed seconds later by a bigger wave." Attention doesn't care *where* in the window
  the quake starts, which matters because a live window can catch the quake at any point.

**Why not the classic method.** The standard trigger, STA/LTA, fires on any sudden burst of energy. A truck,
a door slam or a glitch looks the same to it. The neural network learns what earthquakes look like.

**Training tricks.** The P arrival is placed at a random point 1–25 s into each training window; random sign
flips; batches balanced half quakes, half noise (a third of the noise being hard negatives). Five versions
(seeds) are trained; the best on the validation set is kept.

**Result on the held-out test** (7,303 windows): ROC-AUC **0.9998** vs **0.816** for STA/LTA on the same data.
At the live trigger level, 1.41% of test noise windows and 0.25% of recent live-noise windows score high. A
high score alone never sends an alert; it also needs a clean pick and two more stations (section 8).

### 7.2 Size: "how big is it?"

**Input.** Once a quake is located: a 30 s, three-direction window from every working station within 200 km,
plus each station's distance from the quake.
**Output.** A magnitude, with an uncertainty.

**Architecture: CNN → GNN → Transformer.**
- A **CNN** per station reads the **shape** of the waveform. Each window is scaled to the same peak height
  first, so the CNN can't just read loudness.
- The loudness (log of peak velocity) and the distance go in separately as features of that station. A
  station 10 km away seeing strong shaking and one 150 km away seeing strong shaking mean very different
  quakes; the model needs both numbers together.
- A **GNN** (graph neural network, 2 layers) treats the stations as points on a map connected to their
  neighbours (closer = stronger link). It lets nearby stations share what they saw, so one noisy station is
  checked against its neighbours.
- A **Transformer** across stations then combines them all. It works with any number of stations, which
  matters because some are always offline.
- A small final layer outputs the magnitude.

**Ensemble.** Five copies trained from different random starts. Live, the answer is their average and the
spread between them is the uncertainty.

**Training tricks that mimic live conditions.** The epicentre is jittered by ~8 km (live locations aren't
perfect), pick times by ±0.5 s, and stations are randomly dropped.

**Result on the held-out test** (937 quakes, M2–5.2): R² **0.951**, average error **0.10** magnitude units, vs
R² **0.886** for the classic amplitude-plus-distance formula. With realistic live errors (10 km off, 3–6
stations) it still scores 0.939.

### 7.3 Quick check: a fast first guess

**What.** A preliminary size from only the first 2 or 4 seconds of the P wave, so the first alert can go out
before the full model has enough data.
**How.** A deliberately simple formula, fitted by least squares on the training quakes:

```
M_station = a · log10(peak ground velocity in the first T seconds of P) + b · log10(distance) + c
M_quick   = the median over the stations that picked
```

**Why so simple.** It runs on very little data, it has to be fast, and it's always checked by the full
model about 20 seconds later. A median over stations ignores one bad station.

Two versions exist (section 9.2): **Standard** uses 4 s with full instrument correction; **Fast** uses 2 s
with a rougher conversion. Typical error 0.24 magnitude units (Standard).

---

## 8. The live engine, step by step

**Where.** `scripts/live_watch.py` (the daemon: connects to the stream, sends pushes, writes logs) is a thin
shell around `src/eq/pipeline.py` (the engine: every decision). The API server starts the daemon and restarts
it if it ever exits.

**1. Buffer.** Each station keeps its last 300 seconds of three-direction data in memory.

**2. Quality gate.** Before scoring, a window is rejected if it looks broken: too many exact zeros (a gap
filled in), a flat run longer than 0.5 s (stuck sensor), clipping at the instrument's limit, or a lone
spike (glitch). This stops broken hardware from looking like a quake.

**3. Detect.** Every 2 s, each station's newest 30 s window goes through the detector. A score of **0.6** or
more triggers a P pick. A pick with SNR under 3 is dropped.

**4. Station rest.** After a pick, that station isn't picked again for 45 s, so the S wave and the tail
("coda") of the same quake aren't mistaken for new quakes.

**5. Locate.** With picks from 3+ stations in the last 90 s, a **grid search** tries every point on a map grid
(first every 0.05°, then every 0.01° near the best spot), assumes 8 km depth, and asks: if the quake were
here, when would each station have felt it? The point whose predicted arrival times best match the picks
wins. Predicted times come from a simple model of how fast P waves travel through the crust, plus a
correction table learned from 31,427 real training picks.

**6. Confirm.** A location is **CONFIRMED** only if all three hold:
- at least **3 picks** fit one point with a timing error (RMS) of 1.5 s or less;
- at most **1** working station that's *closer* to the quake stayed silent;
- the nearest station that picked is within 120 km.

The second rule is the clever one. With exactly 3 stations, the math can *always* find a point that fits
perfectly, so a good fit alone proves nothing. But a real quake reaches nearer stations first. If closer
stations heard nothing, it's probably three unrelated bits of noise lining up by chance.

Anything with only 1–2 stations, or no consistent fit, is **TENTATIVE**: logged, never pushed.

**7. Echo window.** A new location within 30 s and 100 km of a quake already declared is treated as that
quake's later waves, not a new quake.

**8. Quick check.** Shortly after confirmation (2 s or 4 s of P wave, plus a 6 s margin for Standard), the
quick size is computed for both speeds.

**9. Full size.** Once the nearest stations have 25 s of data after the P wave, the size ensemble runs on
every working station within 200 km.

**10. Decide and push** (next section).

**11. Log.** Every declaration goes to `data/processed/events.jsonl` (one JSON object per line): time,
location, stations, picks, fit quality, both sizes and their timing, how many devices were alerted. Every
30 s the daemon writes each station's up/down status to `live_status.json`, which the website shows.

**Technology.** Python, **NumPy** for the signal math, **SciPy** for filters, **PyTorch** on the CPU for the
two networks, **ObsPy** for the stream and instrument responses.

---

## 9. Alerts

### 9.1 Subscribing to stations, not a location

**What.** In the app, a user follows a **region** (which selects all its stations), and can turn single
stations off. The server stores only `{push token, station codes, alert speed}`.
**Why.** Privacy. The server never knows where anyone lives. "Use my location" only runs on the phone to pick
the nearest region.
**Who gets an alert.** Every device following any station within **150 km** of the quake, one message per stage.
The text gives the distance from the quake to that device's nearest followed station.

### 9.2 Two stages, two speeds

| Stage | When | Message |
|---|---|---|
| **Provisional** | Confirmed, and the quick check says M3+ | "Earthquake detected (region), confirming size" |
| **Confirmation** | The full size model says M ≥ 3.0 | "M3.4 earthquake confirmed (region)", with distance and expected shaking |
| **Retraction** | A provisional went out but the full size is under 3.0 | "Update: smaller quake … you can disregard the earlier alert" |

All stages for one quake carry the same Android notification tag (`quake-<id>`), so a later message
**replaces** the earlier one instead of stacking.

**Why two stages.** Speed and accuracy pull in opposite directions. The provisional message buys ~20 seconds;
the confirmation fixes the size.

**Alert speed, chosen per device.**
- **Standard** (default): 4 s of P wave, full instrument correction. ~31 s after the quake starts.
- **Fast**: 2 s of P wave, rougher conversion. ~25 s, but a rougher size and more retractions.

These were chosen by replaying 20 days with five variants. "Alert as soon as it's located, before any size"
was rejected: about 7 alerts a day, nearly all retracted.

### 9.3 How the push is delivered

**Technology.** **Firebase Cloud Messaging (FCM)**, Google's free push service, through its HTTP v1 API
(`scripts/push_fcm.py`, authenticated with a service account via the `google-auth` library).

Two kinds of push:
- **Normal**: the server writes the text; Android shows it. Works on every app version.
- **Data-only**: for app versions with native shaking code (they register `caps: ["local_text"]`), the push
  carries just the quake's numbers. The app's own Java code then writes the notification, including the
  shaking at the user's home (section 10).

**Safety switch.** Pushes only go out when `PUSH_ENABLED=1` is set on the server. With it off (**shadow mode**),
everything else runs and logs as normal. Every pipeline change runs in shadow mode first. Pushes were turned
on 2026-10-09 after four days of shadow mode.

---

## 10. Shaking at your home

**What.** For every quake (the live alert and every past quake in the list), the app estimates the intensity
at the user's saved home: for example "Light shaking likely at Pasadena (MMI IV, 34 km)."

**How, in four steps** (`src/eq/shaking.py`):
1. **Ground-motion equation.** Peak ground velocity at a place from the magnitude, the distance and the
   ground type. Its five coefficients were fitted on the project's own 25,526 training station recordings.
2. **Ground type (Vs30).** Soft ground (low Vs30, the speed of shear waves in the top 30 m) shakes harder than
   rock. Values come from the USGS global Vs30 map, cropped to SoCal and shipped with the app
   (`vs30_socal.json`).
3. **Event term** (live quakes). Some quakes shake harder or softer than average. After sizing, the system
   compares the shaking its stations actually recorded with the equation and carries that correction along.
4. **Velocity → intensity.** A published conversion (Worden et al., 2012), plus an offset calibrated on USGS
   **"Did You Feel It?"** reports (the public's own shaking reports): +0.76 levels normally, +0.43 when the
   event term is applied (the term already fixes part of the gap).

**How well.** Scored on 28 later quakes (1,892 report areas) it never saw: average error **0.42 levels**,
**94%** within one level. Without the "Did You Feel It?" offset the error was 0.68.

**Privacy.** The home is saved on the phone only. The same equations exist three times, all reading the same
coefficients from the server (`/api/shaking-model`) so they never disagree:
- **Python** on the server, for the push text (using the subscriber's nearest followed station, since the
  server doesn't know the home);
- **TypeScript** in the app (`app/src/shaking.ts`), for the quake list and quake page;
- **Java** in the Android notification service (`QuakeMessagingService`), for the alert itself.

A small detail that mattered: all three round half **up** (Python's built-in `round` doesn't, and once
disagreed with the app at MMI 2.5).

---

## 11. Proving it works

A high test score on windows doesn't prove a live alerting system can be trusted. The project uses four
layers of evidence.

### 11.1 Held-out test scores, with honest statistics

- **The right metrics for rare events.** Most windows contain no quake, so "accuracy" would look great for a
  model that always says no. Detection uses **ROC-AUC** and **MCC**; size uses **R²** and average error. Each
  is shown next to the **classic baseline** it has to beat.
- **95% confidence intervals** (`src/eq/stats.py`): bootstrap resampling, 2,000 times, **clustered by quake**.
  All the station windows of one quake move together in the resampling, because they aren't independent;
  treating them as independent would make the intervals look falsely tight.
- **Paired comparisons**: deep vs baseline on the same test items, so the difference has its own interval.
- **Seed study**: training 10 times from different random starts separates "luck of the training run" from
  "luck of the test set."

### 11.2 The replay test (the acceptance test)

**What.** `scripts/replay_archive.py` feeds **whole archived days** of continuous data from all 19 stations
through the exact live engine, as if they were happening now, then grades every declaration against the USGS
catalogue.

**Calibration vs testing.** The thresholds (trigger 0.6, pick SNR 3, fit 1.5 s, 3 stations, M3.0 push floor)
were tuned on separate **validation days** only. The test days were scored once, after everything was frozen.

**Chance baseline.** Southern California has so many small quakes that a random "detection" might land near
one by luck. So every precision number is shown next to the same declarations **shifted by one hour**. If
those still matched, the matches would mean nothing.

**Result: 80 held-out days** (2022–2026: 60 days with an M3+ quake, 20 random days):

| | Result |
|---|---|
| Push alerts | **145, every one a real quake.** 92% located within 60 km; the other 12 were real quakes outside the network, placed 63–145 km off. |
| Pushed sizes vs USGS | average error 0.12 |
| Confirmed events that were real | 86% on busy days, 79% on random days (chance: 4% / 0%) |
| False confirmations | ~7 a week, all below the push floor, so logged and never sent |
| Location error | median 3–3.6 km |
| M3+ quakes caught | **68%** overall; **83%** of isolated M3+ quakes when 3+ stations were online |

**Where it misses.** Mostly inside aftershock swarms, where a second quake arrives seconds after the first and
gets absorbed into it, and in the Imperial Valley / Salton Sea, where the second and third nearest stations are
70–100 km away.

**Swarm tuning.** Using validation swarm days only, the echo window was cut from 120 s to 30 s and the station
rest from 60 s to 45 s. Scored once on the 80 test days, M3+ catch went from 71% to 78% with no duplicate
alerts and almost no change in precision. Settings that caught even more were rejected because they added
false detections on quiet days.

### 11.3 Shadow mode, then live

After any change, the live system detects and logs without pushing. A nightly job then checks it.

### 11.4 Nightly crosscheck

**What.** `scripts/crosscheck_events.py` runs every night at 09:00 UTC (after USGS has finalized the previous
day) and grades the whole live log since go-live: confirmed, pushed and tentative events, each with its
one-hour chance baseline. Output: `data/processed/crosscheck_report.json`.
**Also live.** The website's "Biggest quakes" list marks each USGS quake as **caught**, **seen** (logged but not
confirmed) or **not caught** by matching it to the live log within 30 s and 60 km.

---

## 12. The server and hosting

### 12.1 The API — `scripts/server.py`

**What.** A small web server that the website and app talk to, and the supervisor of the live daemon.

| Route | Purpose |
|---|---|
| `/api/status` | Is the daemon running, which stations are up, are pushes on |
| `/api/stations` | The 19 stations |
| `/api/ca` | The biggest recent SoCal quakes from USGS, filtered to ones the system *could* catch, each marked caught / seen / missed |
| `/api/geocode` | City search for "find sensors near you" |
| `/api/shaking-model` | The shaking equation's coefficients (section 10) |
| `/api/health` | Model versions, metrics, drift, promotion history (section 14) |
| `/api/version` | Latest and minimum app versions (forces old apps to update) |
| `/api/register-push`, `/api/unregister-push` | Subscriptions |
| `/api/contact` | Relays a support message by email (nothing stored) |

**Technology.** Python's **built-in** `http.server` (no web framework), `urllib` for calling USGS and
**Nominatim** (OpenStreetMap's free geocoder, limited to California), `smtplib` for email. It starts the
daemon with `subprocess` and restarts it if it dies.
**Why no framework.** A handful of routes and low traffic. Fewer dependencies means less to break or patch on a
small server.

### 12.2 Storage: plain files, no database

Subscriptions (`push_tokens.json`), the event log (`events.jsonl`), station health (`live_status.json`),
drift features (daily CSVs) and configs (JSON). **Why:** one machine, a few writes a minute, easy to read and
back up by hand. A database would be one more service to run.

### 12.3 Hosting — total cost $0

| Piece | Technology | Why |
|---|---|---|
| Server | **Oracle Cloud Always-Free** ARM VM (Ampere A1, Ubuntu) | Free forever, enough CPU and RAM to run the models without a GPU |
| Domain | **DuckDNS** (`seismicsocal.duckdns.org`) | Free hostname |
| HTTPS + web server | **Caddy** | Gets and renews Let's Encrypt certificates automatically; serves the built site and forwards `/api/*` to the Python server in a few lines of config (`deploy/Caddyfile`) |
| Keeping it running | **systemd** services and timers (`deploy/`) | Starts everything on boot, restarts on crash, runs the nightly and daily jobs |
| Secrets | `.env` file (not in git) | Email credentials, `PUSH_ENABLED`; the Firebase key is a separate file |

### 12.4 Getting code and models onto the server

- **Code and site:** every push to the `main` branch runs CI (section 15); if it passes, GitHub Actions streams
  the code and the built website to the server over SSH and restarts the service.
- **Models** never go through git (too big, and they need to be checked). They ship by `scp`, or through the
  model registry (section 14). Either way, the server's file fingerprints (sha256) are compared with the PC's,
  so the server can't silently run an old model. (It once did.)

---

## 13. The website and the Android app

### 13.1 One codebase, two products

**Technology.** **React 18** with **TypeScript**, built by **Vite**. The same build becomes the Android app
through **Capacitor**, which wraps a web app in a native Android shell and gives it access to phone features
through plugins:
- `push-notifications`: get the device's FCM token and receive alerts;
- `geolocation`: "Use my location";
- `preferences`: save the home and the shaking model on the device.

**Why.** One set of screens for both web and phone, written once. A native-only feature (writing the
notification text) is a small bit of Java in `app/native/android/`.

### 13.2 What's on the site

1. **Live status**: a seismograph animation and a dot showing whether the live stream is connected.
2. **Detect → Size cards**: a two-step carousel in pipeline order. Each shows the model's held-out score next
   to the classic baseline with its 95% CI, and an "Evidence" panel with a figure (made by
   `scripts/make_figures.py` with **matplotlib**) and a technical rundown. Numbers come from
   `app/public/seismic.json`, which is regenerated from the models, so the site can't drift from reality.
3. **Coverage map** (`Coverage.tsx`): hand-built **SVG** from US Census outlines, no map library. Shows the
   stations and shades where 3+ stations (can alert) or 2 stations (logged only) are within 100 km. Zoom and pan
   with mouse, pinch or buttons; more cities and city boundaries appear as you zoom.
4. **Alert me near me** (app only): follow a region, pick the alert speed, subscribe.
5. **Biggest SoCal quakes**: day / week / month / year / all time, each marked caught / seen / not caught, with
   a "shaking at your home" line. Tapping one opens the **quake page** with the home-shaking estimate.
6. **Model health** (`/health`): which model versions are live, their metrics with CIs, a drift status per
   station, and the promotion history.

### 13.3 Design

- **Monochrome, light only**: black ink, gray body text, one black accent, filled black pills, 12 px cards.
  Headings in the **Literata** serif (self-hosted through Fontsource). The quiet chrome keeps attention on the
  evidence. Rules in `DESIGN.md`, audience and voice in `PRODUCT.md`.
- **Accessibility**: WCAG AA contrast, status never shown by color alone, reduced-motion support.
- **A layout detail with a reason**: width breakpoints use CSS container queries, not media queries. In the
  Android app the phone's font-size setting is applied as a page zoom, and media queries would still see the
  unzoomed width. Layouts hold down to 280 px.

### 13.4 Shipping the Android app

- `scripts/build_apk.sh` builds the APK from the web build. It's served from the site at `/app` (sideloaded, not
  on the Play Store).
- The app checks `/api/version`; if it's older than the minimum, it blocks and links to the download page.
- Older app versions that lack the native shaking code keep getting normal text pushes.

---

## 14. QuakeOps: keeping the models fresh and safe (MLOps)

New quakes happen every month, so the models should keep learning, but a new model must never reach
production unless it is provably at least as good. QuakeOps is that loop. Design: `QUAKEOPS_IMPLEMENTATION.md`.

| Job | Technology | What it does |
|---|---|---|
| **Track experiments** | **MLflow** | Every training run records its settings, git commit, dataset version, seeds, every metric with its CI, and the model file. `scripts/tracking.py` is the only file that touches MLflow; without a tracking address it does nothing, so everything still runs offline. |
| **Version models** | **MLflow Model Registry** (runs on the VM, behind Caddy password protection) | Each model has numbered versions. The live one is tagged `champion`, a candidate `challenger`. |
| **Monthly retrain** | **Dagster** (on the PC) → `scripts/retrain.py` | Add last month's data → train both models → score the champion on the challenger's test set → replay held-out days three ways → run the gate → promote. Every stage can resume after a crash. |
| **Promotion gate** | `retrain.py`, rules G1–G6 | A challenger is promoted only if it beats the classic baseline (paired CI above zero), isn't worse than the champion on data neither has seen, passes the replay with no false alerts, passes the tests, has clean lineage, and has a reason to switch (newer data or a proven gain). Every rule's result is logged; a rule that can't be checked is marked skipped, never quietly passed. |
| **Rollback** | `retrain.py rollback` | Moves `champion` back to an earlier version. |
| **Daily pull** | systemd timer on the VM → `tracking.py pull` | Records which version is champion. Installs a new one only if allowed (`QUAKEOPS_AUTO_DEPLOY=1` or by hand), checking its fingerprint. The daemon notices and restarts on the new model. |
| **Drift check** | **Evidently** → `scripts/drift_check.py` | The daemon logs three scale-free features of every station every 30 s (detector score, spikiness, high-frequency share). Each day, each station's live features are compared with its training noise. Status: ok / watch / drifting; an email goes out if a station drifts two days running. Catches a sensor going bad or a change in how data arrives. |
| **Email** | `smtplib` (`scripts/mailer.py`) | Promotions and drift alerts reach the operator. |

**Status (late Oct 2026).** Tracking, registry, daily pull, drift check and the health page are live. The
retrain-and-gate job exists and was dry-run, but no full monthly retrain has run yet.

---

## 15. Quality checks

| Check | Technology | Catches |
|---|---|---|
| Unit tests (~30) | **pytest** (`tests/`) | Station list, picker and locator, pipeline rules (confirm / tentative / echo / push decisions), shaking math, statistics, models able to learn one batch |
| Daemon self-test | `live_watch.py --selftest` | The decision logic on synthetic picks (locate, 3-station confirm, tentative, push floor, who gets the message); no network or models needed |
| Lint | **ruff** | Python mistakes and unused code |
| Type check + build | **TypeScript** + Vite | Frontend errors |
| All of the above on every change | **GitHub Actions** (`.github/workflows/ci.yml`) | Runs on every pull request and push; a push to `main` deploys only if it passes |

---

## 16. Where the project came from

It started as an attempt to **forecast** quakes a week ahead from changes in Earth's magnetic field
(INTERMAGNET observatory data). On real data the idea failed: a standard test (superposed epoch analysis) gave
p = 0.83 and the forecast scored at chance, which matches the scientific literature. The null result was kept
on record and the forecasting code was removed.

The same machine-learning toolkit (CNNs, graph networks, Transformers) was then pointed at a problem where it
genuinely works: reading seismic waveforms. That's this project.

---

## 17. Honest limits

- **Not a warning.** Alerts arrive 25–55 s after a quake starts, usually after the shaking has reached you.
- **Coverage is uneven.** Strongest where 3+ stations are within ~100 km (LA basin, Inland Empire, Mojave,
  Ridgecrest, Kern). Quakes outside the network (north of the network, south of the border) are located from
  stations all on one side and can be tens of km off.
- **Swarms.** About 60% of M3+ quakes inside rapid sequences are caught, vs 83% of isolated ones.
- **Simple location.** Fixed 8 km depth and a simple one-layer speed model.
- **Small quakes.** Below M2 is outside the size model's training range; those read a little high (still below
  the alert floor).
- **Stations come and go** on the public relay (one station, ARV, has been down since ~Oct 20, 2026). The
  system works with whichever stations remain.
- **Shaking estimates** are for a ~10 km area, from magnitude, distance and ground type. The error at a single
  house is larger than the 0.42-level average.

---

## 18. Technology cheat sheet

| Technology | Used for | Why this one |
|---|---|---|
| **Python** | Everything on the PC and server | The language of scientific computing and seismology tools |
| **PyTorch** (+ CUDA) | Building, training and running the neural networks | Flexible for custom models like the station graph; trains on the RTX 4060, runs on a CPU |
| **ObsPy** | Downloading waveforms and catalogues (FDSN), instrument correction, the live SeedLink stream | The standard Python seismology library |
| **NumPy / SciPy** | Signal math, filters, dataset storage (`.npz`) | Fast array math; SciPy has the filter design |
| **scikit-learn** | AUC, MCC and R² scoring | Standard, trusted metric implementations |
| **pandas** | Catalogue and log tables | Tabular data |
| **matplotlib** | Evidence figures on the site | Standard plotting |
| **USGS FDSN / SCEDC** | The catalogue (labels) and archived recordings | Authoritative, free sources |
| **SeedLink** (EarthScope relay) | Live station data | The standard real-time seismic protocol, free |
| **Firebase Cloud Messaging** | Push notifications | Free, the standard way to push to Android |
| **google-auth** | Signing in to FCM with a service account | Google's own auth library |
| **Nominatim** | City search | Free OpenStreetMap geocoder |
| **React + TypeScript + Vite** | The website | Component UI, type safety, fast builds |
| **Capacitor** | Turning the website into the Android app | One codebase for web and phone |
| **Java** (Android) | Writing the notification with home shaking | Runs when the app is closed |
| **Literata / Fontsource** | Heading font, self-hosted | No third-party font requests |
| **Oracle Cloud Always-Free** | The server | Free ARM VM with enough power |
| **Caddy** | HTTPS, static site, `/api` forwarding | Automatic certificates, tiny config |
| **DuckDNS** | The domain name | Free |
| **systemd** | Running and restarting services, scheduled jobs | Built into Ubuntu |
| **MLflow** | Experiment tracking and model registry | Standard MLOps tool, self-hostable for free |
| **Dagster** | Monthly retrain pipeline | Resumable, visible stages |
| **Evidently** | Drift detection | Ready-made statistical drift tests and HTML reports |
| **GitHub Actions** | CI tests and automatic deploy | Free, built into GitHub |
| **pytest / ruff** | Tests and lint | Standard Python tooling |

---

## 19. Glossary

- **AIC picker**: a statistical method that finds where a signal's character changes; used to sharpen the P
  arrival time.
- **AUC (ROC-AUC)**: the chance the model scores a random quake window higher than a random noise window. 1.0 is
  perfect, 0.5 is guessing.
- **Baseline**: the classic, non-deep-learning method the model has to beat (STA/LTA for detection,
  amplitude + distance for size).
- **Bootstrap CI**: an uncertainty range made by re-scoring on many random resamples of the test set.
- **Champion / challenger**: the live model version / a candidate trying to replace it.
- **Chance baseline**: the same detections shifted one hour; shows how many would match a real quake by luck.
- **Chronological split**: training on older data, testing on newer, never mixing them at random.
- **CNN**: a neural network that learns local patterns by sliding small filters over the data.
- **Coda**: the long tail of shaking after a quake's main waves.
- **DYFI ("Did You Feel It?")**: USGS's public shaking reports.
- **Drift**: live data slowly becoming different from training data (a failing sensor, a new noise source).
- **Ensemble**: several copies of a model averaged together; their disagreement is the uncertainty.
- **Event term**: a per-quake correction for shaking harder or softer than average.
- **FDSN**: the standard web API for seismic data centres.
- **GNN (graph neural network)**: a network that passes information between connected points, here
  neighbouring stations.
- **Hard negative**: a non-quake that fooled an earlier system, used as a training example.
- **MAE**: mean absolute error, the average size of the mistake.
- **MCC**: a single score for yes/no predictions that stays honest when one class is rare (1 = perfect,
  0 = chance).
- **MMI**: Modified Mercalli Intensity, the shaking level at a place (I–X).
- **P pick**: the time the P wave arrives at a station.
- **PGV**: peak ground velocity, the strongest ground motion at a place.
- **R²**: how much of the variation in true magnitudes the model explains (1.0 = all of it).
- **Replay**: running the live engine over archived days as if they were happening now.
- **RMS misfit**: how far, on average, the picks are from the times predicted by a location.
- **SeedLink**: the real-time protocol for streaming seismic data.
- **Shadow mode**: the live system running and logging without sending pushes.
- **SNR**: signal-to-noise ratio, how far the signal stands above the background.
- **STA/LTA**: short-term average over long-term average energy, the classic quake trigger.
- **TENTATIVE / CONFIRMED**: a detection from 1–2 stations (logged only) / 3+ stations that fit one location
  (can alert).
- **Transformer**: a neural network that relates every part of a sequence to every other part (attention).
- **Vs30**: how fast shear waves travel in the top 30 m of ground; low = soft ground = stronger shaking.

---

## 20. Where to look in the code

| If you want to see… | Open |
|---|---|
| The station list | `src/eq/network.py` |
| The live engine (detect → locate → size → decide) | `src/eq/pipeline.py` |
| The picker and locator | `src/eq/locate.py` |
| The neural networks | `src/eq/models.py` |
| The shaking estimate | `src/eq/shaking.py` (+ `app/src/shaking.ts`, `app/native/android/QuakeMessagingService.java`) |
| Confidence intervals | `src/eq/stats.py` |
| Building the datasets | `scripts/build_dataset.py` |
| Training | `scripts/demo_detect.py`, `scripts/demo_magnitude.py` |
| The acceptance test | `scripts/replay_archive.py` |
| The live daemon and pushes | `scripts/live_watch.py`, `scripts/push_fcm.py` |
| The API | `scripts/server.py` |
| QuakeOps | `scripts/retrain.py`, `scripts/tracking.py`, `scripts/quakeops_dagster.py`, `scripts/drift_check.py` |
| The website and app | `app/src/App.tsx`, `app/src/Coverage.tsx` |
| Server setup | `deploy/`, `DEPLOY.md` |
