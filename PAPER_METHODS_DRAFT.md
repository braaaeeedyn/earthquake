Methods Section:

1) Experimental Setup (160 words, past active tense)

a) Statistics of experimental subjects’ demographic information that relates to the topic, such as age and sex, statement on ethical handling of subjects.

No human or animal subjects took part in this study. Our subjects were earthquakes listed in the U.S. Geological Survey (USGS) catalog for Southern California, organized into two datasets, one for each model. The detection dataset held 50,743 single-station windows, each a short stretch of recording from one station. Of these, 34,377 contained one of 8,238 earthquakes, at a median distance of 99 km from the station, and 14,304 contained only background noise; all were recorded between January 2000 and August 2026. The other 2,062 windows were hard negatives from September and October 2026, recordings in which an earlier version of our system had wrongly reported an earthquake. The magnitude dataset held 6,243 earthquakes from the same 2000 to 2026 period, ranging from magnitude 2.0 to 7.1 (written M2.0 to M7.1) with a median of M3.17. Of these, 1,799 fell below M3.0, 535 reached M4.0 and 35 reached M5.0. Their median depth below the surface was 6.5 km, with 90% lying between 0.7 and 16.1 km, and a median of five stations recorded each one, giving 37,474 station recordings in all.

We divided both datasets by date: the oldest 70% for training, the next 15% for validation, which we used to choose settings, and the newest 15% for testing. Training, validation and testing received 34,076, 7,302 and 7,303 earthquake and noise windows, plus 1,286, 379 and 397 hard negatives, and 4,370, 936 and 937 magnitude events. Every recording came from public archives. People took part only as subscribers to the alert app, and we built the app to keep their locations private: the phone itself computed how strongly a quake would shake the subscriber's home, while the server stored a push token, the stations each device followed and its chosen alert speed, and never a home location.

b) Discussion of hardware setup and safety procedures followed, discussion of tracking device hardware and software setup, discussion of controller software, discussion of data collection software.

Ground motion came from 19 broadband seismometers, instruments that record ground movement across a wide range of frequencies, operated by the Southern California Seismic Network (network code CI; Fig. 1A). Each station recorded 100 measurements per second, and the public EarthScope SeedLink server relayed those measurements to us as they arrived. For training data, a separate program on our own computer downloaded each past earthquake's recordings from the Southern California Earthquake Data Center (SCEDC) archive, one request per earthquake, and saved them locally. We trained the models on a desktop computer with an NVIDIA RTX 4060 graphics card (GPU). The live system ran on a free-tier Oracle Cloud virtual machine (Ampere A1, ARM64) that has no GPU, so both models ran on its ordinary processor (CPU) inside a background program, written in Python with the ObsPy seismology library [Beyreuther et al. 2010], that also collected and processed the incoming data. As a safety step, we first ran that program in shadow mode from 5 to 9 October 2026, when it logged every decision but sent no alerts. A single server setting could still switch alerts off without stopping detection. Publicly, we presented the system as a research demonstration, not an official warning service.

2) Experimental Protocol (350 words, past active tense)

a) Discussion on hardware, discussion on the purpose of the study, discussion on how controller software coordinated the hardware with the data collection, focus on overcoming temporal issues such as rate of collection.

We tested whether models trained only on past recordings could detect, locate and measure earthquakes from a live data stream within tens of seconds of the moment each quake began. The first of two timing problems was delay: measurements reached our server 2 to 5 s after the ground moved, and the delay differed from station to station, so the server's own clock could not tell us when anything had happened. The program therefore ordered every step by the time stamped on each measurement when it was recorded, which we call data time, and kept the latest 300 s of recording from each station in memory. Because no decision depended on when the data happened to arrive, feeding an archived day through the same program reproduced the decisions the live system would have made, and that is how we tested the deployed system offline.

The second problem was sampling rate, the number of measurements a station takes each second. Recordings in the SCEDC archive from before about 2010 hold 40 measurements per second, while the live stream delivers 100. A recording can only capture vibrations up to half its sampling rate, so the older recordings contain nothing faster than 20 vibrations per second (20 Hz), whereas the live data reach 50 Hz. Left alone, old and new recordings would look different to a model for reasons that have nothing to do with earthquakes. We therefore converted every recording to 100 measurements per second and then removed all vibration faster than 18 Hz from training and live data alike, a cutoff just below the 20 Hz limit of the old recordings, so that every recording the models saw covered the same range of frequencies. The filter we used is causal, meaning each output value depends only on the current and earlier measurements. A filter that also looked at later measurements could smear the start of an earthquake backward in time and make its first wave appear to arrive early, which would throw off the arrival times the system uses to locate quakes.

b) Description of a typical experiment including hardware settings and timing details, and how the subject was managed (given rest breaks) between experimental trials.

Fig. 2 follows one earthquake through the system. An earthquake sends out two main kinds of waves: a faster P wave, which arrives first, and a slower, usually stronger S wave. Every second of data time the program checked for new data, and every 2 s it passed the most recent 30 s of vertical motion from each station to the detection model, which returned the probability that the window contained an earthquake. When that probability reached 0.6, a picking routine marked the exact arrival time of the P wave (the pick), and we kept the pick if the wave stood out from the background noise by a signal-to-noise ratio (SNR) of at least 3. Once three or more stations had picks within 90 s of each other, the program searched a grid of possible locations, all assumed to lie 8 km deep, for the one whose predicted arrival times best matched the picks: first in steps of 0.05° (about 5 km) across the region from 31.8 to 37.0°N and 113.8 to 121.6°W, then in 0.01° steps around the best point, dropping picks that fit poorly.

Three arrival times are exactly enough to solve for three unknowns (latitude, longitude and the moment the quake began), so three picks caused by unrelated noise can also fit some location perfectly. A good fit alone therefore proved little, and we confirmed an earthquake only when the average timing error (the root-mean-square residual) was at most 1.5 s, the closest picking station lay within 120 km of the epicenter (the point on the surface above the quake), and no more than one working station closer to that epicenter than the farthest picking station had stayed silent. A real earthquake reaches nearer stations first, so silence there means the picks were probably coincidental noise. Detections seen by only one or two stations stayed tentative and never reached subscribers. After each pick, a station could not be picked again for 45 s, so that its S wave and the trailing shaking that follows it (the coda) were not mistaken for a new earthquake, and any new solution within 30 s and 100 km of an earthquake already reported merged into it. Alerts went to every device that followed a station within 150 km of the epicenter.

Each confirmed earthquake received two size estimates, because the more accurate one needs about 20 s more data. The full magnitude model, an average of five separately trained networks (the ensemble; Section 3c), reads 30 s of motion in all three directions, from 5 s before the P wave to 25 s after it, at every station within 200 km. Converting a raw recording into true ground speed (removing the instrument's own response) needs another 6 s of data after each window, so this estimate began about 31 s after the P wave reached the third-nearest picking station. The quick check of Eq. (4) takes a single number from each station, the highest ground speed in the first 4 s of the P wave, and with the same 6 s margin it was ready about 10 s after the P wave arrived. Estimating size from the strength of the first few seconds of shaking is standard in earthquake early warning [CITE]. Speed cost accuracy: on the test data the quick check was off by 0.24 magnitude units on average, against 0.10 for the full model, and on the live stream it overestimated small quakes. We therefore used it only for a provisional alert, sent when it reached M3.04, a threshold chosen on validation data that let through 93% of test earthquakes of M3 or larger and 1.1% of those below M2.5. When the full model finished, the server sent a confirmation if the size was M3.0 or more and a retraction otherwise. Both messages carried the same tag as the provisional one, so the phone replaced the earlier notice instead of showing a second. Subscribers could choose a fast option instead, which read only the first 2 s of the P wave and used a simpler scaling in place of the full instrument correction and its 6 s wait. Its alerts arrived a few seconds sooner, at the cost of a larger average error (0.28), a 3.05 threshold that 6.2% of test quakes below M2.5 passed, and more retractions.

c) Statistics on how many trials subjects conducted, with total count of all trials stated.

We chose every threshold and setting on validation days, and no test day was used to fit anything. Ten validation days (7 to 13 September 2020 and 29 September to 1 October 2026) set the detection and confirmation thresholds. Twelve more validation days fell inside aftershock swarms, bursts of many quakes in quick succession such as the one after the 2019 Ridgecrest earthquake (7 to 11 July 2019), and they set how long a station rested after a pick and when two detections counted as one earthquake. As a first check we replayed 10 test days (18 to 24 August and 2 to 4 October 2026), then 80 more from April 2022 to August 2026: 60 chosen because an earthquake of M3 or larger struck inside the network's coverage and 20 picked at random. That 80-day run showed that most missed earthquakes fell inside swarms, which led to the swarm tuning on validation days, so we scored the same 80 days a second time with the new settings. In total, 112 different days went through replay. Offline, the test sets held 7,303 detection windows and 937 earthquakes, and the live system has run since 5 October 2026.

(A) Map of the 19 stations and all 6,243 earthquakes in the magnitude dataset. (B) A test-set M3.5 earthquake (23 August 2026) recorded at station MPM, 32 km away, with the P-wave pick, the 4 s quick-check window and the 30 s magnitude window marked.

3) Data Preparation (600 words, past active tense)

a) Discussion on data capturing hardware details, including positioning of markers, visibility. Discussion on manipulating values, with equations, to be usable.

A reproducible script chose the stations. It kept CI stations that streamed 100 Hz vertical data on the public relay, had recorded since 2010 or earlier and showed a median 2 to 8 Hz noise level of at most 10⁻⁷ m/s, measured at four times of day over several days. From those it added stations greedily to cover the 0.2° cells of M3+ seismicity (a cell counted once three stations lay within 100 km) and 15 population centers, never placing two stations within 40 km of each other, since neighboring sites can share local noise and falsely corroborate each other; the closest pair in the final network, IKP and SWS, sit 44 km apart (Fig. 1A). Stations sometimes dropped off the relay, so the silent-station test counted only stations with current data.

We removed the full instrument response from event records to obtain ground velocity (water level 60 dB) but only divided noise and hard-negative records by the sensor sensitivity, which matches how the daemon scales the live stream. We then resampled every trace to 100 Hz and low-passed it at 18 Hz, discarding traces with non-finite values, a dead vertical channel or more than 2% zero samples, the mark of gap fill. P onsets came from a causal 2 to 10 Hz band-pass, an STA/LTA trigger (0.5 s and 5 s windows) [Allen 1978] and an AIC refinement [Maeda 1985], and the same picker positioned training and live windows (Fig. 1B). Around each event we cut a long record from 32 s before to 36 s after the predicted P and searched for a pick within 6 s of the prediction. For location, and at stations without a usable pick, we predicted the first P arrival as the earlier of a direct crustal phase from 8 km depth and a Pn head wave,

t_P(Δ) = min( √(Δ² + h²) / v_g , Δ / v_n + τ ) + c(Δ),   (1)

with epicentral distance Δ in km, h = 8 km, v_g = 6.1 km/s, v_n = 7.9 km/s and τ = 6.0 s. The correction c(Δ) is the median residual per 10 km distance bin of 31,427 picks with SNR ≥ 5. Those picks came from every event in the dataset, test period included; c(Δ) enters only the locator and neither network, but replay location errors on test days are therefore not strictly held out.

b) Discussion on selecting statistically significant amounts of data and how data is used for training or testing.

From roughly 424,000 cataloged M ≥ 1.0 events, we kept every M ≥ 3.0 event with at least three stations within 200 km, capped at the 25 largest per 0.2° cell per month so that no single aftershock sequence dominated, and added 4,000 randomly drawn M2.0 to 3.0 events with a station within 100 km. We added them because the live detector confirms many M1.5 to 3 quakes, and in replay a magnitude network trained only on M3+ sized them all near M3, which would have sent felt-shaking alerts for unfelt quakes. An event entered the magnitude set when at least three of its station records survived quality control. Detection positives were picked windows (SNR ≥ 3) of M ≥ 3 events within 200 km and M2 to 3 events within 100 km, cut from 26 s before the pick to 30 s after it. Noise windows came from 900 random times spread over all hours of the day; at each station we kept a 45 s window only if no cataloged M ≥ 1 event lay within 150 km between 150 s before the window and 30 s after it, and no M ≥ 3 event lay within 500 km within 300 s. The hard negatives were 80 s windows ending 5 s after each false declaration by an earlier version of our daemon between 2 September and 5 October 2026, taken at the declaring stations and kept only when no cataloged quake explained them, so they held exactly the signals that earlier detector had mistaken for earthquakes.

We split the data chronologically, 70/15/15 by time, and never at random, because aftershocks of one mainshock share source, path and waveform character and a random split would leak them across the boundary. The hard negatives postdate all event data, so we split them by date: before 29 September for training, 29 September to 1 October for validation and 2 to 5 October 2026 for testing. Training data for both networks ended in July 2019, and testing began in August 2021 for magnitude and April 2022 for detection, 761 and 1,013 days after the last training example.

c) Discussion on model training including details on data structures and math functions used.

Each detector example was a 3,000-sample vertical window (30 s at 100 Hz), preprocessed as

x̃ = H₁(x − x̄) / σ_x,   (2)

where H₁ is a causal 1 Hz high-pass and σ_x is the window's standard deviation. The high-pass targets a confound in how we built the data. Event windows were response-corrected velocity, whereas noise windows, hard negatives and the live stream were sensitivity-scaled counts; for broadband sensors the two differ most below about 1 Hz, where a classifier could learn the preprocessing in place of the earthquake. They also differ above the 18 Hz low-pass, because deconvolving the response lifts the band near the Nyquist frequency, and in a post hoc check a gradient-boosted classifier told the pre-P noise of event windows from noise windows with an AUC of 0.91 (0.83 from band powers between 18 and 50 Hz alone). The trained detector did not exploit that difference (Section 3d), although a retrained one could. Four strided 1-D convolutions (kernel 7, stride 2, 16 to 64 channels) fed a two-layer, four-head Transformer encoder [Vaswani et al. 2017], whose mean-pooled output went to a linear head. We trained with Adam [Kingma and Ba 2015] (learning rate 10⁻³, weight decay 10⁻⁴, cosine schedule) for 12 epochs on batches of 256 windows, half earthquakes and half negatives, with a third of the negatives drawn from the hard set. Every batch placed the P onset uniformly between 1 and 25 s into the window, flipped polarity at random and cropped noise at random offsets. Of five seeds we kept the one with the best validation AUC, and the MCC threshold also came from validation windows.

The magnitude model separated waveform shape from amplitude. Each example was a dense 19 × 3 × 3,000 tensor of windows from 5 s before P to 25 s after, each scaled to unit peak, with a mask marking stations that had data. A per-station CNN of four strided convolutions therefore read only shape, while each station's standardized log₁₀ peak velocity and its log₁₀ epicentral distance joined the CNN embedding as node features of a graph with

A_ij = exp(−Δ_ij² / 2s²) for Δ_ij ≤ 150 km, 0 otherwise;   Â = D^(−1/2) A D^(−1/2),   (3)

where s = 50 km and D is the degree matrix. Two graph-convolution layers [Kipf and Welling 2017] and one masked four-head Transformer layer across stations preceded a masked mean-pool. Four network statistics (mean and maximum log peak velocity, mean and minimum log distance) joined the pooled vector before a two-layer regression head. We computed every normalizer from training events only and stored it in the checkpoint with the station list. We minimized mean squared error with Adam for 40 epochs on batches of 32 events and, to mimic live conditions, moved each epicenter by a random error of about 8 km, jittered picks by up to 0.5 s and kept either the nearest three or more stations or a random 80% of them. Five seeds formed the ensemble, and their spread gave the uncertainty. The quick check came from a least-squares fit to the picked station records of training events,

M_q = median_i ( a log₁₀ V_i + b log₁₀ Δ_i + c ),   (4)

where V_i is the peak three-component velocity in the first T seconds after P at station i. Validation data chose T = 4 s, which gave (a, b, c) = (0.709, 1.477, 4.026); the fast profile's 2 s fit gave (0.641, 1.354, 4.000).

d) Details on performance evaluation including accounting for issues with hardware and error estimations over sequences of data collected.

Because the classes were imbalanced, we scored detection with ROC-AUC and the Matthews correlation coefficient (MCC) [Matthews 1975] against STA/LTA on identical input, and magnitude with R² and mean absolute error against a linear regression on log amplitude and log distance fit to the same training events. Windows from one earthquake are not independent, so every 95% confidence interval came from a 2,000-resample bootstrap over whole events. In replay, a declaration counted as real when a cataloged M ≥ 1 event lay within 20 s and 60 km of its located origin, and we reported each precision beside a chance rate from the same declarations shifted by one hour. A data-quality gate rejected live and replay windows showing gap fill, a stuck or clipped sensor, or an isolated spike; archive days with stations offline stayed in the test, with catch rates reported separately for events with at least three stations online and for events inside aftershock sequences.

Test scores this high (detection AUC 0.9998) called for a search for leakage, so we audited the training pipeline before reporting them. Every window and event sat in exactly one split, and no windows from different splits overlapped in time at the same station or matched byte for byte. Only 1.2% of test earthquake windows correlated at 0.7 or more with a training window from the same station (lags within ±0.5 s), and removing them left the test AUC at 0.99984. Retraining on shuffled labels dropped the detector to test AUCs between 0.33 and 0.50 over three runs, against 0.998 with true labels in the same shortened run, and the magnitude network to R² = −0.04 against 0.90; a leak would have kept those scores high. Recomputing the normalizers, the detection threshold and the quick-check coefficients from training and validation data reproduced the shipped values, whereas a threshold tuned on test windows would have been 0.83 instead of 0.9987. For the processing confound of Section 3c, the detector scored 20 s of pre-P noise from event windows no higher than noise windows (AUC 0.47, 95% CI 0.46 to 0.48), removing everything above 16 Hz from both classes left its test AUC at 0.99983, and the same architecture trained directly to separate pre-P noise from noise windows reached only 0.52.

The training and validation boundary falls inside the 2019 Ridgecrest sequence, 21 h after the M7.1 for detection and 4 days after it for magnitude, so 296 validation quakes in the detection set (188 in the magnitude set) followed a training event within 30 days and 50 km. The validation scores behind seed and threshold choice are therefore slightly optimistic; the test periods begin years later and are unaffected. The magnitude network also gained most where it had seen nearby quakes: its MAE advantage over the baseline was 0.06 within 5 km of a training epicenter, where 86% of test events lie, and 0.03 at 5 to 15 km, so the reported R² describes quakes in source zones that were already active.

---

# Figure 1 options (caption target 85 words, present tense)

The template's Fig. 1 is (A) a photograph of the system and subject and (B) a graph of one hardware feature. The Methods text cites Fig. 1A as the station map and Fig. 1B as a picked record, which matches Option 1. Square brackets mark details to fill in.

## Option 1: Network map and one record (recommended)

Made: `paper/fig1_option1_network_and_record.png` (and .pdf), from `scripts/paper_figures.py`.

Fig. 1. Network geometry and an example record. (A) The 19 real-time broadband stations of the Southern California Seismic Network (triangles), spaced at least about 44 km apart, and the 6,243 events of the magnitude dataset (circles scaled by magnitude); the star marks the event in (B). (B) Ground velocity at MPM, 32 km from the held-out M3.5 event of 23 August 2026, after response removal and the 18 Hz low-pass. The dashed line marks the AIC-refined P pick, the dark band the 4 s quick-check window, and the light band the 30 s magnitude window.

## Option 2: The alert a subscriber receives

Panels: (A) a screenshot of a real alert on your phone with the home location blurred, the closest match to the template's "identity obscured" photo; (B) that event's timeline from the VM's `events.jsonl`.

Fig. 1. The alert as a subscriber receives it. (A) Android notification for the M[x.x] event of [date], with the subscriber's home location and device details obscured; the app computes the expected shaking at home on the device, so the server never receives that location. (B) The same event on a data-time axis, in seconds after origin: P picks at each triggering station, three-station confirmation, the provisional alert from the 4 s quick check, and the confirmed ensemble magnitude.

## Option 3: Station hardware and noise

Panels: (A) a public photo of an SCSN broadband station (check the license and credit it); (B) median 2 to 8 Hz noise per station. Needs the photo and a rerun of the noise measurement in `scripts/select_network.py`.

Fig. 1. Station hardware and noise. (A) A broadband station of the Southern California Seismic Network (photo: [credit]); the system reads three-component ground velocity at 100 samples/s from 19 such stations. (B) Median 2 to 8 Hz ground-velocity noise at each station, measured at four times of day, against the 10⁻⁷ m/s limit used in station selection (dashed line).

## Option 4: Live deployment and one station's detector output

Panels: (A) a screenshot of the public coverage map; (B) detector probability at one station around a held-out event. Needs a browser screenshot and a short script that re-scores the archive with `detector.pt`.

Fig. 1. Live deployment and single-station detector output. (A) Public coverage map of the 19 live stations. (B) Detector probability at station [code] over ten minutes around the M[x.x] event of [date], evaluated every 2 s on the most recent 30 s vertical window. The dashed line marks the 0.6 trigger threshold, the triangle the accepted P pick (SNR ≥ 3), and the shaded interval the 45 s refractory period that follows it.

## Option 5: Moveout across the network

Made: `paper/fig1_option5_moveout.png` (and .pdf), from `scripts/paper_figures.py`.

Fig. 1. Moveout across the network. (A) Epicenter of the held-out M4.2 event of 25 January 2024 near San Bernardino (star) and the 11 stations that recorded it within 200 km, shaded by P pick time; hollow triangles are stations without a record. The wave reaches nearer stations first, which the silent-station test exploits. (B) Vertical ground velocity at those stations, each normalized to its peak and ordered by epicentral distance, with the prediction of (1) (solid line) and the AIC-refined picks (ticks).

---

# Figure 2 options (caption target 50 words, present tense)

The template's Fig. 2 is a flow diagram that links hardware, subject, software and data with arrows. Methods B cites Fig. 2 for the live processing steps, which matches Option 1; Options 3 and 4 also fit.

## Option 1: Real-time processing chain (recommended)

Made: `paper/fig2_option1_realtime_chain.png`. Hardware, software and delivery lanes; Firebase Cloud Messaging (FCM) carries both alert stages to phones, and the event log records every declaration.

Fig. 2. Real-time processing chain. Seismic waves reach the 19 stations, whose 100 Hz streams pass through the EarthScope SeedLink relay to a cloud instance. Running on data time, the daemon detects, picks, associates and locates each event, estimates a quick and then a full magnitude, and alerts subscribers through Firebase Cloud Messaging.

## Option 2: Offline and online paths

Made: `paper/fig2_option2_offline_online.png`. Dashed lines join both lanes to the shared preprocessing code.

Fig. 2. Offline and online paths. Offline, USGS catalog events and SCEDC waveforms become training sets, model checkpoints and replay-calibrated thresholds. Online, the same preprocessing functions (P picker, detector input, 18 Hz low-pass) turn the live stream into detections, locations, magnitudes and alerts, so training and deployment see identical inputs.

## Option 3: Alert latency

Made: `paper/fig2_option3_alert_latency.png`, read directly from the 80-day replay `summary.json`.

Fig. 2. Alert latency on 80 replayed held-out days, in seconds after origin. Filled markers give medians on the 60 days with an M3+ event and hollow markers on 20 random days: provisional alerts at 22.5 to 28.1 s (fast) and 28.8 to 33.7 s (standard), confirmation alerts at 47.8 to 53.5 s. Live operation adds 2 to 5 s.

## Option 4: Association and alert logic

Made: `paper/fig2_option4_alert_logic.png` (single-column width).

Fig. 2. Association and alert logic. The daemon confirms an event when at least three picks fit one source (RMS ≤ 1.5 s), at most one nearer station stays silent, and the nearest pick lies within 120 km. A quick magnitude of 3.04 or more triggers a provisional alert; the ensemble magnitude then confirms or retracts it at M3.0.

## Option 5: Model update loop

Made: `paper/fig2_option5_update_loop.png`.

Fig. 2. Model update loop. Each month the workstation appends newly cataloged events, retrains both models and replays held-out days; a challenger replaces the champion only after passing six promotion rules on paired test data. Each day the server records the current champion and screens live station features for drift against the training noise.
