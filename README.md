# Signal-Chain and Feedback-Stability Analysis of Simulated Myoelectric Control

A simulation study of the EMG signal chain and of what happens when a prosthesis
user and an adaptive decoder both try to correct the same error. A trained RL
policy supplies the user's intended muscle activations; the analysis is about the
instrumentation chain, adaptive filtering and loop stability. Model assumptions
were checked against real forearm EMG recordings (one participant, public dataset).

## Problem
In myoelectric prostheses, electrode shift and skin changes weaken the limb's
response. The user compensates by pushing harder, and the decoder compensates by
raising its gain. Both react to the same error signal, so the two learners can
interact badly.

## Method
- **Plant:** MyoSuite `myoElbowPose1D6MRandom-v0` (MuJoCo, 6 muscles).
- **Intent source:** PPO (Stable-Baselines3), 200k steps. Three independently
  trained policies were used for the multi-policy check.
- **EMG channel:** muscle signal as activation-scaled white noise, plus sensor
  noise and optional 50 Hz mains hum; 4th-order Butterworth bandpass (20-450 Hz),
  50 Hz notch, RMS envelope, rest-noise-floor calibration. Optional ADC model
  (quantization and clipping).
- **Co-adaptation:** per-muscle net gain `G = g*c/g_d`, where `g` is electrode
  gain (step change at t=30, plus slow drift), `c` is the human's effort (delayed
  LMS update) and `g_d` is the decoder's gain estimate (LMS update). The normalized
  variant (NLMS) divides each update by `eps + a^2`. Optional measurement noise on
  the error signal.
- **Metrics:** success rate, and gain error `sum(a*|G-1|)/sum(a)`
  (0 = perfect compensation).
- **Real-data check:** forearm sEMG from the GRABMyo dataset (see Data).

## Results

**1. EMG noise causes an RMS bias collapse; calibration fixes it.**
The RMS of a noisy signal reads high even at rest. Success fell from 0.93 (ideal)
to 0.17 at noise level 1.0, and to 0.20 with 50 Hz hum and no notch (0.50 with
notch). Subtracting the measured rest noise floor restored 0.93 in all three cases.

**2. Success rate hides instability.**
Under electrode shift, success stayed around 0.87-0.93 while gain error rose from
0.02 to 3.6 as adaptation rates increased. Gain error exposes instability that the
task metric does not.

**3. Plain LMS is unstable at high rates; NLMS gives a predictable limit.**
Mean ± std over 5 repeats of 8 episodes (one policy): LMS gain error 0.016 ± 0.001
(rate 1), 0.42 ± 0.05 (rate 5), 1.52 ± 0.16 (rate 10), 3.62 ± 0.07 (rate 20). NLMS
reaches 0.013 ± 0.000 (mu 0.6), 0.30 ± 0.014 at 1.5 and 0.44 ± 0.011 at 2. Tuned,
NLMS is slightly better than LMS (0.013 vs 0.016); its main advantage is a
predictable safe range.

Across three independently trained policies (each with ideal success 1.00,
10 episodes per setting): LMS rate 1 = 0.019 ± 0.001, LMS rate 10 = 1.31 ± 0.18,
NLMS mu 0.6 = 0.013 ± 0.000, NLMS mu 2 = 0.41 ± 0.02. The result does not depend
on one particular policy.

![stability](stability_seeds.png)

![trace](trace.png)

*Illustrative episode (seed 3). Net gain G (1 = perfect). LMS at rate 1 and NLMS at
rate 0.6 recover within ~10 steps after the electrode shift (step 30). LMS at rate 10
oscillates between ~0.4 and ~9 from the start of the episode, before the shift,
indicating self-sustained instability (period-2 oscillation), bounded only by gain
clipping.*

**4. The stability boundary follows from the loop's characteristic polynomial.**
Linearizing around G = 1 gives `dG[n+1] = (1 - mu_d) dG[n] - mu_h dG[n-D]`, so
`z^(D+1) - (1 - mu_d) z^D + mu_h = 0` must have all roots inside the unit circle.
For equal rates the limit is mu = 1 per learner (delays 0, 2 and 6 checked), which
matches where measured NLMS error begins to rise. The root at z = -1 also accounts
for the period-2 oscillation. This is a linearized model: the match is consistent
with the theory, not a proof, and measured error saturates because gains are clipped.

![theory](theory_vs_experiment.png)

**5. ADC full-scale range limits decoding; resolution barely does.**
With an 8-bit ADC, success was 0.10 / 0.30 at full-scale range 0.25 / 0.5
(clipping removes headroom) and 0.90 from 1.0 upward. Resolution from 12 down to
2 bits left success at 0.90: a 2-bit converter has a dead zone (weak contractions
read 0), but the closed loop compensates. 20 episodes per point; the threshold
between 0.5 and 1.0 was not resolved. Untested hypothesis: the muscle signal's own
randomness acts as dither.

**6. With noisy error measurements the best adaptation rate is low and nearly
insensitive to drift speed.**
Adding measurement noise (0.1) to the error signal gives a U-shaped error curve
versus NLMS rate (lag at low mu, noise-chasing at high mu); the best mu is 0.1-0.2,
versus 0.3-0.6 without noise. Across a 40x range of electrode drift speed
(0.002-0.08 per step) the best mu moved only from 0.1 to 0.2, and a fixed mu = 0.2
stayed within ~10% of the best rate in every condition tested. This argues against a
learned rate-tuner in this setup. Coarse grid, one seed, 8 episodes per cell, one
noise level. Hypothesis (untested): the optimal rate follows the steady-state Kalman
gain, which depends on the drift-to-noise ratio.

**7. Real EMG (GRABMyo, one participant, 3 sessions) vs. model assumptions.**
The real spectrum is band-limited (energy mainly 20-150 Hz, decaying above) rather
than white as modeled, and the recording already shows a narrow notch near 60 Hz,
consistent with a North American grid; a notch must match the local mains frequency
(50 Hz in India). Active/rest RMS ratios were 2.1-3.3x (6.3-10.3 dB), corresponding
roughly to sigma = 0.3-0.5 in the simulated noise model (a rough mapping, since real
rest includes amplifier noise). Session-to-session RMS gain for the same gesture rose
by a median of 1.55x (session 2) and 1.05x (session 3), with a narrow spread across
channels, unlike the assumed independent per-muscle drop to 0.4-0.7. Limitations: one
participant, uncontrolled effort, electrodes re-applied each session; the decoder was
not run on real EMG.

![real emg](real_emg.png)

**8. Direction of electrode gain change matters through actuator saturation.**
Using the direction and spread seen in the real recordings (a common rise of about
1.4-1.75x) alongside the original independent drop to 0.4-0.7x: with no adaptation,
gain error was 0.31-0.41 in all four cases, but success was lower for a drop
(0.53-0.73) than for a rise (0.87), consistent with a drop demanding activation above
its ceiling of 1 while a rise can be compensated by reducing drive. LMS (rate 1) and
NLMS (mu 0.6) reduced gain error to 0.01-0.05 in every case. 15 episodes per cell
(one episode = 0.07 in success), one policy; the saturation explanation was not
tested directly, and the linearized analysis in finding 4 does not capture it.

## Demo
`demo.mp4`: the same arm and targets with stable NLMS (rate 0.6) vs. plain LMS
(rate 10), with net gain G plotted underneath. The arm motion looks similar in both,
while G does not, which is the point of finding 2.

## Data
Real EMG from GRABMyo (PhysioNet), forearm channels of participant 1, sessions 1-3:
Pradhan, A., He, J. & Jiang, N. *Multi-day dataset of forearm and wrist
electromyogram for hand gesture recognition and biometrics.* Scientific Data 9, 733
(2022). https://doi.org/10.1038/s41597-022-01836-y. The data are not redistributed
here; `real_emg.py` downloads them from PhysioNet.

## Limitations
- Simulated human (an LMS model), not human subjects. Real EMG was used only to check
  model assumptions (one participant); the decoder was not run on real signals.
- The EMG model is white noise, whereas real EMG is band-limited, non-stationary and
  correlated across muscles.
- Three trained policies in finding 3, one policy elsewhere; 8-20 episodes per point
  (success has coarse resolution, steps of 0.05-0.07).
- The stability analysis is linearized and covers the even delays checked; clipping,
  saturation and noise in the simulation are not in the model.
- ADC experiment: threshold not resolved; dither explanation untested.
- Real-data check: one participant, uncontrolled effort, electrodes re-applied between
  sessions.

## Future work
- Run the decoder on real EMG with a task-level evaluation (more participants).
- Compare the optimal adaptation rate with a steady-state Kalman-gain prediction.
- Signal-level metrics (decoded vs. true activation) alongside task success.
- Hardware validation with a low-cost EMG sensor and an ESP32 ADC.

## Reproduce
```
pip install myosuite stable-baselines3 matplotlib scipy numpy imageio imageio-ffmpeg wfdb requests
python train_ppo.py       # trains ppo_elbow.zip
python emg_chain.py       # noise / hum experiment
python fix_test.py        # calibration fix
python coadapt.py         # co-adaptation table
python stress.py          # high-rate stress test
python final_plot.py      # first stability figure + results.csv
python seeds_plot.py      # stability_seeds.png + results_seeds.csv
python trace_plot.py      # trace.png
python multi_policy.py    # three independent policies
python theory_overlay.py  # theory_vs_experiment.png
python adc_test.py        # ADC resolution sweep
python adc_test2.py       # ADC range sweep
python drift_sweep.py     # best rate vs drift speed (drift_sweep.csv)
python shift_test.py      # direction of electrode gain change
python real_emg.py        # real EMG check (downloads ~100 MB) -> real_emg.png
python make_demo.py       # demo.mp4
```