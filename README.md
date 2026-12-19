# Signal-Chain and Feedback-Stability Analysis of Simulated Myoelectric Control

A simulation study of the EMG signal chain and of what happens when a prosthesis
user and an adaptive decoder both try to correct the same error. A trained RL
policy supplies the user's intended muscle activations; the analysis is about
the instrumentation chain, adaptive filtering and loop stability.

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
  gain (step drop to 40-70% at t=30, plus slow drift), `c` is the human's effort
  (delayed LMS update) and `g_d` is the decoder's gain estimate (LMS update).
  The normalized variant (NLMS) divides each update by `eps + a^2`.
- **Metrics:** success rate, and gain error `sum(a*|G-1|)/sum(a)`
  (0 = perfect compensation).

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

## Demo
`demo.mp4`: the same arm and targets with stable NLMS (rate 0.6) vs. plain LMS
(rate 10), with net gain G plotted underneath. The arm motion looks similar in both,
while G does not, which is the point of finding 2.

## Limitations
- Simulated human (an LMS model), not human subjects; no real EMG data.
- EMG modeled as white noise; real EMG is non-stationary and correlated across muscles.
- Three trained policies, 8-20 episodes per point; success has coarse resolution
  (steps of 0.05 at 20 episodes).
- The stability analysis is linearized and covers the even delays checked; clipping
  and noise in the simulation are not in the model.
- ADC experiment: threshold not resolved; dither explanation untested.

## Future work
- Real EMG: public datasets (e.g. NinaPro) or a MyoWare sensor with an ESP32 ADC.
- Test whether the best adaptation rate changes with drift speed, and only then
  consider an RL agent that learns the rate online.
- Signal-level metrics (decoded vs. true activation) alongside task success.

## Reproduce
```
pip install myosuite stable-baselines3 matplotlib scipy numpy imageio imageio-ffmpeg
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
python make_demo.py       # demo.mp4
```