# Co-adaptive EMG control: stability of human-decoder learning

A simulation study of what happens when a prosthesis user and an adaptive
decoder both try to correct the same error.

## Problem
In myoelectric prostheses, electrode shift and skin changes weaken the limb's
response. The user compensates by pushing harder, and the decoder compensates by
raising its gain. Both react to the same error signal, so the two learners can
interact badly.

## Method
- **Plant:** MyoSuite `myoElbowPose1D6MRandom-v0` (MuJoCo, 6 muscles).
- **Reference policy:** PPO (Stable-Baselines3), 200k steps, standing in for user intent.
- **EMG channel:** muscle signal as activation-scaled white noise, plus sensor noise
  and optional 50 Hz mains hum; 4th-order Butterworth bandpass (20-450 Hz),
  50 Hz notch, RMS envelope, gain calibration.
- **Co-adaptation:** per-muscle gain `G = g*c/g_hat`, where `g` is electrode gain
  (a step drop to 40-70% at t=30, plus slow drift), `c` is the human's effort
  (delayed LMS update), and `g_hat` is the decoder's estimate (LMS update).
  The normalized variant (NLMS) divides each update by `eps + a^2`.
- **Metrics:** success rate and gain error `sum(a*|G-1|)/sum(a)`
  (0 = perfect compensation).

## Results

**1. EMG noise causes a bias collapse, and calibration fixes it.**
RMS of a noisy signal reads high even at rest. Success fell from 0.93 (ideal) to
0.17 at noise level 1.0, and to 0.20 with 50 Hz hum and no notch (0.50 with notch).
Subtracting the measured rest noise floor restored 0.93 in all three cases.

**2. Success rate hides instability.**
Under electrode shift, success stayed around 0.87-0.93 while gain error rose
from 0.02 to 3.5 as adaptation rates increased. Gain error exposes instability
that the task metric does not.

**3. Plain LMS is unstable at high rates; NLMS gives a predictable limit.**
Mean ± std over 5 repeats of 8 episodes each (one trained policy):
LMS gain error 0.016 ± 0.001 (rate 1), 0.42 ± 0.05 (rate 5), 1.52 ± 0.16 (rate 10),
3.62 ± 0.07 (rate 20). NLMS reaches 0.013 ± 0.000 (mu 0.6), rises to 0.30 ± 0.014
at 1.5 and 0.44 ± 0.011 at 2. When tuned, NLMS is slightly better than LMS
(0.013 vs 0.016); its main advantage is a predictable safe range. The failure point is
consistent with two learners sharing one error signal (combined bound mu_h + mu_d < 2).

![stability](stability_seeds.png)

![trace](trace.png)

*Illustrative episode (seed 3). Net gain G (1 = perfect). LMS at rate 1 and NLMS at
rate 0.6 recover within ~10 steps after the electrode shift (step 30). LMS at rate 10
oscillates between ~0.4 and ~9 from the start of the episode, before the shift,
indicating self-sustained instability (period-2 oscillation), bounded only by gain clipping.*

## Limitations
- Simulated human (an LMS model), not human subjects; no real EMG data.
- EMG modeled as white noise; real EMG is non-stationary and correlated across muscles.
- One PPO policy and one seed; 10-30 episodes per point; no confidence intervals yet.
- Human reaction delay (2 vs 6 steps) made little difference here; its effect
  was not studied beyond that.
- The combined-rate bound is a heuristic consistent with the data, not a proof.

## Future work
- RL agent that learns the decoder's adaptation rate online.
- Multiple seeds with confidence intervals.
- Validation on real signals (NinaPro dataset or a MyoWare sensor).
- Stability analysis of the coupled system (loop gain with delay).

## Reproduce
```
pip install myosuite stable-baselines3 matplotlib scipy numpy
python train_ppo.py     # trains ppo_elbow.zip
python emg_chain.py     # noise / hum experiment
python fix_test.py      # calibration fix
python coadapt.py       # co-adaptation table
python stress.py        # high-rate stress test
python final_plot.py    # stability.png + results.csv
```
