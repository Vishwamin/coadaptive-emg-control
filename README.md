# Co-adaptive EMG control: stability of human-decoder learning

Problem: In myoelectric prostheses, electrode drift weakens the limb's response.
The user compensates by pushing harder while the decoder raises its gain. Both
correct the same error.

Method: MyoSuite elbow model + PPO reference policy; EMG chain (bandpass 20-450 Hz,
50 Hz notch, RMS envelope); LMS/NLMS co-adaptation with delayed human response.

Findings:
1. High EMG noise dropped success from 0.93 to 0.17 via RMS bias; rest-noise-floor
   calibration restored 0.93.
2. Success rate stayed ~0.87-0.93 while gain error rose 0.02 -> 3.5, so success
   alone hides instability.
3. Plain LMS destabilizes above rate ~2-5. NLMS is stable up to ~1 per learner,
   consistent with a combined-rate limit (mu_h + mu_d < 2).

Limitations: simulated human (LMS model), single PPO policy, 10-30 episodes per
point, white-noise EMG model, no real signals.

Future work: RL-learned adaptation rates; validation with real EMG (MyoWare).
