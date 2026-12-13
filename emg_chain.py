import numpy as np, gymnasium as gym, myosuite
from scipy.signal import butter, iirnotch, sosfilt, tf2sos
from stable_baselines3 import PPO
from train_ppo import ENV_ID

FS, N = 2000, 200          # sample rate (Hz), samples per control step (0.1 s)
BP = butter(4, [20, 450], btype='bandpass', fs=FS, output='sos')
nb, na = iirnotch(50, Q=30, fs=FS)   # 50 Hz mains (India)
NOTCH = tf2sos(nb, na)

class EMGChannel:
    def __init__(self, noise=0.0, mains=0.0, use_notch=True, seed=0):
        self.noise, self.mains, self.use_notch = noise, mains, use_notch
        self.rng = np.random.default_rng(seed)
        ref = self._filter(self.rng.standard_normal(20000))
        self.gain = ref[1000:].std()           # calibration: unit activation -> RMS

    def _filter(self, x):
        y = sosfilt(BP, x)
        return sosfilt(NOTCH, y) if self.use_notch else y

    def decode(self, act):                      # act: array in [0,1], one per muscle
        t = np.arange(N) / FS
        out = np.zeros_like(act)
        for i, a in enumerate(act):
            x = a * self.rng.standard_normal(N)                 # muscle signal
            x += self.noise * self.rng.standard_normal(N)       # sensor noise
            x += self.mains * np.sin(2*np.pi*50*t + self.rng.uniform(0, 6.28))
            y = self._filter(x)[50:]                            # drop filter start-up
            out[i] = np.sqrt(np.mean(y**2)) / self.gain         # RMS envelope
        return np.clip(out, 0, 1)

def evaluate(model, chan=None, n_episodes=30):
    env = gym.make(ENV_ID)
    lo, hi = env.action_space.low, env.action_space.high
    solved = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=ep)
        done = False
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            if chan is not None:
                act = np.clip((a - lo) / (hi - lo), 0, 1)   # to [0,1]
                a = lo + chan.decode(act) * (hi - lo)       # through EMG channel
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
        solved.append(float(info.get('solved', 0)))
    env.close()
    return np.mean(solved)

if __name__ == "__main__":
    model = PPO.load("ppo_elbow")
    conds = [("ideal (no channel)", None),
             ("clean EMG",          EMGChannel(0.0, 0.0)),
             ("noise 0.2",          EMGChannel(0.2, 0.0)),
             ("noise 0.5",          EMGChannel(0.5, 0.0)),
             ("noise 1.0",          EMGChannel(1.0, 0.0)),
             ("mains hum, NO notch",EMGChannel(0.2, 1.0, use_notch=False)),
             ("mains hum, notch ON",EMGChannel(0.2, 1.0, use_notch=True))]
    for name, ch in conds:
        print(f"{name:22s} success = {evaluate(model, ch):.2f}")