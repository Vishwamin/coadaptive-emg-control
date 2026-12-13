from emg_chain import *

class EMGChannelCal(EMGChannel):
    def _rms(self, a):
        t = np.arange(N) / FS
        x = a * self.rng.standard_normal(N)
        x += self.noise * self.rng.standard_normal(N)
        x += self.mains * np.sin(2*np.pi*50*t + self.rng.uniform(0, 6.28))
        y = self._filter(x)[50:]
        return np.sqrt(np.mean(y**2)) / self.gain

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.floor = np.mean([self._rms(0.0) for _ in range(50)])  # rest calibration

    def decode(self, act):
        out = [np.sqrt(max(self._rms(a)**2 - self.floor**2, 0)) for a in act]
        return np.clip(out, 0, 1)

if __name__ == "__main__":
    model = PPO.load("ppo_elbow")
    tests = [("noise 1.0, calibrated",        EMGChannelCal(1.0, 0.0)),
             ("hum+notch, calibrated",        EMGChannelCal(0.2, 1.0, use_notch=True)),
             ("hum no notch, calibrated",     EMGChannelCal(0.2, 1.0, use_notch=False))]
    for name, ch in tests:
        print(f"{name:26s} success = {evaluate(model, ch):.2f}")