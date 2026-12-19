from emg_chain import *
from fix_test import EMGChannelCal

class ADCChannel(EMGChannelCal):
    def __init__(self, bits, noise=0.05, fsr=4.0, **kw):
        self.bits, self.fsr = bits, fsr
        super().__init__(noise, 0.0, **kw)

    def _rms(self, a):
        x = a * self.rng.standard_normal(N) + self.noise * self.rng.standard_normal(N)
        step = 2 * self.fsr / (2 ** self.bits)               # ADC step size (LSB)
        x = np.clip(np.round(x / step) * step, -self.fsr, self.fsr)   # quantize
        y = self._filter(x)[50:]
        return np.sqrt(np.mean(y ** 2)) / self.gain

if __name__ == "__main__":
    model = PPO.load("ppo_elbow")
    print("bits  LSB     success")
    for bits in [2, 3, 4, 6, 8, 12]:
        step = 8.0 / 2 ** bits
        s = evaluate(model, ADCChannel(bits), n_episodes=20)
        print(f"{bits:4d}  {step:.3f}   {s:.2f}")