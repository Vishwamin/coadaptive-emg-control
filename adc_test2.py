from adc_test import *

model = PPO.load("ppo_elbow")

print("1) Does the 2-bit channel actually distort the signal?")
ch2, ch12 = ADCChannel(2), ADCChannel(12)
for a in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]:
    d2  = np.mean([ch2.decode(np.full(6, a))[0] for _ in range(20)])
    d12 = np.mean([ch12.decode(np.full(6, a))[0] for _ in range(20)])
    print(f"true {a:.2f}   2-bit decoded {d2:.2f}   12-bit decoded {d12:.2f}")

print("\n2) Front-end range sweep: 8-bit ADC, vary full-scale range (FSR)")
print("FSR     LSB     success")
for fsr in [0.25, 0.5, 1, 2, 4, 16, 64, 256]:
    s = evaluate(model, ADCChannel(8, fsr=fsr), n_episodes=20)
    print(f"{fsr:6.2f}  {2*fsr/256:.3f}   {s:.2f}")