from coadapt import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

def trace(model, eta, norm, delay=2, seed=3):
    env = gym.make(ENV_ID); lo, hi = env.action_space.low, env.action_space.high
    k = len(lo); rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    g, c, gh = np.ones(k), np.ones(k), np.ones(k)
    buf = deque([np.zeros(k)] * delay); Gs = []; done = False; t = 0
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        ai = np.clip((a - lo) / (hi - lo), 0, 1)
        if t == 30: g = g * rng.uniform(0.4, 0.7, k)
        g = g * np.exp(0.005 * rng.standard_normal(k))
        applied = np.clip(g * (c * ai) / gh, 0, 1)
        e = ai - applied
        step = e * ai / (0.05 + ai**2) if norm else e * ai
        buf.append(step)
        c = np.clip(c + eta * buf.popleft(), 0.2, 5)
        gh = np.clip(gh - eta * step, 0.2, 3)
        Gs.append(np.average(g * c / gh, weights=ai + 1e-6))
        obs, r, term, trunc, info = env.step(lo + applied * (hi - lo))
        done = term or trunc; t += 1
    env.close()
    return Gs

model = PPO.load("ppo_elbow")
runs = [("LMS, rate 1 (stable)", 1, False),
        ("LMS, rate 10 (unstable)", 10, False),
        ("NLMS, rate 0.6 (stable)", 0.6, True)]
plt.figure(figsize=(7, 4))
for name, eta, norm in runs:
    plt.plot(trace(model, eta, norm), label=name)
plt.axhline(1, color="gray", ls="--", label="perfect (G = 1)")
plt.axvline(30, color="red", ls=":", label="electrode shift")
plt.xlabel("Control step"); plt.ylabel("Net gain G")
plt.title("One episode: recovery after electrode shift")
plt.legend(); plt.tight_layout(); plt.savefig("trace.png", dpi=200)
print("saved trace.png")