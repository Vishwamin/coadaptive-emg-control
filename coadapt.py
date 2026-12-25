import numpy as np, gymnasium as gym, myosuite
from collections import deque
from stable_baselines3 import PPO
from train_ppo import ENV_ID

def run(model, eta_h, eta_d, delay=2, n_ep=30, norm=False, seed0=0, drift=0.005, obs_noise=0.0, shift=(0.4, 0.7), common=False):
    env = gym.make(ENV_ID); lo, hi = env.action_space.low, env.action_space.high
    k = len(lo); succ, gerr = [], []
    for ep in range(n_ep):
        rng = np.random.default_rng(ep + seed0)
        obs, _ = env.reset(seed=ep + seed0)
        g, c, gh = np.ones(k), np.ones(k), np.ones(k)
        buf = deque([np.zeros(k)] * delay); done, t = False, 0
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            ai = np.clip((a - lo) / (hi - lo), 0, 1)       # intended activation
            if t == 30: g = g * (rng.uniform(*shift) if common else rng.uniform(*shift, k))
            g = g * np.exp(drift * rng.standard_normal(k))  # slow drift
            applied = np.clip(g * (c * ai) / gh, 0, 1)
            e = ai - applied                                # error (intent - effect)
            if obs_noise: e = e + obs_noise * rng.standard_normal(k)
            step = e * ai / (0.05 + ai**2) if norm else e * ai
            buf.append(step)
            c = np.clip(c + eta_h * buf.popleft(), 0.2, 5)  # human, delayed
            gh = np.clip(gh - eta_d * step, 0.2, 3)         # decoder, immediate
            G = g * c / gh
            if ai.sum() > 0.1: gerr.append(np.sum(ai * abs(G - 1)) / ai.sum())
            obs, r, term, trunc, info = env.step(lo + applied * (hi - lo))
            done = term or trunc; t += 1
        succ.append(float(info.get('solved', 0)))
    env.close()
    return np.mean(succ), np.mean(gerr)

if __name__ == "__main__":
    model = PPO.load("ppo_elbow")
    conds = [("no adaptation",        0.0, 0.0),
             ("human only",           0.3, 0.0),
             ("decoder only",         0.0, 0.3),
             ("both, gentle",         0.3, 0.3),
             ("both, aggressive",     0.8, 0.8),
             ("both, very aggressive",1.5, 1.5)]
    print(f"{'condition':24s} success  gain-error")
    for name, eh, ed in conds:
        s, ge = run(model, eh, ed)
        print(f"{name:24s}  {s:.2f}     {ge:.2f}")
