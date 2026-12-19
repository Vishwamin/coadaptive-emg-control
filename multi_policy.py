import os, numpy as np, gymnasium as gym, myosuite
from stable_baselines3 import PPO
from train_ppo import ENV_ID
from coadapt import run
from emg_chain import evaluate as ideal_eval

SEEDS = [1, 2, 3]
CONFIGS = [("LMS rate 1", 1, False), ("LMS rate 10", 10, False),
           ("NLMS 0.6", 0.6, True), ("NLMS 2", 2, True)]

if __name__ == "__main__":
    for s in SEEDS:                       # train (skips ones already saved)
        if not os.path.exists(f"ppo_elbow_s{s}.zip"):
            m = PPO("MlpPolicy", gym.make(ENV_ID), seed=s, verbose=0)
            m.learn(total_timesteps=200_000)
            m.save(f"ppo_elbow_s{s}")
        print("policy", s, "ready", flush=True)

    results = {name: [] for name, _, _ in CONFIGS}
    for s in SEEDS:
        m = PPO.load(f"ppo_elbow_s{s}")
        print(f"policy {s}: ideal success = {ideal_eval(m, None):.2f}", flush=True)
        for name, r, norm in CONFIGS:
            ge = run(m, r, r, n_ep=10, norm=norm)[1]
            results[name].append(ge)
            print(f"   {name:12s} gain error = {ge:.3f}", flush=True)

    print("\nacross policies (mean +/- std):")
    for name, v in results.items():
        print(f"{name:12s} {np.mean(v):.3f} +/- {np.std(v):.3f}")