import time, gymnasium as gym, myosuite
from stable_baselines3 import PPO
from train_ppo import ENV_ID

model = PPO.load("ppo_elbow_s1")          # or "ppo_elbow"
env = gym.make(ENV_ID)
for ep in range(5):
    obs, _ = env.reset(seed=ep)
    done = False
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(a)
        env.unwrapped.mj_render()         # opens the 3D window
        time.sleep(0.02)
        done = term or trunc
    print("episode", ep, "solved:", info.get("solved"))
env.close()