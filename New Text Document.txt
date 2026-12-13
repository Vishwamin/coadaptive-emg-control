import gymnasium as gym
import myosuite
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

ENV_ID = 'myoElbowPose1D6MRandom-v0'

def evaluate(model, n_episodes=20):
    env = gym.make(ENV_ID)
    rewards, solved = [], []
    for _ in range(n_episodes):
        obs, info = env.reset()
        done, total = False, 0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(action)
            total += r
            done = term or trunc
        rewards.append(total)
        solved.append(float(info.get('solved', 0)))
    env.close()
    return np.mean(rewards), np.mean(solved)

if __name__ == "__main__":
    env = Monitor(gym.make(ENV_ID), "ppo_log")
    model = PPO("MlpPolicy", env, verbose=1, seed=0)

    # Baseline: untrained policy
    print("Before training (reward, success):", evaluate(model))

    model.learn(total_timesteps=200_000)
    model.save("ppo_elbow")

    print("After training (reward, success):", evaluate(model))