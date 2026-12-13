from train_ppo import evaluate, ENV_ID
import gymnasium as gym, myosuite
from stable_baselines3 import PPO

model = PPO("MlpPolicy", gym.make(ENV_ID), seed=0)
print("Untrained:", evaluate(model))