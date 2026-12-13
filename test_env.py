import gymnasium as gym  # if this errors, use: import gym
import myosuite

env = gym.make('myoElbowPose1D6MRandom-v0')
obs, info = env.reset()
print("Observation size:", len(obs))
print("Action size (number of muscles):", env.action_space.shape)

for _ in range(200):
    action = env.action_space.sample()
    obs, reward, term, trunc, info = env.step(action)
    if term or trunc:
        obs, info = env.reset()
env.close()
print("Works!")