from coadapt import *

model = PPO.load("ppo_elbow")
print("delay  eta   success  gain-error")
for delay in [2, 6]:
    for eta in [2, 5, 10, 20]:
        s, ge = run(model, eta, eta, delay=delay, n_ep=15)
        print(f"{delay:3d}  {eta:4d}   {s:.2f}     {ge:.2f}")