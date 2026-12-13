from coadapt import *
model = PPO.load("ppo_elbow")
print("method        eta   success  gain-error")
for eta in [5, 10]:
    s, ge = run(model, eta, eta, n_ep=15)
    print(f"plain LMS   {eta:4.1f}   {s:.2f}     {ge:.2f}")
for mu in [0.3, 0.6, 1.0]:
    s, ge = run(model, mu, mu, n_ep=15, norm=True)
    print(f"NLMS        {mu:4.1f}   {s:.2f}     {ge:.2f}")