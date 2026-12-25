from coadapt import *
import csv

model = PPO.load("ppo_elbow")
drifts = [0.002, 0.01, 0.03, 0.08]          # electrode drift speed (per step)
mus = [0.05, 0.1, 0.2, 0.4, 0.6, 0.8]       # NLMS rate, each learner

print("drift   " + "  ".join(f"mu={m:<4}" for m in mus) + "  best_mu")
rows = []
for d in drifts:
    errs = [run(model, m, m, n_ep=8, norm=True, drift=d, obs_noise=0.1)[1] for m in mus]
    best = mus[int(np.argmin(errs))]
    print(f"{d:6.3f}  " + "  ".join(f"{e:7.3f}" for e in errs) + f"  {best}", flush=True)
    rows.append([d] + errs + [best])

with open("drift_sweep.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["drift"] + [f"mu_{m}" for m in mus] + ["best_mu"]); w.writerows(rows)