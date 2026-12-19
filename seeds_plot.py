from coadapt import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, csv

model = PPO.load("ppo_elbow")
lms  = [0.5, 1, 2, 5, 10, 20]
nlms = [0.1, 0.3, 0.6, 1, 1.5, 2, 3]
REPS = 5

def sweep(rates, norm):
    mean, std = [], []
    for r in rates:
        vals = [run(model, r, r, n_ep=8, norm=norm, seed0=100*k)[1] for k in range(REPS)]
        mean.append(np.mean(vals)); std.append(np.std(vals))
        print("NLMS" if norm else "LMS", r, round(mean[-1], 3), "+/-", round(std[-1], 3))
    return np.array(mean), np.array(std)

lm, ls = sweep(lms, False)
nm, ns = sweep(nlms, True)

plt.figure(figsize=(6, 4))
plt.errorbar(lms, lm, yerr=ls, fmt='o-', capsize=3, label="Plain LMS")
plt.errorbar(nlms, nm, yerr=ns, fmt='s-', capsize=3, label="Normalized LMS")
plt.xscale("log"); plt.yscale("log")
plt.xlabel("Adaptation rate"); plt.ylabel("Gain error (0 = perfect)")
plt.title(f"Co-adaptation stability (mean ± std, {REPS} repeats)")
plt.legend(); plt.tight_layout(); plt.savefig("stability_seeds.png", dpi=200)

with open("results_seeds.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["method", "rate", "mean", "std"])
    for r, a, b in zip(lms, lm, ls): w.writerow(["LMS", r, a, b])
    for r, a, b in zip(nlms, nm, ns): w.writerow(["NLMS", r, a, b])