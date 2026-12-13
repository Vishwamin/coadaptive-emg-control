from coadapt import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, csv

model = PPO.load("ppo_elbow")
lms  = [0.5, 1, 2, 5, 10, 20]
nlms = [0.1, 0.3, 0.6, 1, 1.5, 2, 3]
R = {"LMS": [], "NLMS": []}
for e in lms:
    R["LMS"].append(run(model, e, e, n_ep=10)[1]); print("LMS", e, R["LMS"][-1])
for m in nlms:
    R["NLMS"].append(run(model, m, m, n_ep=10, norm=True)[1]); print("NLMS", m, R["NLMS"][-1])

plt.figure(figsize=(6,4))
plt.loglog(lms, R["LMS"], 'o-', label="Plain LMS")
plt.loglog(nlms, R["NLMS"], 's-', label="Normalized LMS")
plt.axvline(2, ls='--', c='gray', label="NLMS theory limit (mu=2)")
plt.xlabel("Adaptation rate"); plt.ylabel("Gain error (0 = perfect)")
plt.title("Human-decoder co-adaptation stability"); plt.legend(); plt.tight_layout()
plt.savefig("stability.png", dpi=200)
with open("results.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["method","rate","gain_error"])
    for e, v in zip(lms, R["LMS"]): w.writerow(["LMS", e, v])
    for m, v in zip(nlms, R["NLMS"]): w.writerow(["NLMS", m, v])