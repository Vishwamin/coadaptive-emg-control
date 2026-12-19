import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

def rho(mu_h, mu_d, D):
    p = np.zeros(D + 2); p[0] = 1; p[1] = -(1 - mu_d); p[-1] += mu_h
    return max(abs(np.roots(p)))

mus = np.linspace(0.05, 3, 300)
fig, ax = plt.subplots(figsize=(6.5, 4))
for D in [0, 2, 6]:
    ax.plot(mus, [rho(m, m, D) for m in mus], label=f"max |root|, delay D={D}")
ax.axhline(1, color="red", ls="--", label="stability limit")
ax.set_xlabel("NLMS rate mu (each learner)"); ax.set_ylabel("Largest root magnitude")
ax2 = ax.twinx()
meas_mu  = [0.1, 0.3, 0.6, 1, 1.5, 2, 3]
meas_err = [0.036, 0.014, 0.013, 0.038, 0.303, 0.444, 0.964]
ax2.plot(meas_mu, meas_err, "ks-", label="measured gain error (NLMS)")
ax2.set_ylabel("Measured gain error"); ax2.set_yscale("log")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left")
plt.title("Predicted stability boundary vs. measured gain error", fontsize=10)
plt.tight_layout(); plt.savefig("theory_vs_experiment.png", dpi=200)
print("saved theory_vs_experiment.png")