from coadapt import *
model = PPO.load("ppo_elbow")
cases = [("drop 0.4-0.7, independent", (0.4, 0.7), False),
         ("drop 0.4-0.7, common",      (0.4, 0.7), True),
         ("rise 1.4-1.75, independent",(1.4, 1.75), False),
         ("rise 1.4-1.75, common",     (1.4, 1.75), True)]
print("case                         none   LMS1   NLMS0.6  (success / gain error)")
for name, sh, com in cases:
    out = []
    for eh, norm in [(0.0, False), (1.0, False), (0.6, True)]:
        s, ge = run(model, eh, eh, n_ep=15, norm=norm, shift=sh, common=com)
        out.append(f"{s:.2f}/{ge:.2f}")
    print(f"{name:28s} " + "  ".join(out), flush=True)