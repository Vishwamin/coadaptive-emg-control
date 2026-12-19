import numpy as np, gymnasium as gym, myosuite, mujoco, imageio
from collections import deque
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from train_ppo import ENV_ID

POLICY = PPO.load("ppo_elbow_s1")
W = H = 480
EPISODES = [0, 1, 2]
AZ, ELEV, DIST = 90, -15, 0.9      # camera: tweak these if the arm is not framed well

class Arm:
    def __init__(self, eta, norm):
        self.eta, self.norm = eta, norm
        self.env = gym.make(ENV_ID)
        self.lo, self.hi = self.env.action_space.low, self.env.action_space.high
        self.k = len(self.lo)
        u = self.env.unwrapped
        m = d = None
        for mn, dn in [("mj_model", "mj_data"), ("model", "data")]:
            if hasattr(u, mn) and hasattr(u, dn):
                m, d = getattr(u, mn), getattr(u, dn)
                break
        if m is None and hasattr(u, "sim"):
            m, d = u.sim.model, u.sim.data
        if m is None:
            print("Could not find the model. Attributes:",
                  [a for a in dir(u) if "mj" in a.lower() or "model" in a.lower()
                   or "data" in a.lower() or "sim" in a.lower()])
            raise SystemExit
        self.m = getattr(m, "ptr", m)
        self.d = getattr(d, "ptr", d)
        self.r = mujoco.Renderer(self.m, H, W)
        self.cam = mujoco.MjvCamera()
        self.cam.azimuth, self.cam.elevation, self.cam.distance = AZ, ELEV, DIST
        self.bid = None
        names = []
        for i in range(self.m.nbody):
            n = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, i) or ""
            names.append(n)
            if self.bid is None and "radius" in n.lower():
                self.bid = i
        if self.bid is None:
            print("No 'radius' body found. Body names:", names[:40])
            self.bid = 1

    def reset(self, seed):
        self.obs, _ = self.env.reset(seed=seed)
        self.rng = np.random.default_rng(seed)
        k = self.k
        self.g, self.c, self.gh = np.ones(k), np.ones(k), np.ones(k)
        self.buf = deque([np.zeros(k)] * 2)
        self.t = 0

    def step(self):
        a, _ = POLICY.predict(self.obs, deterministic=True)
        ai = np.clip((a - self.lo) / (self.hi - self.lo), 0, 1)
        if self.t == 30: self.g = self.g * self.rng.uniform(0.4, 0.7, self.k)
        self.g = self.g * np.exp(0.005 * self.rng.standard_normal(self.k))
        applied = np.clip(self.g * (self.c * ai) / self.gh, 0, 1)
        e = ai - applied
        step = e * ai / (0.05 + ai**2) if self.norm else e * ai
        self.buf.append(step)
        self.c = np.clip(self.c + self.eta * self.buf.popleft(), 0.2, 5)
        self.gh = np.clip(self.gh - self.eta * step, 0.2, 3)
        G = np.average(self.g * self.c / self.gh, weights=ai + 1e-6)
        self.obs, r, term, trunc, info = self.env.step(self.lo + applied * (self.hi - self.lo))
        self.t += 1
        return G, (term or trunc)

    def frame(self):
        self.cam.lookat[:] = self.d.xpos[self.bid]
        self.r.update_scene(self.d, camera=self.cam)
        return self.r.render()

good, bad = Arm(0.6, True), Arm(10, False)
Gg, Gb, marks = [], [], []
writer = imageio.get_writer("demo.mp4", fps=20)

for ep in EPISODES:
    good.reset(ep); bad.reset(ep)
    marks.append(len(Gg) + 30)
    for _ in range(100):
        g1, d1 = good.step(); g2, d2 = bad.step()
        Gg.append(g1); Gb.append(g2)
        fig = plt.figure(figsize=(9, 6.2), dpi=100)
        a1 = fig.add_axes([0.02, 0.40, 0.46, 0.52]); a2 = fig.add_axes([0.52, 0.40, 0.46, 0.52])
        a3 = fig.add_axes([0.08, 0.08, 0.88, 0.26])
        a1.imshow(good.frame()); a1.axis("off"); a1.set_title("Normalized LMS, rate 0.6 (stable)", fontsize=11)
        a2.imshow(bad.frame());  a2.axis("off"); a2.set_title("Plain LMS, rate 10 (unstable)", fontsize=11)
        a3.plot(Gg, color="green", label="NLMS 0.6"); a3.plot(Gb, color="orange", label="LMS 10")
        a3.axhline(1, color="gray", ls="--")
        for mk in marks: a3.axvline(mk, color="red", ls=":")
        a3.set_xlim(0, 100 * len(EPISODES)); a3.set_ylim(0, 10)
        a3.set_ylabel("Net gain G (1 = ideal)"); a3.set_xlabel("Step (red = electrode shift)")
        a3.legend(loc="upper right", fontsize=8)
        fig.canvas.draw()
        writer.append_data(np.asarray(fig.canvas.buffer_rgba())[:, :, :3])
        plt.close(fig)
        if d1 or d2: break
    print("episode", ep, "done", flush=True)

writer.close()
print("saved demo.mp4")