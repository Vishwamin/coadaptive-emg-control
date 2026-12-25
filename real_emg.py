import os, re, time, requests, numpy as np, wfdb
from scipy.signal import butter, sosfiltfilt, iirnotch, tf2sos, welch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = "https://physionet.org/files/grabmyo/1.0.2/"
PART, GEST, OUT = 1, [1, 2, 3, 4, 5, 17], "grabmyo_data"


def good(n, content):
    """Accept a download only if it looks like the right kind of file."""
    if n.endswith(".dat"):
        return len(content) > 100000
    t = content[:300].decode("ascii", "ignore").split()
    return len(t) >= 4 and t[0] == n[:-4] and t[1].isdigit()


def fetch(s):
    url = f"{BASE}Session{s}/session{s}_participant{PART}/"
    html = requests.get(url, timeout=60).text
    names = sorted(set(re.findall(r'href="([^"?/]+\.(?:hea|dat))"', html)))
    if not names:
        raise SystemExit(f"No files listed at {url}.")
    os.makedirs(f"{OUT}/s{s}", exist_ok=True)
    keep = [n for n in names
            if (m := re.search(r"gesture(\d+)_trial", n)) and int(m.group(1)) in GEST]
    print(f"session {s}: checking {len(keep)} files", flush=True)
    for n in keep:
        p = f"{OUT}/s{s}/{n}"
        if os.path.exists(p) and good(n, open(p, "rb").read()):
            continue
        for attempt in range(6):
            resp = requests.get(url + n, timeout=120)
            if resp.status_code == 200 and good(n, resp.content):
                open(p, "wb").write(resp.content)
                break
            time.sleep(2 * (attempt + 1))
        else:
            print("FAILED:", n, resp.status_code, len(resp.content), flush=True)
        time.sleep(0.3)                          # be gentle with the server


def read_sig(base):
    """Read 16 forearm channels. Try wfdb first; fall back to raw int16."""
    try:
        r = wfdb.rdrecord(base)
        return r.p_signal[:, :16], r.fs
    except Exception as e:
        first = open(base + ".hea").read().split("\n")[0].split()
        nsig, fs = int(first[1]), float(first[2])
        raw = np.fromfile(base + ".dat", dtype="<i2")
        if raw.size % nsig:
            raise ValueError(f"bad data size {raw.size} for {nsig} channels")
        print("  (fallback reader used for", os.path.basename(base), "|", str(e)[:50], ")")
        return raw.reshape(-1, nsig)[:, :16].astype(float), fs


def load(s):
    d, recs, fs, skipped = f"{OUT}/s{s}", {}, 2048, 0
    for f in sorted(os.listdir(d)):
        if f.endswith(".hea") and os.path.exists(f"{d}/{f[:-4]}.dat"):
            m = re.search(r"gesture(\d+)_trial(\d+)", f)
            try:
                x, fs = read_sig(f"{d}/{f[:-4]}")
            except Exception as e:
                print("skipping bad file:", f, "-", str(e)[:70]); skipped += 1; continue
            recs.setdefault(int(m.group(1)), []).append(x)
    print(f"session {s}: loaded {sum(len(v) for v in recs.values())} records, skipped {skipped}")
    return recs, fs


def band_rms(x, fs, mains):
    sos = butter(4, [20, 450], "bandpass", fs=fs, output="sos")
    b, a = iirnotch(mains, 30, fs=fs)
    y = sosfiltfilt(tf2sos(b, a), sosfiltfilt(sos, x, axis=0), axis=0)
    return np.sqrt((y ** 2).mean(axis=0))


for s in (1, 2, 3):
    fetch(s)
data = {s: load(s) for s in (1, 2, 3)}
fs = data[1][1]

# 1) mains frequency, from the spectrum of one record
g0 = [g for g in GEST if g in data[1][0]][0]
x0 = data[1][0][g0][0]
f, P = welch(x0, fs=fs, nperseg=2048, axis=0)
Pm = P.mean(axis=1)
band = (f > 45) & (f < 65)
mains = f[band][np.argmax(Pm[band])]
mains = 50.0 if abs(mains - 50) < abs(mains - 60) else 60.0
print(f"Detected mains frequency: about {mains:.0f} Hz")

# 2) per-session, per-gesture mean RMS per channel
R = {s: {g: np.mean([band_rms(x, fs, mains) for x in data[s][0][g]], axis=0)
         for g in data[s][0]} for s in data}
rest = min(R[1], key=lambda g: R[1][g].mean())
print("Lowest-RMS gesture (taken as rest):", rest)
for g in R[1]:
    if g != rest:
        db = 20 * np.log10(R[1][g].mean() / R[1][rest].mean())
        print(f"gesture {g}: active/rest amplitude ratio = {db:.1f} dB")

# 3) day-to-day gain ratio for the same gesture and channel
ratios = {2: [], 3: []}
for g in R[1]:
    if g == rest:
        continue
    for s in (2, 3):
        if g in R[s]:
            ratios[s] += list(R[s][g] / R[1][g])
for s in (2, 3):
    r = np.array(ratios[s])
    print(f"session {s}/session 1: median {np.median(r):.2f}, "
          f"10th-90th percentile {np.percentile(r,10):.2f}-{np.percentile(r,90):.2f}, "
          f"share below 0.7: {(r < 0.7).mean():.0%}")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].semilogy(f, Pm, label="real EMG (mean of 16 ch)")
ax[0].axhline(Pm[(f > 100) & (f < 400)].mean(), color="gray", ls="--", label="flat (white) level")
ax[0].axvline(mains, color="red", ls=":", label=f"mains {mains:.0f} Hz")
ax[0].set_xlim(0, 500); ax[0].set_xlabel("Frequency (Hz)"); ax[0].set_ylabel("PSD")
ax[0].legend(fontsize=7); ax[0].set_title("Real EMG spectrum vs white-noise assumption", fontsize=9)
for s, c in ((2, "C0"), (3, "C1")):
    ax[1].hist(ratios[s], bins=30, alpha=0.6, color=c, label=f"session {s} / session 1")
ax[1].axvspan(0.4, 0.7, color="red", alpha=0.15, label="assumed drop (0.4-0.7)")
ax[1].set_xlabel("RMS gain ratio, same gesture and channel"); ax[1].legend(fontsize=7)
ax[1].set_title("Real day-to-day gain change", fontsize=9)
plt.tight_layout(); plt.savefig("real_emg.png", dpi=200)
print("saved real_emg.png")