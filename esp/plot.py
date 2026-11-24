import sys, csv, json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUB = list(range(1, 27)) + list(range(38, 64))   # 52 sous-porteuses utiles

def load(path):
    amps = []
    with open(path) as f:
        for row in csv.DictReader(f):
            try:
                v = json.loads(row["data"])
            except ValueError:
                continue
            if len(v) == 256:
                amps.append([np.hypot(v[2*k], v[2*k+1]) for k in SUB])
    return np.array(amps)

paths = sys.argv[1:]
data = [load(p) for p in paths]
vmax = np.percentile(np.concatenate(data), 99)
ymax = 1.2 * max(d.mean(axis=1).max() for d in data)
fig, axs = plt.subplots(2, len(paths), figsize=(6*len(paths), 7), squeeze=False)
for i, (p, A) in enumerate(zip(paths, data)):
    axs[0][i].imshow(A.T, aspect="auto", origin="lower", vmin=0, vmax=vmax)
    axs[0][i].set_title(p.split("/")[-1])
    axs[0][i].set_ylabel("sous-porteuse")
    m = A.mean(axis=1)
    axs[1][i].plot(m)
    axs[1][i].set_ylim(0, ymax)
    axs[1][i].set_xlabel("paquet")
    axs[1][i].set_ylabel("amplitude moyenne")
    print(p.split("/")[-1], len(A), "paquets valides, écart-type de l'amplitude moyenne : %.2f" % m.std())
fig.tight_layout()
fig.savefig("/home/traore/esp/data/plot.png", dpi=120)
